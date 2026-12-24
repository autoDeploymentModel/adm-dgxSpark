//! ADM-BE HTTP 服务：静态控制台 + RPC + SSE + 鉴权。
//!
//! 契约见 `doc/web-cli-implementation-spec.md` §4。

pub mod auth;
pub mod events;
pub mod rpc;
pub mod router;
pub mod static_files;
pub mod test_ui;

use std::path::PathBuf;
use std::sync::Arc;

use adm_core::{AppError, Ctx, Paths};

pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub web_dir: Option<PathBuf>,
    pub token: Option<String>,
    pub no_auth: bool,
    pub open_browser: bool,
}

/// 服务共享状态：业务上下文 + 鉴权 + 静态资源来源
pub struct AppSrv {
    pub ctx: Arc<Ctx>,
    pub auth: auth::Auth,
    pub web: static_files::StaticSource,
    pub events: Arc<events::EventHub>,
    pub started: std::time::Instant,
}

impl AppSrv {
    pub fn new(
        ctx: Arc<Ctx>,
        auth: auth::Auth,
        web: static_files::StaticSource,
        events: Arc<events::EventHub>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            auth,
            web,
            events,
            started: std::time::Instant::now(),
        })
    }
}

/// 启动 HTTP 服务并阻塞直到收到退出信号。
///
/// 端口占用时返回 `PORT_IN_USE|...`，供 CLI 映射为退出码 3。
pub async fn serve(opts: ServeOptions) -> Result<(), AppError> {
    let paths = Paths::resolve()?;
    adm_core::common::utils::logger::init();
    let ctx = Ctx::new(paths);
    // 测试页代理兜底：直接打开 /test-ui/ 时按服务端真实运行态转发
    test_ui::set_ctx(ctx.clone());

    let auth = auth::Auth::load(&ctx.paths.data, &opts)?;
    let web = static_files::StaticSource::new(opts.web_dir.clone())?;
    let hub = events::EventHub::new();
    events::spawn_mirror(ctx.clone(), hub.clone());
    let state = AppSrv::new(ctx.clone(), auth, web, hub);

    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            adm_core::common::utils::logger::web_event(
                "ERROR",
                adm_core::common::utils::logger::category::SERVER,
                "SERVER",
                &format!("监听 {} 失败: {}", addr, e),
                serde_json::json!({
                    "event": "serve.bind_failed",
                    "host": opts.host,
                    "port": opts.port,
                    "error": e.to_string(),
                }),
            );
            return Err(AppError::msg(format!(
                "PORT_IN_USE|端口 {} 无法监听（{}）。若已有实例在运行，请直接访问对应地址；否则换 --port。",
                addr, e
            )))
        }
    };

    let local = listener.local_addr().ok();
    let listen_port = local.map(|a| a.port()).unwrap_or(opts.port);
    test_ui::set_main_port(listen_port);
    print_banner(&state, local, &opts);
    adm_core::common::utils::logger::web_event(
        "INFO",
        adm_core::common::utils::logger::category::SERVER,
        "SERVER",
        &format!(
            "adm v{} 开始监听 {}:{}（auth={}，web={}）",
            adm_core::VERSION,
            opts.host,
            listen_port,
            if state.auth.no_auth { "off" } else { "token" },
            if opts.web_dir.is_some() { "disk" } else { "embedded" }
        ),
        serde_json::json!({
            "event": "serve.start",
            "host": opts.host,
            "port": listen_port,
            "no_auth": opts.no_auth,
            "web_dir": opts.web_dir.as_ref().map(|p| p.display().to_string()),
        }),
    );
    let pid_path = ctx.paths.data.join("adm.pid");
    write_pid(&pid_path, local);

    let app = router::build(state.clone());

    let shutdown_ctx = ctx.clone();
    let shutdown_pid = pid_path.clone();

    // 信号触发 graceful shutdown；SSE 长连接可能让 drain 永不结束，
    // 因此只在「收到信号之后」限时 10s，超时强制断开所有连接再清理。
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let _ = stop_rx.await;
    });
    let mut server_task = tokio::spawn(async move { server.await });

    shutdown_signal().await;
    let _ = stop_tx.send(());

    let result = match tokio::time::timeout(std::time::Duration::from_secs(10), &mut server_task).await
    {
        Ok(joined) => joined
            .map_err(|e| AppError::msg(format!("HTTP 服务任务异常: {}", e)))
            .and_then(|r| r.map_err(|e| AppError::msg(format!("HTTP 服务异常退出: {}", e)))),
        Err(_) => {
            server_task.abort();
            let _ = server_task.await;
            Ok(())
        }
    };

    // 退出清理必须无条件执行（与旧版 Tauri RunEvent::ExitRequested 等价）
    adm_core::lifecycle::cleanup_processes(&shutdown_ctx);
    let _ = std::fs::remove_file(&shutdown_pid);
    adm_core::common::utils::logger::web_event(
        "INFO",
        adm_core::common::utils::logger::category::SERVER,
        "SERVER",
        "adm 服务退出",
        serde_json::json!({
            "event": "serve.stop",
            "uptime_secs": state.started.elapsed().as_secs(),
        }),
    );

    result
}

fn shutdown_signal() -> impl std::future::Future<Output = ()> {
    async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut term = match signal(SignalKind::terminate()) {
                Ok(s) => s,
                Err(_) => {
                    let _ = tokio::signal::ctrl_c().await;
                    return;
                }
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}

fn write_pid(path: &std::path::Path, addr: Option<std::net::SocketAddr>) {
    let body = serde_json::json!({
        "pid": std::process::id(),
        "port": addr.map(|a| a.port()),
    });
    let _ = std::fs::write(path, body.to_string());
}

fn local_ipv4s() -> Vec<String> {
    // 多网卡（含 DGX 直连口）用于启动横幅打印可访问地址
    adm_core::common::utils::platform::local_ipv4s()
}

fn print_banner(state: &AppSrv, addr: Option<std::net::SocketAddr>, opts: &ServeOptions) {
    let port = addr.map(|a| a.port()).unwrap_or(opts.port);
    let suffix = if state.auth.no_auth {
        String::new()
    } else {
        format!("?token={}", state.auth.token())
    };
    println!("ADM-BE v{}  监听 {}:{}", adm_core::VERSION, opts.host, port);
    println!("本机:   http://127.0.0.1:{}/{}", port, suffix);
    if opts.host == "0.0.0.0" || opts.host == "::" {
        for ip in local_ipv4s() {
            println!("局域网: http://{}:{}/", ip, port);
        }
    }
    if state.auth.no_auth {
        println!("⚠ 已禁用鉴权（--no-auth）：任何能访问该端口的人都可操作本机 docker/ssh");
    } else {
        println!("token:  {}（adm-dgxSpark token 可查看）", state.auth.token_path().display());
    }
    println!("数据目录: {}", state.ctx.paths.data.display());
}
