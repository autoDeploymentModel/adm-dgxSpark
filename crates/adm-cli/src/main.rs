mod client;
mod doctor;

use std::path::PathBuf;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use rand::RngCore;
use serde_json::{json, Value};

#[derive(Parser)]
#[command(
    name = "adm-dgxSpark",
    version = adm_core::VERSION,
    about = "ADM-BE 大模型部署控制台（无 GUI，Web 操作）"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// 启动 Web 控制台（默认子命令）
    Serve(ServeArgs),
    /// 运行态摘要（需要服务已启动）
    Status(StatusArgs),
    /// 模型操作（需要服务已启动）
    Model {
        #[command(subcommand)]
        sub: ModelCmd,
    },
    /// 读写配置（服务未启动时直接读本机 config.json）
    Config {
        #[command(subcommand)]
        sub: ConfigCmd,
    },
    /// 查看运行日志（读本机日志目录）
    Logs(LogsArgs),
    /// 环境自检
    Doctor(DoctorArgs),
    /// 查看/轮换访问 token
    Token(TokenArgs),
    /// systemd 单元管理（Linux）
    Service {
        #[command(subcommand)]
        sub: ServiceCmd,
    },
    /// 打印版本
    Version,
}

#[derive(Args)]
struct ServeArgs {
    /// 监听地址（默认 0.0.0.0，局域网可访问）
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    /// 监听端口
    #[arg(long, default_value_t = 7788)]
    port: u16,
    /// 从磁盘目录提供前端（开发热更新；缺省用内嵌资源）
    #[arg(long)]
    web_dir: Option<PathBuf>,
    /// 覆盖访问 token（缺省读 <data>/token，不存在则自动生成）
    #[arg(long)]
    token: Option<String>,
    /// 关闭鉴权（仅限隔离内网）
    #[arg(long)]
    no_auth: bool,
    /// 启动后尝试打开浏览器
    #[arg(long)]
    open: bool,
    /// 跳过启动时的 docker 权限自动修复
    #[arg(long)]
    no_auto_permission: bool,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 7788,
            web_dir: None,
            token: None,
            no_auth: false,
            open: false,
            no_auto_permission: false,
        }
    }
}

#[derive(Args)]
struct StatusArgs {
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum ModelCmd {
    /// 列出本地模型
    List {
        #[arg(long)]
        json: bool,
    },
    /// 启动模型
    Start {
        model_id: String,
        #[arg(long)]
        device: Option<String>,
    },
    /// 停止模型
    Stop,
    /// 下载模型（走服务端清单与断点续传）
    Download { model_id: String },
    /// 取消下载
    Cancel { model_id: String },
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// 读取配置（不带 key 输出整份 JSON）
    Get { key: Option<String> },
    /// 修改配置项（值为 JSON 或字符串）
    Set { key: String, value: String },
}

#[derive(Args)]
struct LogsArgs {
    /// 日期 YYYY-MM-DD（缺省今天）
    #[arg(long)]
    date: Option<String>,
    /// 持续输出新增日志
    #[arg(long, short = 'f')]
    follow: bool,
    /// 输出原始 JSONL（逐行 JSON，供 AI / 脚本分析）
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct DoctorArgs {
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct TokenArgs {
    /// 重新生成 token（重启 adm 后生效）
    #[arg(long)]
    rotate: bool,
}

#[derive(Subcommand)]
enum ServiceCmd {
    /// 安装 systemd 单元
    Install {
        /// 只打印单元内容，不写文件
        #[arg(long)]
        print: bool,
        /// 运行用户（默认当前用户）
        #[arg(long)]
        user: Option<String>,
    },
    /// 卸载 systemd 单元
    Uninstall {
        #[arg(long)]
        print: bool,
    },
}

fn cmd_meta(cmd: &Cmd) -> (&'static str, Option<String>) {
    match cmd {
        Cmd::Serve(_) => ("serve", None),
        Cmd::Status(_) => ("status", None),
        Cmd::Model { sub } => match sub {
            ModelCmd::List { .. } => ("model.list", None),
            ModelCmd::Start { model_id, .. } => ("model.start", Some(model_id.clone())),
            ModelCmd::Stop => ("model.stop", None),
            ModelCmd::Download { model_id } => ("model.download", Some(model_id.clone())),
            ModelCmd::Cancel { model_id } => ("model.cancel", Some(model_id.clone())),
        },
        Cmd::Config { sub } => match sub {
            ConfigCmd::Get { .. } => ("config.get", None),
            // 配置键不是模型 ID：不要写进 model_id 字段，避免污染按模型聚合的日志分析
            ConfigCmd::Set { .. } => ("config.set", None),
        },
        Cmd::Logs(_) => ("logs", None),
        Cmd::Doctor(_) => ("doctor", None),
        Cmd::Token(_) => ("token", None),
        Cmd::Service { sub } => match sub {
            ServiceCmd::Install { .. } => ("service.install", None),
            ServiceCmd::Uninstall { .. } => ("service.uninstall", None),
        },
        Cmd::Version => ("version", None),
    }
}

fn main() {
    let cli = Cli::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("初始化运行时失败: {}", e);
            adm_core::common::utils::logger::cli_event(
                "ERROR",
                &format!("初始化运行时失败: {}", e),
                json!({"phase": "error", "exit": 1, "reason": "runtime_init_failed"}),
            );
            std::process::exit(1);
        }
    };

    let command = cli.cmd.unwrap_or(Cmd::Serve(ServeArgs::default()));
    let (label, model_id) = cmd_meta(&command);
    // 读取日志本身不再写日志，避免 `adm-dgxSpark logs` 输出混入自己的调用记录
    let log_cli = !matches!(label, "logs" | "version");
    if log_cli {
        adm_core::common::utils::logger::cli_event(
            "INFO",
            &format!("adm {} 开始", label),
            json!({"command": label, "phase": "start", "model_id": model_id}),
        );
    }
    let started = std::time::Instant::now();

    let code = runtime.block_on(async move {
        match command {
            Cmd::Version => {
                println!("adm {}", adm_core::VERSION);
                0
            }
            Cmd::Serve(args) => serve(args).await,
            Cmd::Status(args) => status(args).await,
            Cmd::Model { sub } => model(sub).await,
            Cmd::Config { sub } => config(sub).await,
            Cmd::Logs(args) => logs(args).await,
            Cmd::Doctor(args) => {
                let v = doctor::collect().await;
                if args.json {
                    println!("{}", v);
                } else {
                    doctor::print_human(&v);
                }
                0
            }
            Cmd::Token(args) => token(args),
            Cmd::Service { sub } => service(sub),
        }
    });

    if log_cli {
        let ms = started.elapsed().as_millis() as u64;
        let level = if code == 0 { "INFO" } else { "ERROR" };
        adm_core::common::utils::logger::cli_event(
            level,
            &format!("adm {} 退出 code={}（{}ms）", label, code, ms),
            json!({
                "command": label,
                "phase": "end",
                "exit": code,
                "duration_ms": ms,
                "model_id": model_id,
            }),
        );
    }

    std::process::exit(code);
}

async fn serve(args: ServeArgs) -> i32 {
    if args.open {
        let url = format!("http://127.0.0.1:{}/", args.port);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            open_browser(&url);
        });
    }
    let _ = args.no_auto_permission;
    let opts = adm_server::ServeOptions {
        host: args.host,
        port: args.port,
        web_dir: args.web_dir,
        token: args.token,
        no_auth: args.no_auth,
        open_browser: args.open,
    };
    match adm_server::serve(opts).await {
        Ok(()) => 0,
        Err(e) => {
            let msg = e.to_string();
            eprintln!("{}", msg);
            if msg.starts_with("PORT_IN_USE") {
                3
            } else {
                1
            }
        }
    }
}

async fn status(args: StatusArgs) -> i32 {
    let ep = client::require_server().await;
    let health = client::health(&ep.base).await.unwrap_or(Value::Null);
    let data = health.get("data").cloned().unwrap_or(Value::Null);
    if args.json {
        println!("{}", data);
        return 0;
    }
    println!("服务:   {}", ep.base);
    println!("版本:   {}", data["version"].as_str().unwrap_or("?"));
    println!("PID:    {}", data["pid"].as_u64().unwrap_or(0));
    println!("运行:   {} 秒", data["uptimeSec"].as_u64().unwrap_or(0));
    match data.pointer("/running/modelId").and_then(|v| v.as_str()) {
        Some(id) => println!(
            "模型:   {} （端口 {}）",
            id,
            data.pointer("/running/port").and_then(|v| v.as_u64()).unwrap_or(0)
        ),
        None => println!("模型:   未运行"),
    }
    0
}

async fn model(sub: ModelCmd) -> i32 {
    let ep = client::require_server().await;
    match sub {
        ModelCmd::List { json } => match client::rpc(&ep, "scan_local_models", json!({})).await {
            Ok(v) => {
                if json {
                    println!("{}", v);
                } else {
                    let arr = v.as_array().cloned().unwrap_or_default();
                    if arr.is_empty() {
                        println!("（无本地模型）");
                    }
                    for m in arr {
                        println!(
                            "{}  {}",
                            m.get("model_id").and_then(|x| x.as_str()).unwrap_or("?"),
                            if m.get("has_done").and_then(|x| x.as_bool()).unwrap_or(false) {
                                "✓"
                            } else {
                                "…"
                            }
                        );
                    }
                }
                0
            }
            Err(e) => fail(&e),
        },
        ModelCmd::Start { model_id, device } => {
            let res = client::rpc(
                &ep,
                "start_model",
                json!({ "modelId": model_id, "params": {}, "device": device }),
            )
            .await;
            report(res)
        }
        ModelCmd::Stop => report(client::rpc(&ep, "stop_model", json!({})).await),
        ModelCmd::Download { model_id } => {
            report(client::rpc(&ep, "download_model", json!({ "modelId": model_id })).await)
        }
        ModelCmd::Cancel { model_id } => {
            report(client::rpc(&ep, "cancel_download", json!({ "modelId": model_id })).await)
        }
    }
}

fn report(r: Result<Value, String>) -> i32 {
    match r {
        Ok(_) => {
            println!("ok");
            0
        }
        Err(e) => fail(&e),
    }
}

fn fail(msg: &str) -> i32 {
    eprintln!("{}", msg);
    adm_core::common::utils::logger::cli_event(
        "ERROR",
        msg,
        json!({"phase": "error", "exit": 1}),
    );
    1
}

async fn config(sub: ConfigCmd) -> i32 {
    // 有服务走 HTTP（保证与运行态一致），否则直接读写本机 config.json
    if let Some(ep) = client::detect().await {
        match sub {
            ConfigCmd::Get { key } => match client::rpc(&ep, "load_settings", json!({})).await {
                Ok(v) => {
                    print_setting(&v, key.as_deref());
                    0
                }
                Err(e) => fail(&e),
            },
            ConfigCmd::Set { key, value } => {
                let cur = match client::rpc(&ep, "load_settings", json!({})).await {
                    Ok(v) => v,
                    Err(e) => return fail(&e),
                };
                let updated = match apply_setting(cur, &key, &value) {
                    Ok(v) => v,
                    Err(e) => return fail(&e),
                };
                report(client::rpc(&ep, "save_settings", json!({ "settings": updated })).await)
            }
        }
    } else {
        let paths = match adm_core::Paths::resolve() {
            Ok(p) => p,
            Err(e) => return fail(&e.to_string()),
        };
        let ctx = adm_core::Ctx::new(paths);
        match sub {
            ConfigCmd::Get { key } => {
                match adm_core::pages::settings::load_settings(ctx.clone()).await {
                    Ok(s) => {
                        let v = serde_json::to_value(s).unwrap_or(Value::Null);
                        print_setting(&v, key.as_deref());
                        0
                    }
                    Err(e) => fail(&e.to_string()),
                }
            }
            ConfigCmd::Set { key, value } => {
                let cur = match adm_core::pages::settings::load_settings(ctx.clone()).await {
                    Ok(s) => serde_json::to_value(s).unwrap_or(Value::Null),
                    Err(e) => return fail(&e.to_string()),
                };
                let updated = match apply_setting(cur, &key, &value) {
                    Ok(v) => v,
                    Err(e) => return fail(&e),
                };
                let settings: adm_core::common::types::Settings =
                    match serde_json::from_value(updated) {
                        Ok(s) => s,
                        Err(e) => return fail(&format!("配置结构不匹配: {}", e)),
                    };
                match adm_core::pages::settings::save_settings(ctx.clone(), settings).await {
                    Ok(()) => {
                        println!("ok");
                        0
                    }
                    Err(e) => fail(&e.to_string()),
                }
            }
        }
    }
}

fn print_setting(v: &Value, key: Option<&str>) {
    match key {
        Some(k) => match v.get(k) {
            Some(x) => println!("{}", x),
            None => {
                eprintln!("配置项不存在: {}", k);
                adm_core::common::utils::logger::cli_event(
                    "ERROR",
                    &format!("配置项不存在: {}", k),
                    json!({"phase": "error", "exit": 4, "reason": "config_key_missing", "key": k}),
                );
                std::process::exit(4);
            }
        },
        None => println!("{}", serde_json::to_string_pretty(v).unwrap_or_default()),
    }
}

fn apply_setting(mut cur: Value, key: &str, value: &str) -> Result<Value, String> {
    let parsed: Value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
    match cur.get_mut(key) {
        Some(slot) => {
            *slot = parsed;
            Ok(cur)
        }
        None => Err(format!("未知配置项: {}（可用 `adm-dgxSpark config get` 查看）", key)),
    }
}

async fn logs(args: LogsArgs) -> i32 {
    let date = args.date.clone().unwrap_or_else(adm_core::common::utils::logger::today_str);
    if args.follow {
        let path = match adm_core::common::utils::logger::active_log_path(&date) {
            Ok(p) => p,
            Err(e) => return fail(&e.to_string()),
        };
        println!("== 跟踪 {}（Ctrl+C 退出）==", path.display());
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut offset: u64 = 0;
        // 半行缓存：写入方可随时追加，按 \n 切出完整记录再输出
        let mut pending = String::new();
        loop {
            if let Ok(mut f) = std::fs::File::open(&path) {
                if f.seek(SeekFrom::Start(offset)).is_ok() {
                    let mut buf = Vec::new();
                    if f.read_to_end(&mut buf).is_ok() && !buf.is_empty() {
                        offset += buf.len() as u64;
                        pending.push_str(&String::from_utf8_lossy(&buf));
                        while let Some(pos) = pending.find('\n') {
                            let line: String = pending.drain(..=pos).collect();
                            let line = line.trim_end_matches(|c| c == '\r' || c == '\n');
                            print_log_line(line, args.json);
                        }
                    }
                }
            }
            let _ = std::io::stdout().flush();
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    } else if args.json {
        // 原始 JSONL：逐行 JSON，可直接交给 AI / jq 分析
        match adm_core::common::utils::logger::read_log_raw(&date) {
            Ok(text) => {
                print!("{}", text);
                0
            }
            Err(e) => fail(&e.to_string()),
        }
    } else {
        match adm_core::common::utils::logger::read_log(&date) {
            Ok(text) => {
                print!("{}", text);
                0
            }
            Err(e) => fail(&e.to_string()),
        }
    }
}

/// `adm-dgxSpark logs` 单行输出：JSONL 默认转旧版可读文本；`--json` 原样输出合法 JSON 行
fn print_log_line(line: &str, raw_json: bool) {
    if raw_json {
        if serde_json::from_str::<Value>(line).is_ok() {
            println!("{}", line);
        }
    } else if line.trim_start().starts_with('{') {
        println!("{}", adm_core::common::utils::logger::format_jsonl_line(line));
    } else {
        println!("{}", line);
    }
}

fn token(args: TokenArgs) -> i32 {
    let dir = client::data_dir();
    let path = dir.join("token");
    if args.rotate {
        let value = random_token();
        if let Err(e) = write_secret(&path, &value) {
            return fail(&e);
        }
        println!("新 token: {}", value);
        println!("重启 adm 服务后生效（旧会话全部失效）");
        return 0;
    }
    match std::fs::read_to_string(&path) {
        Ok(v) => {
            println!("{}", v.trim());
            0
        }
        Err(_) => {
            eprintln!("token 尚未生成（首次 `adm-dgxSpark serve` 时自动创建）：{}", path.display());
            adm_core::common::utils::logger::cli_event(
                "WARN",
                &format!("token 尚未生成：{}", path.display()),
                json!({"phase": "error", "exit": 4}),
            );
            4
        }
    }
}

fn service(sub: ServiceCmd) -> i32 {
    let unit_path = PathBuf::from("/etc/systemd/system/adm.service");
    match sub {
        ServiceCmd::Install { print, user } => {
            let exe = std::env::current_exe()
                .unwrap_or_else(|_| PathBuf::from("/usr/local/bin/adm-dgxSpark"));
            let unit = unit_text(user.as_deref())
                .replace("__ADM_BIN__", &exe.display().to_string());
            if print || !is_root() || cfg!(not(target_os = "linux")) {
                println!("{}", unit);
                if !print {
                    println!("# 需要 root：sudo adm-dgxSpark service install");
                }
                return 0;
            }
            if let Err(e) = std::fs::write(&unit_path, unit) {
                return fail(&format!("写入 {} 失败: {}", unit_path.display(), e));
            }
            println!("已写入 {}", unit_path.display());
            println!("执行：systemctl daemon-reload && systemctl enable --now adm");
            0
        }
        ServiceCmd::Uninstall { print } => {
            if print || !is_root() || cfg!(not(target_os = "linux")) {
                println!("rm -f {}", unit_path.display());
                return 0;
            }
            if let Err(e) = std::fs::remove_file(&unit_path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return fail(&format!("删除失败: {}", e));
                }
            }
            println!("已删除 {}", unit_path.display());
            println!("执行：systemctl daemon-reload");
            0
        }
    }
}

fn unit_text(user: Option<&str>) -> String {
    let user_line = match user {
        Some(u) => format!("User={}\n", u),
        None => "# User=<运行用户>（建议加入 docker 组的普通用户）\n".to_string(),
    };
    format!(
        "[Unit]\nDescription=ADM-BE Web Console\nAfter=network-online.target docker.service\nWants=network-online.target\n\n[Service]\nType=simple\n{user_line}ExecStart=__ADM_BIN__ serve --host 0.0.0.0 --port 7788\nRestart=on-failure\nRestartSec=3\n# 让容器进程在服务停止时被清理\nKillMode=mixed\nTimeoutStopSec=20\n\n[Install]\nWantedBy=multi-user.target\n"
    )
}

fn is_root() -> bool {
    #[cfg(unix)]
    {
        users_is_root()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(unix)]
fn users_is_root() -> bool {
    // 不引入额外依赖：读取 /proc/self/status 的 Uid 行
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v == "0"))
        })
        .unwrap_or(false)
}

fn random_token() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn write_secret(path: &std::path::Path, value: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, value).map_err(|e| format!("写入 {} 失败: {}", path.display(), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_command_name_is_adm_dgx_spark() {
        assert_eq!(Cli::command().get_name(), "adm-dgxSpark");
        assert!(Cli::try_parse_from(["adm-dgxSpark", "token"]).is_ok());
        assert!(Cli::try_parse_from(["adm-dgxSpark", "serve"]).is_ok());
    }
}
