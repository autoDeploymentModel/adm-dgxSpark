//! 内置模型测试页：原生 HTML/CSS/ESM 聊天页 + 同源 OpenAI 反向代理。
//!
//! - 静态资源：`crates/adm-server/ui/`（index.html / style.css / app.js）
//! - `/v1/*`：流式透传到当前运行的模型端口，并在 `[DONE]` 前合成 timings
//!
//! 浏览器只访问主服务的 `/test-ui/`，模型端口无需对外开放。

use axum::body::{Body, Bytes};
use axum::http::{header, Request, Response, StatusCode};
use futures_util::{Stream, StreamExt};
use include_dir::{include_dir, Dir};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// 内嵌的原生测试页资源
static UI_DIR: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/ui");

/// 代理请求体上限（chat 请求含图片 base64，放宽到 128MB）
const PROXY_BODY_LIMIT: usize = 128 * 1024 * 1024;

/// 代理目标：当前运行中的模型服务端口
#[derive(Default, Clone)]
struct ProxyTarget {
    port: Option<u16>,
}

static TARGET: OnceLock<Arc<Mutex<ProxyTarget>>> = OnceLock::new();
static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
/// 主服务监听端口（start_test_ui 返回给前端拼 iframe 地址）
static MAIN_PORT: OnceLock<u16> = OnceLock::new();
/// 服务端真实运行态：`start_test_ui` 未调用（直接打开 `/test-ui/`）或绑定被清掉时兜底
static CTX: OnceLock<Arc<adm_core::Ctx>> = OnceLock::new();

fn target() -> Arc<Mutex<ProxyTarget>> {
    TARGET
        .get_or_init(|| Arc::new(Mutex::new(ProxyTarget::default())))
        .clone()
}

/// 记录运行上下文（由 `serve()` 在启动时调用）
pub fn set_ctx(ctx: Arc<adm_core::Ctx>) {
    let _ = CTX.set(ctx);
}

/// 解析代理目标：优先用前端绑定，否则回落到服务端真实运行态。
/// 直接打开 `/test-ui/`、新标签页打开、其它标签页调用 `stop_test_ui` 后仍能工作。
fn resolve_target() -> Option<u16> {
    let port = {
        let t = target();
        let g = t.lock().unwrap_or_else(|e| e.into_inner());
        g.port
    };
    if port.is_some() {
        return port;
    }
    CTX.get()?.running_port.lock().ok().and_then(|g| *g)
}

/// 本机回环 HTTP 客户端：不走系统代理、不设整体超时（长响应/流式对话）
fn http_client() -> &'static reqwest::Client {
    CLIENT.get_or_init(|| {
        // 不设整体超时（长对话/流式场景）；只限制 connect，避免模型端口不可达时长期挂起
        reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(3))
            .build()
            .expect("build test_ui http client")
    })
}

/// 挂载测试页与 `/v1/*` 代理；根路径 `/v1/*` 别名供绝对路径请求使用。
pub fn routes<S>() -> axum::Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    axum::Router::<S>::new()
        .route("/v1", axum::routing::any(handle_any))
        .route("/v1/{*rest}", axum::routing::any(handle_any))
        .route("/test-ui", axum::routing::any(handle_any))
        .route("/test-ui/", axum::routing::any(handle_any))
        .route("/test-ui/{*rest}", axum::routing::any(handle_any))
        .fallback(handle_any)
}

/// 记录主服务端口（由 `serve()` 在 bind 成功后调用）
pub fn set_main_port(port: u16) {
    let _ = MAIN_PORT.set(port);
}

pub async fn handle_any(mut req: Request<Body>) -> Response<Body> {
    if req.uri().path() == "/test-ui" {
        let location = match req.uri().query() {
            Some(query) => format!("/test-ui/?{}", query),
            None => "/test-ui/".to_string(),
        };
        return Response::builder()
            .status(StatusCode::PERMANENT_REDIRECT)
            .header(header::LOCATION, location)
            .body(Body::empty())
            .unwrap();
    }
    let path = strip_prefix(req.uri(), "/test-ui");
    if path != req.uri().path() {
        if let Ok(uri) = format!("{}{}", path, req.uri().query().map(|q| format!("?{}", q)).unwrap_or_default()).parse::<axum::http::Uri>() {
            *req.uri_mut() = uri;
        }
    }
    if path == "/v1" || path.starts_with("/v1/") {
        return proxy_to_model(req).await;
    }
    static_file(&path)
}

/// 去掉前缀（仅匹配整段前缀）
fn strip_prefix(uri: &axum::http::Uri, prefix: &str) -> String {
    let path = uri.path();
    match path.strip_prefix(prefix) {
        Some(rest) if rest.is_empty() => "/".to_string(),
        Some(rest) if rest.starts_with('/') => rest.to_string(),
        _ => path.to_string(),
    }
}

// ===== 反向代理（/v1/*） =====

async fn proxy_to_model(req: Request<Body>) -> Response<Body> {
    let Some(port) = resolve_target() else {
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "没有正在运行的模型");
    };

    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_else(|| req.uri().path().to_string());
    let url = format!("http://127.0.0.1:{}{}", port, path_and_query);

    let mut forward_headers = req.headers().clone();
    for key in [
        header::HOST,
        header::CONTENT_LENGTH,
        header::CONNECTION,
        // 不向上游声明压缩能力：本地代理不自动解压，SSE 场景更不该压缩
        header::ACCEPT_ENCODING,
        header::TRANSFER_ENCODING,
        header::UPGRADE,
        // Host 被改写为 127.0.0.1:<模型端口>，浏览器带来的 Origin（主服务地址）会被 vLLM 等
        // 按「Origin 与 Host 不一致」拒绝；代理即受信服务端客户端，去掉 Origin 即可
        header::ORIGIN,
    ] {
        forward_headers.remove(key);
    }

    let mut body_bytes = match axum::body::to_bytes(req.into_body(), PROXY_BODY_LIMIT).await {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, &format!("读取请求体失败: {}", e)),
    };

    // 原生测试页发送标准 OpenAI 请求；代理补 usage，并据 SSE 时间戳合成 prefill/decode timings
    let capture_timings = method == axum::http::Method::POST
        && path == "/v1/chat/completions"
        && normalize_chat_request(&mut body_bytes);

    let mut builder = http_client().request(method, &url);
    for (key, value) in forward_headers.iter() {
        builder = builder.header(key, value);
    }

    // t0 尽量贴近上游开始处理的时刻（后续用于估算 prefill 时长）
    let t0 = Instant::now();
    let upstream = match builder.body(body_bytes).send().await {
        Ok(r) => r,
        Err(e) => {
            return json_error(
                StatusCode::BAD_GATEWAY,
                &format!("模型服务不可达（127.0.0.1:{}）: {}", port, e),
            )
        }
    };

    let status = upstream.status();
    let mut out = Response::builder().status(status);
    for key in [header::CONTENT_TYPE, header::CACHE_CONTROL] {
        if let Some(value) = upstream.headers().get(&key) {
            out = out.header(&key, value.clone());
        }
    }

    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.starts_with("text/event-stream"))
        .unwrap_or(false);

    // 流式对话：透传 SSE 的同时统计并在 [DONE] 前追加 timings 记录。
    // 上游响应放进独立 task：浏览器断开/点 Stop 时丢弃 Body，AbortOnDrop 会 abort task，
    // 立即关闭上游连接，避免 vLLM 在客户端已离开后继续无限生成、占满引擎队列。
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, reqwest::Error>>(8);
    let upstream_task = tokio::spawn(async move {
        let mut upstream_stream = upstream.bytes_stream();
        while let Some(chunk) = upstream_stream.next().await {
            if tx.send(chunk).await.is_err() {
                break;
            }
        }
    });
    let guard = AbortOnDrop(upstream_task);
    let raw_stream = futures_util::stream::unfold((rx, guard), |(mut rx, guard)| async move {
        match rx.recv().await {
            Some(item) => Some((item, (rx, guard))),
            None => None,
        }
    });
    let stream: std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>> =
        if capture_timings && is_sse {
            Box::pin(sse_timings_stream(raw_stream, t0))
        } else {
            Box::pin(raw_stream.map(|r| {
                r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
            }))
        };

    out.body(Body::from_stream(stream))
        .unwrap_or_else(|_| json_error(StatusCode::INTERNAL_SERVER_ERROR, "构建代理响应失败"))
}

/// 客户端断开时 abort 上游转发 task，避免模型继续无效生成。
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// 归一化聊天请求：补 `stream_options.include_usage`，
/// 并兼容清理旧 llama-ui 缓存请求里的 llama.cpp 扩展字段。
/// 不注入 `max_tokens`：测试页不限制最大输出，由模型自身决定停止条件。
fn normalize_chat_request(body: &mut Bytes) -> bool {
    let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    let Some(obj) = value.as_object_mut() else {
        return false;
    };
    if obj.get("stream").and_then(|v| v.as_bool()) != Some(true) {
        return false;
    }

    for key in [
        "return_progress",
        "sse_ping_interval",
        "reasoning_format",
        "reasoning_control",
        "backend_sampling",
        "timings_per_token",
    ] {
        obj.remove(key);
    }

    if !obj.contains_key("stream_options") {
        obj.insert(
            "stream_options".to_string(),
            serde_json::json!({ "include_usage": true }),
        );
    }
    match serde_json::to_vec(&value) {
        Ok(bytes) => {
            *body = Bytes::from(bytes);
            true
        }
        Err(_) => false,
    }
}

// ===== SSE timings 合成（llama.cpp 兼容） =====

#[derive(Clone, Copy, Default)]
struct UsageInfo {
    prompt_n: u64,
    completion_n: u64,
    cached_n: u64,
}

struct SseTimingsState {
    buf: Vec<u8>,
    t0: Instant,
    t_first: Option<Instant>,
    t_last: Option<Instant>,
    content_chunks: u64,
    usage: Option<UsageInfo>,
    inner_done: bool,
}

enum RecordAction {
    /// 原样透传
    Forward,
    /// 用重写后的记录替换原记录（如：内容块内联实时 timings）
    Replace(Vec<u8>),
    /// 在记录之前追加一条合成记录（如：[DONE] 前的最终 timings）
    Prepend(Vec<u8>),
}

/// 从缓冲区取出一条完整 SSE 记录（以空行结尾）
fn take_record(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    let lf = buf.windows(2).position(|w| w == b"\n\n").map(|p| p + 2);
    let crlf = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
    let end = match (lf, crlf) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (x, y) => x.or(y),
    };
    end.map(|e| buf.drain(..e).collect())
}

fn process_record(record: &[u8], st: &mut SseTimingsState) -> RecordAction {
    let Ok(text) = std::str::from_utf8(record) else {
        return RecordAction::Forward;
    };
    let data_lines: Vec<&str> = text
        .split('\n')
        .filter_map(|line| line.trim_start_matches('\r').strip_prefix("data:"))
        .collect();

    // 结束标记：先把最终 timings 插到 [DONE] 之前
    if data_lines.iter().any(|p| p.trim() == "[DONE]") {
        return match build_timings_record(st) {
            Some(extra) => RecordAction::Prepend(extra),
            None => RecordAction::Forward,
        };
    }

    // 单条 data 的 JSON chunk：解析、统计，并给内容块内联实时 timings
    if data_lines.len() == 1 {
        let Ok(mut value) = serde_json::from_str::<serde_json::Value>(data_lines[0].trim()) else {
            return RecordAction::Forward;
        };

        if let Some(usage) = value.get("usage").filter(|u| !u.is_null()) {
            st.usage = Some(UsageInfo {
                prompt_n: usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
                completion_n: usage
                    .get("completion_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
                cached_n: usage
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
            });
        }

        let has_content = value
            .pointer("/choices/0/delta")
            .map(|delta| {
                ["content", "reasoning_content", "reasoning"].iter().any(|key| {
                    delta
                        .get(*key)
                        .and_then(|v| v.as_str())
                        .map(|s| !s.is_empty())
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);

        if has_content {
            let now = Instant::now();
            if st.t_first.is_none() {
                st.t_first = Some(now);
            }
            st.t_last = Some(now);
            st.content_chunks += 1;

            // 实时 timings（等价 llama.cpp 的 timings_per_token）：生成中即可显示 decode 速度
            if let Some(timings) = live_timings(st) {
                value["timings"] = timings;
                if let Ok(serialized) = serde_json::to_string(&value) {
                    return RecordAction::Replace(format!("data: {}\n\n", serialized).into_bytes());
                }
            }
        }
    }
    RecordAction::Forward
}

/// 生成中的累计 timings（仅 decode 维度；prompt 数据要等 usage 回来）
fn live_timings(st: &SseTimingsState) -> Option<serde_json::Value> {
    let t_first = st.t_first?;
    let t_last = st.t_last.unwrap_or(t_first);
    let predicted_ms = (t_last.saturating_duration_since(t_first).as_secs_f64() * 1000.0).max(1.0);
    Some(serde_json::json!({
        "predicted_n": st.content_chunks,
        "predicted_ms": predicted_ms.round() as u64,
        "cache_n": st.usage.map(|u| u.cached_n).unwrap_or(0),
    }))
}

/// 生成 llama.cpp 格式的 timings 记录（放在 [DONE] 之前）：
/// prompt_n / prompt_ms ≈ prefill（首 token 时延），predicted_n / predicted_ms ≈ decode
fn build_timings_record(st: &SseTimingsState) -> Option<Vec<u8>> {
    let t_first = st.t_first?;
    let t_last = st.t_last.unwrap_or(t_first);

    let predicted_n = st
        .usage
        .map(|u| u.completion_n)
        .filter(|n| *n > 0)
        .unwrap_or(st.content_chunks);
    if predicted_n == 0 {
        return None;
    }
    let prompt_n = st.usage.map(|u| u.prompt_n).unwrap_or(0);
    let cache_n = st.usage.map(|u| u.cached_n).unwrap_or(0);

    let prompt_ms = t_first.saturating_duration_since(st.t0).as_secs_f64() * 1000.0;
    // 至少 1ms，避免 UI 里 predicted_per_second 除零
    let predicted_ms = (t_last.saturating_duration_since(t_first).as_secs_f64() * 1000.0).max(1.0);

    let record = serde_json::json!({
        "choices": [],
        "timings": {
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms.round() as u64,
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms.round() as u64,
            "cache_n": cache_n,
        }
    });
    Some(format!("data: {}\n\n", record).into_bytes())
}

fn sse_timings_stream<S>(inner: S, t0: Instant) -> impl Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let state = SseTimingsState {
        buf: Vec::new(),
        t0,
        t_first: None,
        t_last: None,
        content_chunks: 0,
        usage: None,
        inner_done: false,
    };
    futures_util::stream::unfold((Box::pin(inner), state), |(mut inner, mut st)| async move {
        loop {
            if let Some(record) = take_record(&mut st.buf) {
                return match process_record(&record, &mut st) {
                    RecordAction::Forward => Some((Ok(Bytes::from(record)), (inner, st))),
                    RecordAction::Replace(new_record) => {
                        Some((Ok(Bytes::from(new_record)), (inner, st)))
                    }
                    RecordAction::Prepend(extra) => {
                        // 合成记录必须在原记录之前下发（如 timings 先于 [DONE]）
                        let mut out = extra;
                        out.extend_from_slice(&record);
                        Some((Ok(Bytes::from(out)), (inner, st)))
                    }
                };
            }
            if st.inner_done {
                if !st.buf.is_empty() {
                    let tail: Vec<u8> = st.buf.drain(..).collect();
                    let out = match process_record(&tail, &mut st) {
                        RecordAction::Forward => tail,
                        RecordAction::Replace(new_record) => new_record,
                        RecordAction::Prepend(extra) => {
                            let mut out = extra;
                            out.extend_from_slice(&tail);
                            out
                        }
                    };
                    return Some((Ok(Bytes::from(out)), (inner, st)));
                }
                return None;
            }
            match inner.next().await {
                Some(Ok(chunk)) => st.buf.extend_from_slice(&chunk),
                Some(Err(e)) => {
                    st.inner_done = true;
                    return Some((
                        Err(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            format!("上游流中断: {}", e),
                        )),
                        (inner, st),
                    ));
                }
                None => st.inner_done = true,
            }
        }
    })
}

// ===== 静态资源 =====

/// 原生测试页不注册 Service Worker；保留同 URL 的空实现用于清除旧 llama-ui 缓存。
const NOOP_SW: &str = r#"
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.map((key) => caches.delete(key)));
    await self.clients.claim();
  })());
});
"#;

fn static_file(path: &str) -> Response<Body> {
    let rel = path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };

    if rel == "sw.js" {
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/javascript; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("Service-Worker-Allowed", "/test-ui/")
            .body(Body::from(NOOP_SW))
            .unwrap();
    }

    if let Some(file) = UI_DIR.get_file(rel) {
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, mime_for(rel))
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from(file.contents()))
            .unwrap();
    }

    json_error(StatusCode::NOT_FOUND, &format!("Not Found: {}", path))
}

fn mime_for(path: &str) -> &'static str {
    match path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "webmanifest" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        "map" => "application/json",
        _ => "application/octet-stream",
    }
}

fn json_error(status: StatusCode, message: &str) -> Response<Body> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .body(Body::from(
            serde_json::json!({ "error": { "message": message, "type": "test_ui_error" } })
                .to_string(),
        ))
        .unwrap()
}

// ===== 命令（供 RPC 调用） =====

/// 绑定测试页代理目标，返回主服务端口（前端据此拼 iframe 地址）
pub fn start(port: Option<u16>) -> u16 {
    let t = target();
    let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
    g.port = port;
    *MAIN_PORT.get().unwrap_or(&7788)
}

/// 释放测试页与模型的绑定（模型停止时调用）
pub fn stop() {
    let t = target();
    let mut g = t.lock().unwrap_or_else(|e| e.into_inner());
    g.port = None;
}

// ===== 测试 =====

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};

    /// 全局 TARGET 为进程级状态，测试间串行避免互相干扰
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    async fn spawn_server(router: axum::Router) -> u16 {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind random port");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        port
    }

    fn set_target(port: u16) {
        let t = target();
        let mut g = t.lock().unwrap();
        g.port = Some(port);
    }

    #[test]
    fn normalizes_legacy_llama_ui_chat_request() {
        let mut body = Bytes::from(
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "stream": true,
                "return_progress": true,
                "sse_ping_interval": 1,
                "reasoning_format": "auto",
                "reasoning_control": true,
                "backend_sampling": false,
                "timings_per_token": true,
                "tools": [{ "type": "function", "function": { "name": "get_datetime" } }],
                "tool_choice": "auto"
            })
            .to_string(),
        );
        assert!(normalize_chat_request(&mut body));
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(value.get("max_tokens").is_none(), "不应自动设置 max_tokens");
        assert_eq!(value["stream_options"]["include_usage"], true);
        for key in [
            "return_progress",
            "sse_ping_interval",
            "reasoning_format",
            "reasoning_control",
            "backend_sampling",
            "timings_per_token",
        ] {
            assert!(value.get(key).is_none(), "应移除 llama.cpp 扩展字段 {}", key);
        }
        assert_eq!(value["tools"][0]["function"]["name"], "get_datetime");
        assert_eq!(value["tool_choice"], "auto");
    }

    #[test]
    fn respects_explicit_chat_token_limit() {
        let mut body = Bytes::from(
            serde_json::json!({
                "messages": [{ "role": "user", "content": "hi" }],
                "stream": true,
                "max_tokens": 128
            })
            .to_string(),
        );
        assert!(normalize_chat_request(&mut body));
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["max_tokens"], 128);
    }

    /// 模拟 vLLM：/v1/models + 流式 /v1/chat/completions（含 usage 块），其余 404
    /// 返回 (端口, 收到的 chat 请求体)
    async fn spawn_mock_upstream() -> (u16, Arc<Mutex<Option<String>>>) {
        let seen_body: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let seen_body_clone = seen_body.clone();
        let router = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{ "id": "mock-7b", "object": "model", "max_model_len": 4096 }]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |headers: axum::http::HeaderMap, body: String| {
                    let seen = seen_body_clone.clone();
                    async move {
                        // 模拟 vLLM：Origin 与 Host 不匹配时直接 400
                        if headers.get(header::ORIGIN).is_some() {
                            return json_error(
                                StatusCode::BAD_REQUEST,
                                "Origin header does not match this server; use --allowed-origin ORIGIN for a trusted origin",
                            );
                        }
                        *seen.lock().unwrap() = Some(body);
                        let stream = futures_util::stream::iter(vec![
                        Ok::<_, std::io::Error>(axum::body::Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                        )),
                        Ok(axum::body::Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                        )),
                        Ok(axum::body::Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n",
                        )),
                        Ok(axum::body::Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                        )),
                        Ok(axum::body::Bytes::from_static(
                            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":2,\"total_tokens\":13,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n\n",
                        )),
                        Ok(axum::body::Bytes::from_static(b"data: [DONE]\n\n")),
                    ]);
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .unwrap()
                    }
                }),
            );
        (spawn_server(router).await, seen_body)
    }

    #[tokio::test]
    async fn static_assets_and_proxy_work() {
        let _guard = TEST_LOCK.lock().unwrap();
        let (up_port, seen_body) = spawn_mock_upstream().await;
        set_target(up_port);
        let ui_port = spawn_server(routes()).await;
        let base = format!("http://127.0.0.1:{}", ui_port);
        let client = reqwest::Client::new();

        let strict = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let resp = strict
            .get(format!("{}/test-ui?x=1", base))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PERMANENT_REDIRECT);
        assert_eq!(resp.headers()[header::LOCATION], "/test-ui/?x=1");

        // 1) 原生 ESM 测试页与静态资源
        let resp = client.get(format!("{}/", base)).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let html = resp.text().await.unwrap();
        assert!(html.contains("./app.js"), "index.html 应引用原生 ESM");
        assert!(html.contains("./style.css"), "index.html 应引用原生 CSS");
        assert!(!html.contains("_app/immutable"), "不应再引用 llama-ui 构建产物");

        let resp = client.get(format!("{}/style.css", base)).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/css"));
        assert_eq!(resp.headers()[header::CACHE_CONTROL], "no-cache");

        let resp = client.get(format!("{}/app.js", base)).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/javascript"));
        let app = resp.text().await.unwrap();
        assert!(app.contains("/v1/chat/completions") || app.contains("./v1/chat/completions"));
        assert!(app.contains("Prefill") && app.contains("Decode"));
        assert!(app.contains("temperature: 0"), "测试页应固定 greedy 采样，避免投机解码长时间不接收 token");
        assert!(app.contains("reasoning-effort"), "测试页应提供思考强度设置");
        assert!(app.contains("renderLiveStats"), "测试页应实时更新 decode 速度");

        // 2) 未知路径与已删除的 llama.cpp 接口 -> 404 JSON
        for path in ["/chat/abc", "/missing.js", "/props", "/tools"] {
            let resp = client.get(format!("{}{}", base, path)).send().await.unwrap();
            assert_eq!(resp.status(), 404, "{} 应返回 404", path);
            assert!(resp.headers()[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .contains("application/json"));
        }

        // 3) Service Worker 替换为无缓存空实现：激活时清掉旧 Cache Storage
        let resp = client.get(format!("{}/sw.js", base)).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/javascript"));
        let sw = resp.text().await.unwrap();
        assert!(sw.contains("caches.keys()"), "SW 应清理旧缓存");
        assert!(!sw.contains("precacheAndRoute"), "SW 不应再缓存静态资源/API");

        // 4) /v1/* 透传（含 SSE 流式响应 + timings 合成）
        // 浏览器 POST 会带 Origin（主服务地址），代理不得透传给按 Host 校验 Origin 的上游
        let resp = client.get(format!("{}/v1/models", base)).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let resp = client
            .post(format!("{}/v1/chat/completions", base))
            .header(header::ORIGIN, "http://192.168.1.20:7788")
            .json(&serde_json::json!({
                "model": "mock-7b",
                "stream": true,
                "max_tokens": 128,
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "代理应剥离 Origin，避免上游按 Origin/Host 不一致拒绝");

        // 4a) 标准 OpenAI 请求只补 usage，不修改显式 max_tokens
        let echoed = seen_body.lock().unwrap().clone().unwrap_or_default();
        let upstream_body: serde_json::Value = serde_json::from_str(&echoed).unwrap();
        assert_eq!(upstream_body["max_tokens"], 128);
        assert_eq!(upstream_body["stream_options"]["include_usage"], true);
        assert_eq!(upstream_body["model"], "mock-7b");

        let text = resp.text().await.unwrap();
        assert!(text.contains("data: "), "SSE 数据应透传");
        assert!(text.contains("\"content\":\"hi\""), "内容块应透传并内联实时 timings");

        // 4b) 内容块内联了实时 timings
        let live_line = text
            .lines()
            .find(|l| l.contains("\"content\":\"hi\""))
            .unwrap();
        let live: serde_json::Value =
            serde_json::from_str(live_line.trim_start_matches("data: ")).unwrap();
        assert!(live["timings"]["predicted_n"].as_u64().unwrap_or(0) >= 1);
        assert!(live["timings"]["predicted_ms"].as_u64().unwrap_or(0) >= 1);

        // 4c) [DONE] 之前追加最终 timings 记录，数值来自 usage
        let done_idx = text.find("[DONE]").expect("应包含 [DONE]");
        let timings_idx = text.find("\"prompt_n\"").expect("应合成最终 timings");
        assert!(timings_idx < done_idx, "最终 timings 必须出现在 [DONE] 之前");
        let final_line = text
            .lines()
            .find(|l| l.contains("\"prompt_n\""))
            .unwrap()
            .trim_start_matches("data: ");
        let chunk: serde_json::Value = serde_json::from_str(final_line).unwrap();
        assert_eq!(chunk["timings"]["prompt_n"], 11);
        assert_eq!(chunk["timings"]["predicted_n"], 2);
        assert_eq!(chunk["timings"]["cache_n"], 3);
        assert!(chunk["timings"]["prompt_ms"].as_u64().is_some());
        assert!(chunk["timings"]["predicted_ms"].as_u64().unwrap_or(0) >= 1);
    }

    #[tokio::test]
    async fn falls_back_to_running_state_when_not_bound() {
        let _guard = TEST_LOCK.lock().unwrap();
        let ctx = test_ctx();
        set_ctx(ctx.clone());
        stop();
        assert_eq!(resolve_target(), None, "无绑定且无运行态时应为 None");

        *ctx.running_port.lock().unwrap() = Some(18999);
        assert_eq!(resolve_target(), Some(18999), "直接打开 /test-ui/ 时应回落到服务端运行态");

        // 前端显式绑定优先
        start(Some(18998));
        assert_eq!(resolve_target(), Some(18998));

        stop();
        assert_eq!(resolve_target(), Some(18999), "解绑后仍回落到真实运行态");
        *ctx.running_port.lock().unwrap() = None;
    }

    fn test_ctx() -> Arc<adm_core::Ctx> {
        let dir = std::env::temp_dir().join("adm-test-ctx");
        adm_core::Ctx::new(adm_core::Paths {
            data: dir.clone(),
            models: dir.join("models"),
            logs: dir.join("logs"),
            config: dir.join("config.json"),
        })
    }

    #[tokio::test]
    async fn proxy_without_model_returns_503() {
        let _guard = TEST_LOCK.lock().unwrap();
        let t = target();
        t.lock().unwrap().port = None;
        let ui_port = spawn_server(routes()).await;
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("http://127.0.0.1:{}/v1/models", ui_port))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 503);
        let resp = client
            .post(format!("http://127.0.0.1:{}/v1/chat/completions", ui_port))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 503);
    }
}
