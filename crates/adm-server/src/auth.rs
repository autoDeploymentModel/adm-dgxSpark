//! 鉴权：token 登录 → HttpOnly 会话 cookie；Host/Origin 白名单；失败限速。

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use adm_core::AppError;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rand::RngCore;
use serde::Deserialize;
use serde_json::json;

use crate::{AppSrv, ServeOptions};

const SESSION_TTL_SECS: u64 = 7 * 24 * 3600;
const MAX_FAILS: u32 = 5;
const FAIL_WINDOW: Duration = Duration::from_secs(10);

pub struct Auth {
    pub no_auth: bool,
    token: String,
    token_path: PathBuf,
    sessions_path: PathBuf,
    /// sid → 过期时间（unix 秒）
    sessions: Mutex<HashMap<String, u64>>,
    /// IP → (连续失败次数, 最后一次失败时间)
    fails: Mutex<HashMap<String, (u32, Instant)>>,
    allow: Vec<String>,
}

impl Auth {
    pub fn load(data: &Path, opts: &ServeOptions) -> Result<Self, AppError> {
        let token_path = data.join("token");
        let sessions_path = data.join("sessions.json");

        let existing = std::fs::read_to_string(&token_path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let token = opts
            .token
            .clone()
            .or_else(|| std::env::var("ADM_TOKEN").ok().filter(|s| !s.trim().is_empty()))
            .or(existing.clone())
            .unwrap_or_else(gen_token);
        if existing.as_deref() != Some(token.as_str()) {
            write_secret(&token_path, &token)?;
        }

        let sessions = load_sessions(&sessions_path);

        let mut allow = vec!["127.0.0.1".to_string(), "localhost".to_string(), "::1".to_string()];
        allow.extend(crate::local_ipv4s());
        if opts.host != "0.0.0.0" && opts.host != "::" {
            allow.push(opts.host.clone());
        }
        allow.extend(opts.allow_hosts.iter().cloned());

        Ok(Self {
            no_auth: opts.no_auth,
            token,
            token_path,
            sessions_path,
            sessions: Mutex::new(sessions),
            fails: Mutex::new(HashMap::new()),
            allow,
        })
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn token_path(&self) -> &Path {
        &self.token_path
    }

    /// Host 头白名单（防 DNS rebinding）。host 形如 `host:port` 或 `[::1]:port`。
    ///
    /// IP 字面量一律放行：公网/直连 IP 不经域名解析就到本机，rebinding 攻击必须借助域名才会被浏览器送往回环地址。
    pub fn host_allowed(&self, host: Option<&str>) -> bool {
        let Some(raw) = host else { return true };
        let h = raw.trim();
        let host_only = if let Some(rest) = h.strip_prefix('[') {
            rest.split(']').next().unwrap_or(rest)
        } else {
            h.rsplit_once(':').map(|(a, _)| a).unwrap_or(h)
        };
        if host_only.parse::<std::net::IpAddr>().is_ok() {
            return true;
        }
        self.allow.iter().any(|a| a.eq_ignore_ascii_case(host_only))
    }

    pub fn session_valid(&self, headers: &HeaderMap) -> bool {
        let Some(sid) = cookie_value(headers, "adm_session") else {
            return false;
        };
        let now = now_secs();
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        match sessions.get(&sid) {
            Some(exp) if *exp > now => true,
            Some(_) => {
                sessions.remove(&sid);
                false
            }
            None => false,
        }
    }

    /// CLI / 脚本用：`Authorization: Bearer <token>`
    pub fn bearer_valid(&self, headers: &HeaderMap) -> bool {
        let Some(raw) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let Some(tok) = raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")) else {
            return false;
        };
        ct_eq(tok.trim().as_bytes(), self.token.as_bytes())
    }

    fn rate_limited(&self, ip: &str) -> bool {
        let fails = self.fails.lock().unwrap_or_else(|e| e.into_inner());
        match fails.get(ip) {
            Some((count, last)) if *count >= MAX_FAILS && last.elapsed() < FAIL_WINDOW => true,
            _ => false,
        }
    }

    fn note_failure(&self, ip: &str) {
        let mut fails = self.fails.lock().unwrap_or_else(|e| e.into_inner());
        let entry = fails.entry(ip.to_string()).or_insert((0, Instant::now()));
        if entry.1.elapsed() >= FAIL_WINDOW {
            *entry = (1, Instant::now());
        } else {
            entry.0 += 1;
            entry.1 = Instant::now();
        }
    }

    fn issue_session(&self, ip: &str, token: &str) -> Result<String, LoginError> {
        if self.rate_limited(ip) {
            return Err(LoginError::RateLimited);
        }
        if !ct_eq(token.as_bytes(), self.token.as_bytes()) {
            self.note_failure(ip);
            return Err(LoginError::BadToken);
        }
        let sid = gen_token();
        {
            let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let now = now_secs();
            sessions.retain(|_, exp| *exp > now);
            sessions.insert(sid.clone(), now + SESSION_TTL_SECS);
            persist_sessions(&self.sessions_path, &sessions);
        }
        Ok(sid)
    }

    fn revoke(&self, headers: &HeaderMap) {
        if let Some(sid) = cookie_value(headers, "adm_session") {
            let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            sessions.remove(&sid);
            persist_sessions(&self.sessions_path, &sessions);
        }
    }
}

pub enum LoginError {
    BadToken,
    RateLimited,
}

#[derive(Deserialize)]
pub struct LoginReq {
    pub token: String,
}

pub async fn login(
    State(srv): State<Arc<AppSrv>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(req): Json<LoginReq>,
) -> Response {
    let ip = addr.ip().to_string();
    match srv.auth.issue_session(&ip, req.token.trim()) {
        Ok(sid) => (
            StatusCode::OK,
            [(
                header::SET_COOKIE,
                format!(
                    "adm_session={}; HttpOnly; SameSite=Strict; Path=/; Max-Age={}",
                    sid, SESSION_TTL_SECS
                ),
            )],
            Json(json!({"ok": true, "data": {"authed": true}})),
        )
            .into_response(),
        Err(LoginError::RateLimited) => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"ok": false, "code": "rate_limited", "error": "too many attempts, retry later"})),
        )
            .into_response(),
        Err(LoginError::BadToken) => (
            StatusCode::UNAUTHORIZED,
            Json(json!({"ok": false, "code": "unauthorized", "error": "token 无效"})),
        )
            .into_response(),
    }
}

pub async fn logout(State(srv): State<Arc<AppSrv>>, headers: HeaderMap) -> Response {
    srv.auth.revoke(&headers);
    (
        StatusCode::OK,
        [(
            header::SET_COOKIE,
            "adm_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0".to_string(),
        )],
        Json(json!({"ok": true, "data": {"authed": false}})),
    )
        .into_response()
}

pub async fn session_info() -> Response {
    Json(json!({"ok": true, "data": {"authed": true}})).into_response()
}

/// 受保护路由中间件：Host 白名单 + 会话校验（`--no-auth` 时跳过鉴权）
pub async fn require(
    State(srv): State<Arc<AppSrv>>,
    req: Request,
    next: Next,
) -> Response {
    let host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok());
    if !srv.auth.host_allowed(host) {
        return (
            StatusCode::MISDIRECTED_REQUEST,
            Json(json!({"ok": false, "code": "bad_host", "error": "Host 不在白名单内"})),
        )
            .into_response();
    }
    if srv.auth.no_auth || srv.auth.session_valid(req.headers()) || srv.auth.bearer_valid(req.headers()) {
        return next.run(req).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"ok": false, "code": "unauthorized", "error": "未登录或会话已过期"})),
    )
        .into_response()
}

pub fn is_authed(srv: &AppSrv, headers: &HeaderMap) -> bool {
    srv.auth.no_auth || srv.auth.session_valid(headers)
}

fn cookie_value(headers: &HeaderMap, name: &str) -> Option<String> {
    let raw = headers.get(header::COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        let part = part.trim();
        if let Some(v) = part.strip_prefix(&format!("{}=", name)) {
            return Some(v.to_string());
        }
    }
    None
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn gen_token() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_secret(path: &Path, value: &str) -> Result<(), AppError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, value).map_err(|e| AppError::msg(format!("写入 token 失败: {}", e)))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn load_sessions(path: &Path) -> HashMap<String, u64> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let now = now_secs();
    serde_json::from_str::<HashMap<String, u64>>(&text)
        .map(|m| m.into_iter().filter(|(_, exp)| *exp > now).collect())
        .unwrap_or_default()
}

fn persist_sessions(path: &Path, sessions: &HashMap<String, u64>) {
    if let Ok(text) = serde_json::to_string(sessions) {
        let _ = write_secret(path, &text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth_with(allow: &[&str]) -> Auth {
        Auth {
            no_auth: false,
            token: "t".into(),
            token_path: PathBuf::new(),
            sessions_path: PathBuf::new(),
            sessions: Mutex::new(HashMap::new()),
            fails: Mutex::new(HashMap::new()),
            allow: allow.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn host_allowed_accepts_ip_literals_any_port() {
        let a = auth_with(&["127.0.0.1", "localhost"]);
        assert!(a.host_allowed(Some("8.8.8.8:7788")));
        assert!(a.host_allowed(Some("8.8.8.8")));
        assert!(a.host_allowed(Some("[2001:db8::1]:7788")));
        assert!(a.host_allowed(Some("127.0.0.1:7788")));
    }

    #[test]
    fn host_allowed_rejects_unknown_domains() {
        let a = auth_with(&["127.0.0.1", "localhost"]);
        assert!(a.host_allowed(Some("localhost:7788")));
        assert!(!a.host_allowed(Some("evil.example.com")));
        assert!(!a.host_allowed(Some("evil.example.com:7788")));
        assert!(a.host_allowed(None));
    }

    #[test]
    fn host_allowed_honors_allow_list_domains() {
        let a = auth_with(&["adm.example.com"]);
        assert!(a.host_allowed(Some("adm.example.com:443")));
        assert!(a.host_allowed(Some("ADM.example.com")));
    }
}
