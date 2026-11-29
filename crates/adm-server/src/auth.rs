//! 鉴权：token 登录 → HttpOnly 会话 cookie；失败限速。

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

        Ok(Self {
            no_auth: opts.no_auth,
            token,
            token_path,
            sessions_path,
            sessions: Mutex::new(sessions),
            fails: Mutex::new(HashMap::new()),
        })
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn token_path(&self) -> &Path {
        &self.token_path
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
        Ok(sid) => {
            adm_core::common::utils::logger::web_event(
                "INFO",
                adm_core::common::utils::logger::category::AUTH,
                "AUTH",
                &format!("登录成功 ip={}", ip),
                json!({"event": "login.ok", "ip": ip}),
            );
            (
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
            .into_response()
        }
        Err(LoginError::RateLimited) => {
            adm_core::common::utils::logger::web_event(
                "WARN",
                adm_core::common::utils::logger::category::AUTH,
                "AUTH",
                &format!("登录被限速 ip={}", ip),
                json!({"event": "login.rate_limited", "ip": ip}),
            );
            (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"ok": false, "code": "rate_limited", "error": "too many attempts, retry later"})),
        )
            .into_response()
        }
        Err(LoginError::BadToken) => {
            adm_core::common::utils::logger::web_event(
                "WARN",
                adm_core::common::utils::logger::category::AUTH,
                "AUTH",
                &format!("登录失败（token 无效） ip={}", ip),
                json!({"event": "login.bad_token", "ip": ip}),
            );
            (
            StatusCode::UNAUTHORIZED,
            Json(json!({"ok": false, "code": "unauthorized", "error": "token 无效"})),
        )
            .into_response()
        }
    }
}

pub async fn logout(
    State(srv): State<Arc<AppSrv>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Response {
    srv.auth.revoke(&headers);
    adm_core::common::utils::logger::web_event(
        "INFO",
        adm_core::common::utils::logger::category::AUTH,
        "AUTH",
        &format!("退出登录 ip={}", addr.ip()),
        json!({"event": "logout", "ip": addr.ip().to_string()}),
    );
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

/// 受保护路由中间件：会话校验（`--no-auth` 时跳过鉴权）
pub async fn require(
    State(srv): State<Arc<AppSrv>>,
    req: Request,
    next: Next,
) -> Response {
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

