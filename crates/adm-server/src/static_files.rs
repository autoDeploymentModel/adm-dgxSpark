//! 静态资源：默认内嵌（include_dir），`--web-dir` 时从磁盘读（开发热更新）。

use std::path::PathBuf;
use std::sync::Arc;

use adm_core::AppError;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};

use crate::{auth, AppSrv};

static WEB: include_dir::Dir<'_> = include_dir::include_dir!("$CARGO_MANIFEST_DIR/../../web");

pub enum StaticSource {
    Embedded,
    Disk(PathBuf),
}

impl StaticSource {
    pub fn new(dir: Option<PathBuf>) -> Result<Self, AppError> {
        match dir {
            Some(d) => {
                if !d.is_dir() {
                    return Err(AppError::msg(format!("--web-dir 不是目录: {}", d.display())));
                }
                Ok(Self::Disk(d))
            }
            None => Ok(Self::Embedded),
        }
    }

    fn read(&self, rel: &str) -> Option<Vec<u8>> {
        match self {
            Self::Embedded => WEB
                .get_file(rel)
                .map(|f| f.contents().to_vec()),
            Self::Disk(dir) => {
                let root = dir.canonicalize().ok()?;
                let path = dir.join(rel).canonicalize().ok()?;
                if !path.starts_with(&root) {
                    return None;
                }
                std::fs::read(path).ok()
            }
        }
    }
}

/// 规范化请求路径：去掉前导 `/`，拒绝 `..`
fn normalize(path: &str) -> Option<String> {
    let trimmed = path.trim_start_matches('/');
    if trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return None;
    }
    if trimmed.is_empty() {
        Some("index.html".to_string())
    } else {
        Some(trimmed.to_string())
    }
}

fn mime_for(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

pub async fn serve(State(srv): State<Arc<AppSrv>>, req: Request) -> Response {
    let path = req.uri().path().to_string();

    if path == "/api" || path.starts_with("/api/") {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({"ok": false, "code": "not_found", "error": "未知接口"})),
        )
            .into_response();
    }

    if !auth::is_authed(&srv, req.headers()) {
        // 未登录：只放行登录页本身，其余一律 401
        if path == "/" || path == "/index.html" || path == "/login" {
            return Html(LOGIN_HTML).into_response();
        }
        return (StatusCode::UNAUTHORIZED, "未登录").into_response();
    }

    let Some(rel) = normalize(&path) else {
        return (StatusCode::BAD_REQUEST, "非法路径").into_response();
    };

    let mut served = rel.clone();
    let mut body = srv.web.read(&rel);
    if body.is_none() && !rel.contains('.') {
        // SPA 回退（hash 路由只需要 `/`，这里兜底直接访问子路径）
        served = "index.html".to_string();
        body = srv.web.read(&served);
    }
    let Some(bytes) = body else {
        return (StatusCode::NOT_FOUND, "Not Found").into_response();
    };

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, mime_for(&served)),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        bytes,
    )
        .into_response()
}

const LOGIN_HTML: &str = r#"<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADM-BE 登录</title>
<style>
  :root{color-scheme:dark}
  *{box-sizing:border-box}
  body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;background:#0f1115;color:#e6e8ee;font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif}
  .card{width:360px;padding:28px;border:1px solid #23262e;border-radius:14px;background:#15181e;box-shadow:0 18px 60px rgba(0,0,0,.5)}
  h1{margin:0 0 6px;font-size:18px;font-weight:600}
  p{margin:0 0 20px;color:#8b93a5;font-size:12px}
  input{width:100%;padding:10px 12px;border-radius:8px;border:1px solid #2a2f3a;background:#0f1218;color:#e6e8ee;font-size:14px;outline:none}
  input:focus{border-color:#4f7cff}
  button{margin-top:14px;width:100%;padding:10px;border:0;border-radius:8px;background:#4f7cff;color:#fff;font-size:14px;font-weight:500;cursor:pointer}
  button:disabled{opacity:.6;cursor:default}
  .err{margin-top:12px;color:#ff6b6b;font-size:12px;min-height:18px}
  code{background:#0f1218;border:1px solid #23262e;border-radius:4px;padding:1px 5px;font-size:12px}
</style></head>
<body>
<form class="card" id="f">
  <h1>ADM-BE 控制台</h1>
  <p>输入访问 token（服务器上执行 <code>adm token</code> 查看）</p>
  <input id="t" type="password" placeholder="token" autocomplete="current-password" autofocus>
  <button id="b" type="submit">登录</button>
  <div class="err" id="e"></div>
</form>
<script>
(function(){
  var f=document.getElementById('f'),t=document.getElementById('t'),b=document.getElementById('b'),e=document.getElementById('e');
  async function login(token){
    b.disabled=true;e.textContent='';
    try{
      var r=await fetch('/api/auth/login',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({token:token})});
      if(r.ok){history.replaceState({},'', '/');location.replace('/');return;}
      var j=await r.json().catch(function(){return {};});
      e.textContent=r.status===429?'尝试次数过多，请稍后重试':(j.error||'登录失败');
    }catch(err){e.textContent='无法连接服务器';}
    b.disabled=false;
  }
  f.addEventListener('submit',function(ev){ev.preventDefault();login(t.value.trim());});
  var q=new URLSearchParams(location.search).get('token');
  if(q){t.value=q;login(q);}
})();
</script>
</body></html>"#;

#[cfg(test)]
mod tests {
    use super::LOGIN_HTML;

    #[test]
    fn login_page_token_command_matches_cli_name() {
        let hint = format!("<code>{} token</code>", adm_core::CLI_NAME);
        assert!(
            LOGIN_HTML.contains(&hint),
            "登录页应提示 `{} token`",
            adm_core::CLI_NAME
        );
    }
}
