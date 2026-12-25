//! 与运行中的 `adm-dgxSpark serve` 通信（自动发现端口 + Bearer token）。

use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

pub struct Endpoint {
    pub base: String,
    pub token: String,
}

pub fn data_dir() -> PathBuf {
    adm_core::Paths::resolve()
        .map(|p| p.data)
        .unwrap_or_else(|_| PathBuf::from("."))
}

pub fn read_token() -> Option<String> {
    if let Ok(v) = std::env::var("ADM_TOKEN") {
        let t = v.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    let path = data_dir().join("token");
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// 读取 `adm.pid` 并探测 `/api/health`；不可达返回 None
pub async fn detect() -> Option<Endpoint> {
    let pid_path = data_dir().join("adm.pid");
    let raw = std::fs::read_to_string(pid_path).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let port = v.get("port").and_then(|p| p.as_u64())? as u16;
    let base = format!("http://127.0.0.1:{}", port);
    if health(&base).await.is_none() {
        return None;
    }
    Some(Endpoint {
        base,
        token: read_token().unwrap_or_default(),
    })
}

pub async fn health(base: &str) -> Option<Value> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?;
    let resp = client.get(format!("{}/api/health", base)).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

pub async fn rpc(ep: &Endpoint, cmd: &str, args: Value) -> Result<Value, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(24 * 3600))
        .build()
        .map_err(|e| format!("创建 HTTP 客户端失败: {}", e))?;
    let resp = client
        .post(format!("{}/api/rpc/{}", ep.base, cmd))
        .header("authorization", format!("Bearer {}", ep.token))
        .header("content-type", "application/json")
        .body(args.to_string())
        .send()
        .await
        .map_err(|e| format!("请求失败: {}", e))?;
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("响应解析失败（HTTP {}）: {}", status, e))?;
    if body.get("ok").and_then(|v| v.as_bool()) == Some(true) {
        Ok(body.get("data").cloned().unwrap_or(Value::Null))
    } else {
        Err(body
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("未知错误")
            .to_string())
    }
}

/// 命令缺少服务时的统一提示
pub async fn require_server() -> Endpoint {
    match detect().await {
        Some(ep) => ep,
        None => {
            eprintln!(
                "未检测到运行中的 adm-dgxSpark 服务（{}）。请先执行 `adm-dgxSpark serve` 或 `systemctl start adm`。",
                data_dir().join("adm.pid").display()
            );
            adm_core::common::utils::logger::cli_event(
                "ERROR",
                "未检测到运行中的 adm-dgxSpark 服务，命令中止",
                serde_json::json!({
                    "phase": "error",
                    "exit": 4,
                    "reason": "service_unavailable",
                }),
            );
            std::process::exit(4);
        }
    }
}
