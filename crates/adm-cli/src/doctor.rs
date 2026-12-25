//! `adm-dgxSpark doctor`：本机环境自检（docker / GPU / 端口 / 数据目录 / token 权限 / 残留容器）。

use std::process::Command;

use serde_json::{json, Value};

fn run(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub async fn collect() -> Value {
    let paths = adm_core::Paths::resolve().ok();
    let data_dir = paths.as_ref().map(|p| p.data.display().to_string());
    let data_ok = paths
        .as_ref()
        .map(|p| p.data.is_dir() && std::fs::write(p.data.join(".doctor"), b"1").is_ok())
        .unwrap_or(false);
    if let Some(p) = paths.as_ref() {
        let _ = std::fs::remove_file(p.data.join(".doctor"));
    }

    let token_path = paths.as_ref().map(|p| p.data.join("token"));
    let token_exists = token_path.as_ref().map(|p| p.exists()).unwrap_or(false);
    #[cfg(unix)]
    let token_mode = token_path
        .as_ref()
        .and_then(|p| {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(p).ok().map(|m| format!("{:o}", m.permissions().mode() & 0o777))
        })
        .unwrap_or_default();
    #[cfg(not(unix))]
    let token_mode = String::new();

    let server = crate::client::detect().await.map(|ep| json!({ "base": ep.base, "reachable": true }));

    let docker_version = run_docker(&["version", "--format", "{{.Server.Version}}"]);
    let docker_err = if docker_version.is_none() {
        docker_output(&["info"]).map(|o| {
            String::from_utf8_lossy(&o.stderr)
                .trim()
                .lines()
                .last()
                .unwrap_or("")
                .to_string()
        })
    } else {
        None
    };

    let gpu = run("nvidia-smi", &["--query-gpu=name,memory.total", "--format=csv,noheader"]);
    let containers = run_docker(&[
        "ps",
        "-a",
        "--filter",
        "name=adm-",
        "--format",
        "{{.Names}}",
    ])
    .filter(|s| !s.is_empty());

    json!({
        "os": { "name": std::env::consts::OS, "arch": std::env::consts::ARCH },
        "data": { "dir": data_dir, "writable": data_ok },
        "token": { "exists": token_exists, "mode": token_mode },
        "server": server,
        "docker": { "ok": docker_version.is_some(), "version": docker_version, "error": docker_err },
        "gpu": gpu,
        "leftoverContainers": containers,
    })
}

/// 与运行期一致地调用 docker（免密 sudo / sg shim 兜底）
fn docker_command() -> Command {
    adm_core::common::utils::platform::docker_cmd()
}

fn docker_output(args: &[&str]) -> Option<std::process::Output> {
    docker_command().args(args).output().ok()
}

fn run_docker(args: &[&str]) -> Option<String> {
    let out = docker_output(args)?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn print_human(v: &Value) {
    let mark = |ok: bool| if ok { "✓" } else { "✗" };
    let data_ok = v["data"]["writable"].as_bool().unwrap_or(false);
    let docker_ok = v["docker"]["ok"].as_bool().unwrap_or(false);
    let token_ok = v["token"]["exists"].as_bool().unwrap_or(false);
    let server_ok = v["server"].is_object();

    println!("{} 操作系统        {} {}", mark(true), v["os"]["name"].as_str().unwrap_or("?"), v["os"]["arch"].as_str().unwrap_or(""));
    println!("{} 数据目录        {}", mark(data_ok), v["data"]["dir"].as_str().unwrap_or("<unknown>"));
    println!(
        "{} token           {}{}",
        mark(token_ok),
        if token_ok { "已生成" } else { "缺失（首次 serve 时自动生成）" },
        if v["token"]["mode"].as_str().unwrap_or("").is_empty() {
            String::new()
        } else {
            format!("（权限 {}）", v["token"]["mode"].as_str().unwrap_or(""))
        }
    );
    println!(
        "{} Web 服务        {}",
        mark(server_ok),
        if server_ok {
            format!("运行中 {}", v["server"]["base"].as_str().unwrap_or(""))
        } else {
            "未运行".to_string()
        }
    );
    println!(
        "{} Docker          {}",
        mark(docker_ok),
        if docker_ok {
            format!("Server {}", v["docker"]["version"].as_str().unwrap_or(""))
        } else {
            v["docker"]["error"].as_str().unwrap_or("不可用").to_string()
        }
    );
    println!(
        "{} GPU             {}",
        mark(v["gpu"].as_str().map(|s| !s.is_empty()).unwrap_or(false)),
        v["gpu"].as_str().unwrap_or("未检测到 nvidia-smi")
    );
    if let Some(list) = v["leftoverContainers"].as_str() {
        println!("! 残留容器        {}", list.replace('\n', ", "));
    }
}
