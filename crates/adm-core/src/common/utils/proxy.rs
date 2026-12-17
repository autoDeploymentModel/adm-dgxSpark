// 本地代理配置（设置页「代理」Tab 的 proxy_url）
//
// 用途共用同一份配置：
//   ① 模型 / SD 文件下载：reqwest 客户端挂 Proxy，且镜像策略切 Direct（直接用源链接）；
//   ② docker pull / git fetch 等子进程注入代理 env（走 apply_subprocess_proxy）；
//   ③ 标准 dockerd 拉镜像需把代理写入 daemon.json `proxies` 并重启服务
//      （settings.rs 的 save_docker_proxy_config，复用镜像加速的提权安装/重启链路）。

use std::sync::Arc;
use crate::ctx::Ctx;
use std::time::Duration;

use crate::common::error::AppError;
use crate::common::utils::download::MirrorPolicy;

const DOWNLOAD_UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// 从设置读取代理地址（trim 后；空 = 未配置）。读取失败按未配置处理。
pub async fn proxy_url(app: &Arc<Ctx>) -> String {
    match crate::pages::settings::load_settings(app.clone()).await {
        Ok(s) => s.proxy_url.trim().to_string(),
        Err(_) => String::new(),
    }
}

/// 日志脱敏：`scheme://user:pass@host` → `scheme://***@host`
pub(crate) fn redact_proxy(raw: &str) -> String {
    if let Some(pos) = raw.find("://") {
        let (scheme, rest) = raw.split_at(pos + 3);
        if let Some(at) = rest.rfind('@') {
            return format!("{}***@{}", scheme, &rest[at + 1..]);
        }
    }
    raw.to_string()
}

/// 给子进程注入设置页代理 env（git / curl 等外部网络命令用）。
/// 代理为空返回 false 不改动；非空时同时设置大小写代理变量与本地 NO_PROXY。
pub fn apply_subprocess_proxy(cmd: &mut tokio::process::Command, proxy: &str) -> bool {
    let proxy = proxy.trim();
    if proxy.is_empty() {
        return false;
    }
    let no_proxy = "localhost,127.0.0.0/8,::1";
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        cmd.env(key, proxy);
    }
    for key in ["NO_PROXY", "no_proxy"] {
        cmd.env(key, no_proxy);
    }
    true
}

/// 构造 reqwest 代理（模型 / SD 文件下载客户端用）。
/// 未配置返回 None；地址无效时写 WARN 日志并按未配置处理（不阻塞下载）。
pub async fn reqwest_proxy(app: &Arc<Ctx>) -> Option<reqwest::Proxy> {
    let raw = proxy_url(app).await;
    if raw.is_empty() {
        return None;
    }
    match reqwest::Proxy::all(raw.clone()) {
        Ok(p) => {
            crate::common::utils::logger::write_log("INFO", "PROXY", &format!("模型下载走代理: {}", redact_proxy(&raw)));
            Some(p)
        }
        Err(e) => {
            crate::common::utils::logger::write_log("WARN", "PROXY", &format!("代理地址 {} 无效，下载走直连: {}", redact_proxy(&raw), e));
            None
        }
    }
}

/// 模型 / SD 文件下载所需的 HTTP 客户端 + 源选择策略（构建一次，各下载点复用）。
pub struct DownloadHttp {
    pub client: reqwest::Client,
    /// 开启代理 → Direct（源链接直下）；否则 HfMirrorFirst（先 hf-mirror 加速）
    pub mirror_policy: MirrorPolicy,
}

/// 构建下载客户端：开启代理时客户端挂代理且源策略为 Direct（避免镜像替换）；
/// `timeout` 传 None 表示不设请求超时（大文件下载可能远超 10 分钟）。
pub async fn build_download_http(
    app: &Arc<Ctx>,
    timeout: Option<Duration>,
) -> Result<DownloadHttp, AppError> {
    let proxy = reqwest_proxy(app).await;
    let mut builder = reqwest::Client::builder().user_agent(DOWNLOAD_UA);
    if let Some(t) = timeout {
        builder = builder.timeout(t);
    }
    if let Some(p) = &proxy {
        builder = builder.proxy(p.clone());
    }
    let client = builder
        .build()
        .map_err(|e| AppError::msg(format!("创建下载客户端失败: {}", e)))?;
    Ok(DownloadHttp {
        client,
        mirror_policy: if proxy.is_some() {
            MirrorPolicy::Direct
        } else {
            MirrorPolicy::HfMirrorFirst
        },
    })
}