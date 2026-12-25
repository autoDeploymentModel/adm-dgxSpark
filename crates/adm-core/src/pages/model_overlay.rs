//! 模型叠加层下载（`RemoteModel.model_overlay`）。
//!
//! 有些「去审查 / abliterated」模型只公开了少量替换张量（例如 DeepSeek-V4.1-Flash-1214 的
//! `attn.wo_b` 张量，26 层共 104 个、651 MiB），而完整的基座权重已经下载在
//! `<data>/models/<base_model>/`。本模块把基座复制成一个独立的 `<data>/models/<model_id>/`，
//! 再从公开整包仓库按 HTTP Range 取回这些替换张量并原地写入对应 offset：
//!
//! - 替换张量按**基座 safetensors 头里的 data_offsets** 定位并写入，因此输出仍是标准
//!   safetensors，且布局 / 文件大小与基座分片一致；
//! - 未涉及的分片与文件直接硬链接（不额外占磁盘、不重下）；
//! - 基座必须已下载完成（`.done` + `local_weights_complete`），否则直接报错让用户先下载基座；
//! - 叠加层仓库本身可能是 gated（需要 HF 登录），所以这里不访问 gated 叠加层仓库，而是从
//!   公开的整包来源仓库按张量名取同一份权重（`repo` / `revision` 由清单指定并固定 SHA）；
//! - 输出目录写入 `model_overlay.json` 记录基座、来源 revision、替换张量与分片，便于审计。
//!
//! 取回范围按张量名从远端 safetensors 头解析得到（不假设与基座布局相同）；每层 4 个张量
//! 共 104 次 Range 请求（每个 4 B / 10 KB / 16 KB / 25 MiB），不下载整包。

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

use crate::bail;
use crate::common::error::AppError;
use crate::common::types::ModelOverlaySpec;
use crate::common::utils::download::{cancelled_error, is_cancelled, MirrorPolicy};
use crate::common::utils::logger;
use crate::common::utils::proxy::{build_download_http, DownloadHttp};
use crate::ctx::Ctx;
use crate::pages::model_list::{finish_model_download, DownloadCleanupGuard};
use crate::pages::tensorfold::{disk_free_gib, local_weights_complete};

/// safetensors 头 JSON 最大 64 MiB（DeepSeek-V4.1 的一个分片约 0.5 MiB；给足余量）。
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// 单次 Range 请求的最大字节数（当前最大张量 26,214,400 B；给足余量）。
const MAX_RANGE_BYTES: u64 = 128 * 1024 * 1024;
/// 复制大分片的缓冲区大小。
const COPY_BUF_BYTES: usize = 8 * 1024 * 1024;
/// 进度事件最小间隔（百分比变化时仍会节流合并）。
const PROGRESS_INTERVAL: Duration = Duration::from_millis(400);
/// 叠加时预留的磁盘余量（GiB），避免写满根分区。
const FREE_RESERVE_GIB: f64 = 4.0;

/// 基座是否可以复用：`<data>/models/<base_model>/.done` 存在且权重文件齐全
/// （config.json / tokenizer.json / index.json 及 index 引用的所有分片，且量化配置为 EXL3+mul1）。
pub(crate) fn base_is_ready(data_dir: &Path, base_model: &str) -> bool {
    let base_model = base_model.trim();
    if base_model.is_empty()
        || base_model == "."
        || base_model == ".."
        || base_model.contains('/')
        || base_model.contains('\\')
    {
        return false;
    }
    let dir = data_dir.join("models").join(base_model);
    dir.join(".done").is_file() && local_weights_complete(&dir)
}

/// 下载一个叠加模型：校验规格与基座 → 叠加（Range 取替换张量）→ `.done` + 拉镜像。
///
/// 调用方（`model_list::download_model`）已创建下载取消标志、检查互斥并 `create_dir_all` 了
/// `model_dir`；本函数负责把空目录替换成最终目录（失败/取消时不留下半成品）。
pub(crate) async fn download_overlay_model(
    app: Arc<Ctx>,
    model_id: &str,
    model_dir: &Path,
    data_dir: &Path,
    spec: &ModelOverlaySpec,
    vllm_image: Option<String>,
    cancel_flag: Arc<AtomicBool>,
) -> Result<(), AppError> {
    let _guard = DownloadCleanupGuard::new(app.clone(), model_id.to_string());

    let names = expand_tensor_names(spec).map_err(|e| {
        AppError::msg(format!("模型 {} 的 model_overlay 配置无效: {}", model_id, e))
    })?;

    if !base_is_ready(data_dir, &spec.base_model) {
        bail!(
            "模型 {} 需要复用基座模型 {}，但基座尚未下载完成或权重不完整。请先下载并完成基座模型 {}，再回来下载本模型。",
            model_id,
            spec.base_model.trim(),
            spec.base_model.trim()
        );
    }
    if model_dir.join(".done").exists() {
        bail!("模型 {} 已下载完成，无需重复下载", model_id);
    }

    let http = build_download_http(&app, None).await?;
    let revision = if spec.revision.trim().is_empty() {
        "main"
    } else {
        spec.revision.trim()
    };
    let prefixes = source_prefixes(http.mirror_policy, spec.repo.trim(), revision);

    logger::write_log(
        "INFO",
        "DOWNLOAD",
        &format!(
            "[{}] 叠加模型：复用基座 {}（不重下整包），从 {} @ {} 取 {} 个替换张量（{}→{} 层）",
            model_id,
            spec.base_model.trim(),
            spec.repo.trim(),
            revision,
            names.len(),
            spec.layer_min,
            spec.layer_max
        ),
    );

    match build_overlay_file(
        &app,
        model_id,
        data_dir,
        model_dir,
        spec,
        &names,
        &http,
        &prefixes,
        &cancel_flag,
    )
    .await
    {
        Ok(total_bytes) => {
            logger::write_log(
                "INFO",
                "DOWNLOAD",
                &format!(
                    "[{}] 叠加权重写入完成（写入 {} 字节：基座副本 + 替换张量），开始收尾",
                    model_id, total_bytes
                ),
            );
            finish_model_download(&app, model_id, model_dir, vllm_image).await;
            Ok(())
        }
        Err(e) if is_cancelled(&e) => {
            app.emit(
                "download-cancelled",
                json!({ "model_id": model_id, "type": "model" }),
            )
            .ok();
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// 候选源前缀（末尾带 `/`）。未配置代理时与普通 URL 下载一致先 hf-mirror、再回退 huggingface.co；
/// 配置代理时只用 huggingface.co（代理已能访问源站，镜像可能滞后）。
fn source_prefixes(policy: MirrorPolicy, repo: &str, revision: &str) -> Vec<String> {
    let rel = format!("{}/resolve/{}/", repo, revision);
    match policy {
        MirrorPolicy::HfMirrorFirst => vec![
            format!("https://hf-mirror.com/{}", rel),
            format!("https://huggingface.co/{}", rel),
        ],
        MirrorPolicy::Direct => vec![format!("https://huggingface.co/{}", rel)],
    }
}

fn is_safe_relative_path(value: &str) -> bool {
    if value.is_empty() || value.contains('\\') {
        return false;
    }
    let path = Path::new(value);
    !path.is_absolute()
        && path.components().next().is_some()
        && path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// 校验 `model_overlay` 并展开为具体张量名（按层号升序、`tensors` 顺序）。
fn expand_tensor_names(spec: &ModelOverlaySpec) -> Result<Vec<String>, String> {
    let base = spec.base_model.trim();
    if base.is_empty() || base == "." || base == ".." || base.contains('/') || base.contains('\\') {
        return Err("base_model 必须是单个模型目录名（如 DeepSeek-V4.1-Flash-1214）".to_string());
    }
    let repo = spec.repo.trim();
    let repo_parts: Vec<&str> = repo.split('/').collect();
    if repo_parts.len() != 2
        || repo_parts
            .iter()
            .any(|p| p.is_empty() || p.chars().any(char::is_whitespace))
    {
        return Err("repo 必须形如 org/name（来源整包仓库）".to_string());
    }
    let revision = spec.revision.trim();
    if !revision.is_empty()
        && (!revision
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            || revision.contains(".."))
    {
        return Err("revision 只能包含字母、数字、. _ -（或留空使用 main）".to_string());
    }
    let template = spec.tensor_template.trim();
    if template.is_empty() || !template.contains("{layer}") || !template.contains("{tensor}") {
        return Err("tensor_template 必须包含 {layer} 与 {tensor} 占位符".to_string());
    }
    if spec.tensors.is_empty() {
        return Err("tensors 不能为空".to_string());
    }
    if spec.tensors.iter().any(|t| t.is_empty() || t.contains('{') || t.contains('}')) {
        return Err("tensors 中的名字不能为空且不能包含花括号".to_string());
    }
    let unique: HashSet<&str> = spec.tensors.iter().map(|s| s.as_str()).collect();
    if unique.len() != spec.tensors.len() {
        return Err("tensors 不能有重复项".to_string());
    }
    if spec.layer_min > spec.layer_max {
        return Err(format!(
            "layer_min ({}) 不能大于 layer_max ({})",
            spec.layer_min, spec.layer_max
        ));
    }
    let layer_count = spec.layer_max as u64 - spec.layer_min as u64 + 1;
    if layer_count > 4096 || layer_count.saturating_mul(spec.tensors.len() as u64) > 131_072 {
        return Err("layer 范围或张量数量过大（最多 4096 层且最多 131072 个张量）".to_string());
    }

    let mut names = Vec::with_capacity((layer_count as usize) * spec.tensors.len());
    let mut seen = HashSet::new();
    for layer in spec.layer_min..=spec.layer_max {
        for suffix in &spec.tensors {
            let name = template
                .replace("{layer}", &layer.to_string())
                .replace("{tensor}", suffix);
            if !seen.insert(name.clone()) {
                return Err(format!("展开后的张量名重复: {}", name));
            }
            names.push(name);
        }
    }
    Ok(names)
}

/// 解析 safetensors 头（含 8 字节小端头长度的完整前缀），返回 data_start 与各张量元信息。
fn parse_safetensors_header(bytes: &[u8]) -> Result<HeaderInfo, String> {
    if bytes.len() < 8 {
        return Err("safetensors 头不足 8 字节".to_string());
    }
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if hlen == 0 || hlen > MAX_HEADER_BYTES {
        return Err(format!("safetensors 头长度 {} 无效", hlen));
    }
    let hlen_usize = usize::try_from(hlen).map_err(|_| "safetensors 头过长".to_string())?;
    if bytes.len() < 8 + hlen_usize {
        return Err(format!(
            "safetensors 头长度 {} 超出已读取的 {} 字节",
            hlen,
            bytes.len()
        ));
    }
    let v: Value = serde_json::from_slice(&bytes[8..8 + hlen_usize])
        .map_err(|e| format!("safetensors 头 JSON 解析失败: {}", e))?;
    let obj = v.as_object().ok_or_else(|| "safetensors 头不是 JSON 对象".to_string())?;
    let mut tensors = BTreeMap::new();
    let mut max_end = 0u64;
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("张量 {} 缺少 dtype", name))?
            .to_string();
        let offs = meta
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("张量 {} 缺少 data_offsets", name))?;
        if offs.len() != 2 {
            return Err(format!("张量 {} 的 data_offsets 长度不是 2", name));
        }
        let begin = offs[0]
            .as_u64()
            .ok_or_else(|| format!("张量 {} 的 data_offsets[0] 不是整数", name))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| format!("张量 {} 的 data_offsets[1] 不是整数", name))?;
        if begin > end {
            return Err(format!("张量 {} 的 data_offsets 无效: {} > {}", name, begin, end));
        }
        let shape_arr = meta
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("张量 {} 缺少 shape", name))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            shape.push(
                dim.as_u64()
                    .ok_or_else(|| format!("张量 {} 的 shape 含非整数", name))?,
            );
        }
        tensors.insert(
            name.clone(),
            TensorMeta {
                begin,
                end,
                dtype,
                shape,
            },
        );
        if end > max_end {
            max_end = end;
        }
    }
    Ok(HeaderInfo {
        data_start: 8 + hlen,
        tensors,
        max_end,
    })
}

/// 读取本地 safetensors 文件的头；返回 (头信息, 文件大小)。同时校验数据区不超出文件大小。
fn read_local_header(path: &Path) -> Result<(HeaderInfo, u64), String> {
    use std::io::Read;
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("打开 {} 失败: {}", path.display(), e))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("读取 {} 元数据失败: {}", path.display(), e))?
        .len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("读取 {} 头长度失败: {}", path.display(), e))?;
    let hlen = u64::from_le_bytes(len_buf);
    if hlen == 0 || hlen > MAX_HEADER_BYTES || 8u64.saturating_add(hlen) > file_len {
        return Err(format!(
            "{} 不是有效的 safetensors（头长度 {}，文件 {} 字节）",
            path.display(),
            hlen,
            file_len
        ));
    }
    let mut buf = vec![0u8; 8 + hlen as usize];
    buf[..8].copy_from_slice(&len_buf);
    f.read_exact(&mut buf[8..])
        .map_err(|e| format!("读取 {} safetensors 头失败: {}", path.display(), e))?;
    let info = parse_safetensors_header(&buf)?;
    if info
        .data_start
        .checked_add(info.max_end)
        .map(|x| x > file_len)
        .unwrap_or(true)
    {
        return Err(format!(
            "{} 的张量数据超出文件大小（{} 字节）",
            path.display(),
            file_len
        ));
    }
    Ok((info, file_len))
}

/// 一个替换张量：写入本地副本的 `dest_offset`，数据来自远端分片的 `src_offset`，长度 `len`。
#[derive(Debug, Clone, PartialEq, Eq)]
struct Patch {
    tensor: String,
    dest_offset: u64,
    src_offset: u64,
    len: u64,
}

struct ShardPlan {
    shard: String,
    base_path: PathBuf,
    patches: Vec<Patch>,
    /// 远端分片完整大小（用于校验 Range 的 Content-Range 总长）。
    src_total: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorMeta {
    begin: u64,
    end: u64,
    dtype: String,
    shape: Vec<u64>,
}

impl TensorMeta {
    fn len(&self) -> u64 {
        self.end.saturating_sub(self.begin)
    }
}

struct HeaderInfo {
    data_start: u64,
    tensors: BTreeMap<String, TensorMeta>,
    max_end: u64,
}

/// 为单个张量生成 patch：形状 / dtype / 字节长度必须与基座完全一致（叠加只换数值不改布局）。
fn plan_patch(
    tensor: &str,
    base: &TensorMeta,
    src: &TensorMeta,
    base_data_start: u64,
    src_data_start: u64,
) -> Result<Patch, String> {
    if base.dtype != src.dtype {
        return Err(format!(
            "张量 {} 的 dtype 不一致（基座 {}，来源 {}）",
            tensor, base.dtype, src.dtype
        ));
    }
    if base.shape != src.shape {
        return Err(format!(
            "张量 {} 的 shape 不一致（基座 {:?}，来源 {:?}）",
            tensor, base.shape, src.shape
        ));
    }
    if base.len() != src.len() {
        return Err(format!(
            "张量 {} 的字节长度不一致（基座 {}，来源 {}）",
            tensor,
            base.len(),
            src.len()
        ));
    }
    if base.len() == 0 {
        return Err(format!("张量 {} 的字节长度为 0", tensor));
    }
    Ok(Patch {
        tensor: tensor.to_string(),
        dest_offset: base_data_start + base.begin,
        src_offset: src_data_start + src.begin,
        len: base.len(),
    })
}

fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let rest = value.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let total: u64 = total.trim().parse().ok()?;
    let (a, b) = range.split_once('-')?;
    let start: u64 = a.trim().parse().ok()?;
    let end: u64 = b.trim().parse().ok()?;
    if start > end || end >= total {
        return None;
    }
    Some((start, end, total))
}

/// 带 Range 的 GET：按 `prefixes` 顺序尝试（镜像 → 源站），必须返回 206 且 Content-Range 与
/// 请求一致；返回 `(数据, 远端文件总大小)`。响应体按流式读取，不会因为服务器忽略 Range
/// 返回 200 而把整包读入内存（状态码不是 206 直接视为失败）。
async fn range_get(
    client: &reqwest::Client,
    prefixes: &[String],
    file: &str,
    start: u64,
    end: u64,
    expected_total: Option<u64>,
    cancel: &Arc<AtomicBool>,
) -> Result<(Vec<u8>, u64), AppError> {
    if start > end {
        return Err(AppError::msg(format!("无效的 Range: {}-{}", start, end)));
    }
    let expect = end
        .checked_sub(start)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| AppError::msg("Range 长度溢出"))?;
    if expect > MAX_RANGE_BYTES {
        return Err(AppError::msg(format!(
            "Range 长度 {} 字节超过上限 {} 字节",
            expect, MAX_RANGE_BYTES
        )));
    }

    let mut last_err = String::new();
    for prefix in prefixes {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled_error());
        }
        let url = format!("{}/{}", prefix.trim_end_matches('/'), file.trim_start_matches('/'));
        let resp = match client
            .get(&url)
            .header(reqwest::header::RANGE, format!("bytes={}-{}", start, end))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("{} 请求失败: {}", url, e);
                continue;
            }
        };
        let status = resp.status();
        if status != reqwest::StatusCode::PARTIAL_CONTENT {
            last_err = format!("{} 返回 HTTP {}（期望 206 Partial Content）", url, status.as_u16());
            continue;
        }
        let content_range = resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let Some((got_start, got_end, total)) = parse_content_range(content_range) else {
            last_err = format!("{} 的 Content-Range 无效: {:?}", url, content_range);
            continue;
        };
        if got_start != start || got_end != end {
            last_err = format!(
                "{} 的 Content-Range 与请求不符: 请求 {}-{}，返回 {}",
                url, start, end, content_range
            );
            continue;
        }
        if let Some(exp) = expected_total {
            if total != exp {
                last_err = format!(
                    "{} 的远端文件总大小 {} 与已解析的 {} 不一致（镜像可能不是同一版本）",
                    url, total, exp
                );
                continue;
            }
        }

        let expect_usize = usize::try_from(expect).unwrap_or(usize::MAX);
        let mut buf: Vec<u8> = Vec::with_capacity(expect_usize.min(32 * 1024 * 1024));
        let mut stream = resp.bytes_stream();
        let mut failure: Option<String> = None;
        while let Some(item) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                return Err(cancelled_error());
            }
            match item {
                Ok(chunk) => {
                    if buf.len() as u64 + chunk.len() as u64 > expect {
                        failure = Some("响应体超过 Range 请求长度".to_string());
                        break;
                    }
                    buf.extend_from_slice(&chunk);
                }
                Err(e) => {
                    failure = Some(format!("读取响应体失败: {}", e));
                    break;
                }
            }
        }
        if let Some(f) = failure {
            last_err = format!("{}: {}", url, f);
            continue;
        }
        if buf.len() as u64 != expect {
            last_err = format!(
                "{} 的响应体长度 {} 与 Range 请求的 {} 字节不一致",
                url,
                buf.len(),
                expect
            );
            continue;
        }
        return Ok((buf, total));
    }

    Err(AppError::msg(format!(
        "读取叠加张量 {} 的 Range {}-{} 失败（已尝试 {} 个来源）：{}",
        file,
        start,
        end,
        prefixes.len(),
        if last_err.is_empty() {
            "无可用来源".to_string()
        } else {
            last_err
        }
    )))
}

/// 读取远端 safetensors 头：先取前 8 字节得到头长度，再取完整头；两次都走 Range。
async fn fetch_remote_header(
    client: &reqwest::Client,
    prefixes: &[String],
    file: &str,
    cancel: &Arc<AtomicBool>,
) -> Result<(HeaderInfo, u64), AppError> {
    let (first, total) = range_get(client, prefixes, file, 0, 7, None, cancel).await?;
    let hlen = u64::from_le_bytes(first[..8].try_into().unwrap());
    if hlen == 0 || hlen > MAX_HEADER_BYTES {
        bail!("远端分片 {} 不是有效的 safetensors（头长度 {}）", file, hlen);
    }
    let header_end = 8u64
        .checked_add(hlen)
        .and_then(|x| x.checked_sub(1))
        .ok_or_else(|| AppError::msg(format!("远端分片 {} 的头长度溢出", file)))?;
    if header_end >= total {
        bail!(
            "远端分片 {} 的 safetensors 头（{} 字节）超出文件大小（{} 字节）",
            file,
            header_end + 1,
            total
        );
    }
    let (rest, _) = range_get(
        client,
        prefixes,
        file,
        8,
        header_end,
        Some(total),
        cancel,
    )
    .await?;
    let mut all = Vec::with_capacity(header_end as usize + 1);
    all.extend_from_slice(&first);
    all.extend_from_slice(&rest);
    let info = parse_safetensors_header(&all)
        .map_err(|e| AppError::msg(format!("解析远端分片 {} 的 safetensors 头失败: {}", file, e)))?;
    if info
        .data_start
        .checked_add(info.max_end)
        .map(|x| x > total)
        .unwrap_or(true)
    {
        bail!(
            "远端分片 {} 的张量数据超出其文件大小（{} 字节）",
            file,
            total
        );
    }
    Ok((info, total))
}

fn collect_relative_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), AppError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("读取目录 {} 失败: {}", dir.display(), e))?;
    let mut children: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        children.push(entry.path());
    }
    children.sort();
    for path in children {
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| format!("读取 {} 元数据失败: {}", path.display(), e))?;
        if meta.is_dir() {
            collect_relative_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|_| AppError::msg(format!("路径 {} 不在基座目录内", path.display())))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_str);
        }
    }
    Ok(())
}

/// 基座里不需要复制的文件：完成标记、hfd 下载状态、残留的 .part/.aria2、旧叠加元数据。
fn skip_base_file(rel: &str) -> bool {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    rel == ".done"
        || base == ".done"
        || rel == ".hfd"
        || rel.starts_with(".hfd/")
        || base.ends_with(".part")
        || base.ends_with(".aria2")
        || base == "model_overlay.json"
        || rel == ".DS_Store"
}

/// 进度事件限流器：bytes 进度 + 速度；同时更新 AppState 的 downloading_progress（0..=100）。
struct ProgressMeter {
    app: Arc<Ctx>,
    model_id: String,
    total: u64,
    done: u64,
    started: Instant,
    last_emit: Instant,
    last_pct: u8,
    file: String,
}

impl ProgressMeter {
    fn new(app: Arc<Ctx>, model_id: &str, total: u64) -> Self {
        Self {
            app,
            model_id: model_id.to_string(),
            total,
            done: 0,
            started: Instant::now(),
            last_emit: Instant::now(),
            last_pct: 255,
            file: String::new(),
        }
    }

    fn set_file(&mut self, file: &str) {
        self.file = file.to_string();
    }

    fn add_total(&mut self, extra: u64) {
        self.total = self.total.saturating_add(extra);
    }

    fn add(&mut self, n: u64) {
        self.done = self.done.saturating_add(n).min(self.total);
        self.emit(false);
    }

    fn finish(&mut self) {
        self.done = self.total;
        self.emit(true);
    }

    fn emit(&mut self, force: bool) {
        let now = Instant::now();
        let pct = if self.total == 0 {
            0u8
        } else {
            ((self.done.min(self.total) as u128 * 100 / self.total as u128) as u8).min(100)
        };
        if !force && pct == self.last_pct && now.duration_since(self.last_emit) < PROGRESS_INTERVAL {
            return;
        }
        let elapsed = self.started.elapsed().as_secs_f64();
        let speed = if elapsed > 0.05 {
            (self.done as f64 / elapsed) as u64
        } else {
            0
        };
        self.app
            .emit(
                "download-progress",
                json!({
                    "model_id": &self.model_id,
                    "progress": pct,
                    "speed": speed,
                    "downloaded": self.done,
                    "total": self.total,
                    "file": &self.file,
                    "type": "model",
                }),
            )
            .ok();
        if let Ok(mut map) = self.app.st().downloading_progress.lock() {
            map.insert(self.model_id.clone(), pct);
        }
        if let Ok(mut map) = self.app.st().downloading_phase.lock() {
            if !self.file.is_empty() {
                map.insert(self.model_id.clone(), self.file.clone());
            }
        }
        self.last_emit = now;
        self.last_pct = pct;
    }
}

/// 叠加层分阶段提示：更新 `downloading_phase` 并发出带当前百分比的 `download-progress`
/// （`file` = 当前动作；规划阶段尚无字节进度，用于卡片显示“正在干什么”）。
fn emit_overlay_stage(app: &Arc<Ctx>, model_id: &str, stage: &str) {
    let pct = app
        .st()
        .downloading_progress
        .lock()
        .ok()
        .and_then(|m| m.get(model_id).copied())
        .unwrap_or(0);
    if let Ok(mut map) = app.st().downloading_phase.lock() {
        map.insert(model_id.to_string(), stage.to_string());
    }
    app.emit(
        "download-progress",
        json!({
            "model_id": model_id,
            "progress": pct,
            "file": stage,
            "type": "model",
        }),
    )
    .ok();
}

/// 复制失败/取消时自动清理暂存目录；成功 rename 前调用 `disarm()`。
struct StagingGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

async fn copy_file_with_progress(
    src: &Path,
    dst: &Path,
    cancel: &Arc<AtomicBool>,
    meter: &mut ProgressMeter,
    label: &str,
) -> Result<(), AppError> {
    meter.set_file(label);
    let mut reader = tokio::fs::File::open(src)
        .await
        .map_err(|e| format!("打开基座文件 {} 失败: {}", src.display(), e))?;
    let mut writer = tokio::fs::File::create(dst)
        .await
        .map_err(|e| format!("创建 {} 失败: {}", dst.display(), e))?;
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled_error());
        }
        let n = reader
            .read(&mut buf)
            .await
            .map_err(|e| format!("读取 {} 失败: {}", src.display(), e))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .await
            .map_err(|e| format!("写入 {} 失败: {}", dst.display(), e))?;
        meter.add(n as u64);
    }
    writer
        .flush()
        .await
        .map_err(|e| format!("刷新 {} 失败: {}", dst.display(), e))?;
    Ok(())
}

/// 实际执行叠加：规划 → 复制基座 → Range 取张量并写入副本 → 写元数据 → 原子 rename 到 `model_dir`。
/// 返回写入总量（复制字节 + 下载字节）。取消 / 失败时不修改 `model_dir`。
#[allow(clippy::too_many_arguments)]
async fn build_overlay_file(
    app: &Arc<Ctx>,
    model_id: &str,
    data_dir: &Path,
    model_dir: &Path,
    spec: &ModelOverlaySpec,
    names: &[String],
    http: &DownloadHttp,
    prefixes: &[String],
    cancel: &Arc<AtomicBool>,
) -> Result<u64, AppError> {
    let base_model = spec.base_model.trim();
    let base_dir = data_dir.join("models").join(base_model);
    let index_path = base_dir.join("model.safetensors.index.json");
    let index_text = tokio::fs::read_to_string(&index_path)
        .await
        .map_err(|e| format!("读取基座 index {} 失败: {}", index_path.display(), e))?;
    let index: Value = serde_json::from_str(&index_text)
        .map_err(|e| format!("解析基座 index 失败: {}", e))?;
    let weight_map = index
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| AppError::msg("基座 model.safetensors.index.json 缺少 weight_map"))?;

    // 按基座 index 把待替换张量分到各自分片（同一层的张量可能跨分片，按 index 实际映射）。
    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for name in names {
        let shard = weight_map
            .get(name)
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                AppError::msg(format!(
                    "基座模型 {} 的 index 中找不到张量 {}（基座版本可能不匹配）",
                    base_model, name
                ))
            })?;
        if !is_safe_relative_path(shard) {
            bail!("基座 index 里的分片路径不安全: {}", shard);
        }
        by_shard
            .entry(shard.to_string())
            .or_default()
            .push(name.clone());
    }

    // 进度初始化：此时总字节数未知，先发 0% 与当前阶段。
    app.st()
        .downloading_progress
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(model_id.to_string(), 0u8);
    emit_overlay_stage(app, model_id, "规划叠加层：检查待改写分片");

    // ===== 规划：读基座头 + 远端头，计算每张量的读写 offset =====
    let mut plans: Vec<ShardPlan> = Vec::with_capacity(by_shard.len());
    let mut copy_bytes: u64 = 0;
    let mut fetch_bytes: u64 = 0;
    for (idx, (shard, tensor_names)) in by_shard.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled_error());
        }
        let base_path = base_dir.join(shard);
        emit_overlay_stage(
            app,
            model_id,
            &format!(
                "规划叠加层 {}/{}：检查基座分片 {}",
                idx + 1,
                by_shard.len(),
                shard
            ),
        );
        let (base_hdr, base_size) = read_local_header(&base_path)
            .map_err(|e| AppError::msg(format!("读取基座分片 {} 失败: {}", shard, e)))?;
        emit_overlay_stage(
            app,
            model_id,
            &format!(
                "规划叠加层 {}/{}：读取来源分片头 {}",
                idx + 1,
                by_shard.len(),
                shard
            ),
        );
        let (src_hdr, src_total) =
            fetch_remote_header(&http.client, prefixes, shard, cancel).await?;
        let mut patches = Vec::with_capacity(tensor_names.len());
        for tensor in tensor_names {
            let b = base_hdr.tensors.get(tensor).ok_or_else(|| {
                AppError::msg(format!(
                    "基座分片 {} 中找不到张量 {}（index 与权重不一致）",
                    shard, tensor
                ))
            })?;
            let s = src_hdr.tensors.get(tensor).ok_or_else(|| {
                AppError::msg(format!(
                    "来源分片 {} 中找不到张量 {}（来源版本可能不匹配）",
                    shard, tensor
                ))
            })?;
            let patch = plan_patch(tensor, b, s, base_hdr.data_start, src_hdr.data_start)
                .map_err(|e| AppError::msg(format!("无法叠加 {}: {}", shard, e)))?;
            fetch_bytes = fetch_bytes
                .checked_add(patch.len)
                .ok_or_else(|| AppError::msg("叠加张量总字节数溢出"))?;
            patches.push(patch);
        }
        copy_bytes = copy_bytes
            .checked_add(base_size)
            .ok_or_else(|| AppError::msg("叠加副本总字节数溢出"))?;
        logger::write_log(
            "INFO",
            "DOWNLOAD",
            &format!(
                "[{}] 叠加计划 {}/{}: {} → {} 个张量（复制 {:.2} GiB，下载 {:.1} MiB）",
                model_id,
                idx + 1,
                by_shard.len(),
                shard,
                patches.len(),
                base_size as f64 / 1024.0 / 1024.0 / 1024.0,
                patches.iter().map(|p| p.len).sum::<u64>() as f64 / 1024.0 / 1024.0
            ),
        );
        plans.push(ShardPlan {
            shard: shard.clone(),
            base_path,
            patches,
            src_total,
        });
    }

    let total = copy_bytes
        .checked_add(fetch_bytes)
        .ok_or_else(|| AppError::msg("叠加总字节数溢出"))?;
    let free = disk_free_gib(data_dir);
    if free > 0.0 {
        let required = total as f64 / 1024.0 / 1024.0 / 1024.0 + FREE_RESERVE_GIB;
        if free < required {
            bail!(
                "磁盘空间不足：叠加模型需要约 {:.1} GiB（含预留 {:.0} GiB），当前可用 {:.1} GiB",
                required,
                FREE_RESERVE_GIB,
                free
            );
        }
    }

    let mut meter = ProgressMeter::new(app.clone(), model_id, total);
    meter.set_file("创建叠加层暂存目录");
    meter.emit(true);

    // ===== 暂存目录：先写入，成功后整体 rename 到 model_dir =====
    let staging_root = data_dir.join(".overlay-tmp");
    let staging_dir = staging_root.join(model_id);
    let mut staging_guard = StagingGuard::new(staging_dir.clone());
    if staging_dir.exists() {
        tokio::fs::remove_dir_all(&staging_dir)
            .await
            .map_err(|e| format!("清理旧叠加暂存目录失败: {}", e))?;
    }
    tokio::fs::create_dir_all(&staging_dir)
        .await
        .map_err(|e| format!("创建叠加暂存目录失败: {}", e))?;
    // 目前 model_dir 只可能是 download_model 刚建的空目录（.done 不存在已在入口拒绝）。
    if model_dir.exists() {
        tokio::fs::remove_dir_all(model_dir)
            .await
            .map_err(|e| format!("清理旧模型目录失败: {}", e))?;
    }

    // ===== 1) 基座文件：无关文件硬链接，待改写分片完整复制 =====
    let rewritten: HashSet<&str> = plans.iter().map(|p| p.shard.as_str()).collect();
    let mut base_files: Vec<String> = Vec::new();
    collect_relative_files(&base_dir, &base_dir, &mut base_files)?;
    base_files.sort();
    meter.set_file("硬链接基座未改写文件");
    meter.emit(true);
    for rel in &base_files {
        if skip_base_file(rel) || rewritten.contains(rel.as_str()) {
            continue;
        }
        let src = base_dir.join(rel);
        let dst = staging_dir.join(rel);
        if let Some(parent) = dst.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("创建目录 {} 失败: {}", parent.display(), e))?;
        }
        match tokio::fs::hard_link(&src, &dst).await {
            Ok(()) => {}
            Err(e) => {
                // 极少数文件系统不支持硬链接（或跨卷）：退化为完整复制并计入进度。
                let size = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
                logger::write_log(
                    "WARN",
                    "DOWNLOAD",
                    &format!(
                        "[{}] 硬链接 {} 失败（{}），改为复制",
                        model_id, rel, e
                    ),
                );
                meter.add_total(size);
                let label = format!("复制基座文件：{}", rel);
                copy_file_with_progress(&src, &dst, cancel, &mut meter, &label).await?;
            }
        }
    }

    for (idx, plan) in plans.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled_error());
        }
        let dst = staging_dir.join(&plan.shard);
        if let Some(parent) = dst.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("创建目录 {} 失败: {}", parent.display(), e))?;
        }
        let label = format!(
            "复制叠加分片 {}/{}：{}",
            idx + 1,
            plans.len(),
            plan.shard
        );
        copy_file_with_progress(&plan.base_path, &dst, cancel, &mut meter, &label).await?;
    }

    // ===== 2) Range 取替换张量并写入副本 =====
    let mut tensor_idx: usize = 0;
    for plan in &plans {
        let dst = staging_dir.join(&plan.shard);
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .open(&dst)
            .await
            .map_err(|e| format!("打开叠加副本 {} 失败: {}", dst.display(), e))?;
        for patch in &plan.patches {
            if cancel.load(Ordering::Relaxed) {
                return Err(cancelled_error());
            }
            tensor_idx += 1;
            // 先发当前张量再发起 Range：25 MiB 张量取回期间卡片能看到正在写哪个张量。
            meter.set_file(&format!(
                "写入替换张量 {}/{}：{}",
                tensor_idx,
                names.len(),
                patch.tensor
            ));
            meter.emit(true);
            let end = patch
                .src_offset
                .checked_add(patch.len)
                .and_then(|x| x.checked_sub(1))
                .ok_or_else(|| AppError::msg(format!("张量 {} 的源 offset 溢出", patch.tensor)))?;
            let (buf, total_seen) = range_get(
                &http.client,
                prefixes,
                &plan.shard,
                patch.src_offset,
                end,
                Some(plan.src_total),
                cancel,
            )
            .await?;
            if total_seen != plan.src_total || buf.len() as u64 != patch.len {
                bail!(
                    "张量 {} 的 Range 返回异常：期望 {} 字节，得到 {} 字节（远端总大小 {}，计划 {}）",
                    patch.tensor,
                    patch.len,
                    buf.len(),
                    total_seen,
                    plan.src_total
                );
            }
            file.seek(tokio::io::SeekFrom::Start(patch.dest_offset))
                .await
                .map_err(|e| format!("定位叠加副本 {} 失败: {}", dst.display(), e))?;
            file.write_all(&buf)
                .await
                .map_err(|e| format!("写入叠加副本 {} 失败: {}", dst.display(), e))?;
            meter.add(patch.len);
        }
        file.flush()
            .await
            .map_err(|e| format!("刷新叠加副本 {} 失败: {}", dst.display(), e))?;
    }

    // ===== 3) 审计元数据 + 原子发布 =====
    meter.set_file("写入叠加元数据并发布模型目录");
    meter.emit(true);
    let mut rewritten_list: Vec<&str> = rewritten.iter().copied().collect();
    rewritten_list.sort();
    let meta = json!({
        "schema": 1,
        "model_id": model_id,
        "base_model": base_model,
        "source_repo": spec.repo.trim(),
        "source_revision": if spec.revision.trim().is_empty() { "main" } else { spec.revision.trim() },
        "tensor_template": spec.tensor_template.trim(),
        "tensors": spec.tensors,
        "layer_min": spec.layer_min,
        "layer_max": spec.layer_max,
        "rewritten_shards": rewritten_list,
        "tensor_count": names.len(),
        "bytes_replaced": fetch_bytes,
        "bytes_copied": copy_bytes,
        "created_at": chrono::Utc::now().to_rfc3339(),
        "note": "基座权重副本 + 按张量名从公开整包仓库 Range 取回的替换张量；未重下整包",
    });
    let meta_path = staging_dir.join("model_overlay.json");
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)
        .map_err(|e| format!("写入叠加元数据失败: {}", e))?;

    if let Some(parent) = model_dir.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("创建模型父目录失败: {}", e))?;
    }
    tokio::fs::rename(&staging_dir, model_dir)
        .await
        .map_err(|e| format!("发布叠加模型目录失败: {}", e))?;
    staging_guard.disarm();
    meter.set_file("叠加层写入完成，拉取引擎镜像");
    meter.finish();
    // 尽力清掉空的暂存根目录（失败不影响结果）。
    let _ = std::fs::remove_dir(&staging_root);

    logger::write_log(
        "INFO",
        "DOWNLOAD",
        &format!(
            "[{}] 叠加完成：{} 个张量、{} 个改写分片（复制 {:.2} GiB + 下载 {:.1} MiB）",
            model_id,
            names.len(),
            rewritten.len(),
            copy_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            fetch_bytes as f64 / 1024.0 / 1024.0
        ),
    );

    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "adm-test-overlay-{}-{}-{}",
            tag,
            std::process::id(),
            nanos
        ))
    }

    fn sample_spec() -> ModelOverlaySpec {
        ModelOverlaySpec {
            base_model: "DeepSeek-V4.1-Flash-1214".to_string(),
            repo: "zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit".to_string(),
            revision: "d4c6d9e802c506488d9c10170fb90ef1b663979e".to_string(),
            tensor_template: "layers.{layer}.attn.wo_b.{tensor}".to_string(),
            tensors: vec![
                "mul1".to_string(),
                "suh".to_string(),
                "svh".to_string(),
                "trellis".to_string(),
            ],
            layer_min: 10,
            layer_max: 35,
        }
    }

    #[test]
    fn expand_tensor_names_matches_dsv41_ablit_layout() {
        let names = expand_tensor_names(&sample_spec()).unwrap();
        assert_eq!(names.len(), 26 * 4);
        assert_eq!(names[0], "layers.10.attn.wo_b.mul1");
        assert_eq!(names[1], "layers.10.attn.wo_b.suh");
        assert_eq!(names[2], "layers.10.attn.wo_b.svh");
        assert_eq!(names[3], "layers.10.attn.wo_b.trellis");
        assert_eq!(names[103], "layers.35.attn.wo_b.trellis");
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), 104);
    }

    #[test]
    fn expand_tensor_names_rejects_bad_specs() {
        let mut s = sample_spec();
        s.tensors.clear();
        assert!(expand_tensor_names(&s).is_err());

        let mut s = sample_spec();
        s.layer_min = 36;
        s.layer_max = 35;
        assert!(expand_tensor_names(&s).is_err());

        let mut s = sample_spec();
        s.tensor_template = "layers.{layer}.attn.wo_b".to_string();
        assert!(expand_tensor_names(&s).is_err());

        let mut s = sample_spec();
        s.tensors.push("mul1".to_string());
        assert!(expand_tensor_names(&s).is_err());

        let mut s = sample_spec();
        s.base_model = "../evil".to_string();
        assert!(expand_tensor_names(&s).is_err());

        let mut s = sample_spec();
        s.repo = "not-a-repo".to_string();
        assert!(expand_tensor_names(&s).is_err());
    }

    #[test]
    fn parse_header_and_plan_patch_offsets() {
        // {"x": {"dtype":"I32","shape":[],"data_offsets":[2,6]}}
        let header = r#"{"x":{"dtype":"I32","shape":[],"data_offsets":[2,6]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0, 0, 1, 2, 3, 4]);
        let info = parse_safetensors_header(&bytes).unwrap();
        assert_eq!(info.data_start, 8 + header.len() as u64);
        assert_eq!(info.max_end, 6);
        let x = info.tensors.get("x").unwrap();
        assert_eq!(x.begin, 2);
        assert_eq!(x.end, 6);
        assert_eq!(x.dtype, "I32");
        assert_eq!(x.shape, Vec::<u64>::new());
        assert_eq!(info.data_start + x.begin, 8 + header.len() as u64 + 2);

        let base = TensorMeta {
            begin: 10,
            end: 20,
            dtype: "F16".to_string(),
            shape: vec![5],
        };
        let src = TensorMeta {
            begin: 100,
            end: 110,
            dtype: "F16".to_string(),
            shape: vec![5],
        };
        let p = plan_patch("t", &base, &src, 1000, 5000).unwrap();
        assert_eq!(p.dest_offset, 1010);
        assert_eq!(p.src_offset, 5100);
        assert_eq!(p.len, 10);

        let bad_dtype = TensorMeta {
            dtype: "F32".to_string(),
            ..src.clone()
        };
        assert!(plan_patch("t", &base, &bad_dtype, 1000, 5000).is_err());
        let bad_shape = TensorMeta {
            shape: vec![4],
            ..src.clone()
        };
        assert!(plan_patch("t", &base, &bad_shape, 1000, 5000).is_err());
        let bad_len = TensorMeta {
            begin: 100,
            end: 111,
            ..src
        };
        assert!(plan_patch("t", &base, &bad_len, 1000, 5000).is_err());
    }

    #[test]
    fn parse_content_range_accepts_only_valid_values() {
        assert_eq!(
            parse_content_range("bytes 0-15/5223058140"),
            Some((0, 15, 5223058140))
        );
        assert_eq!(parse_content_range("bytes 5-9/10"), Some((5, 9, 10)));
        assert_eq!(parse_content_range("bytes 5-9/*"), None);
        assert_eq!(parse_content_range("bytes 5-9/9"), None);
        assert_eq!(parse_content_range("bytes 9-5/10"), None);
        assert_eq!(parse_content_range("nope"), None);
    }

    #[test]
    fn base_is_ready_requires_done_and_complete_weights() {
        let data = temp_dir("ready");
        let base = data.join("models").join("base");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(
            base.join("config.json"),
            r#"{"quantization_config":{"quant_method":"exl3","codebook":"mul1"}}"#,
        )
        .unwrap();
        std::fs::write(base.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(
            base.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(base.join("model-00001-of-00001.safetensors"), b"abc").unwrap();

        assert!(!base_is_ready(&data, "base"), "缺 .done 不应就绪");
        std::fs::write(base.join(".done"), "").unwrap();
        assert!(base_is_ready(&data, "base"));
        std::fs::remove_file(base.join("model-00001-of-00001.safetensors")).unwrap();
        assert!(!base_is_ready(&data, "base"), "缺分片不应就绪");
        assert!(!base_is_ready(&data, "../base"));
        assert!(!base_is_ready(&data, ""));
        let _ = std::fs::remove_dir_all(&data);
    }

    /// 构造一个 safetensors 文件：entries = [(name, dtype, shape, data)]，数据按给定顺序紧排。
    fn make_shard(entries: &[(&str, &str, Vec<u64>, &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, dtype, shape, bytes) in entries {
            let begin = data.len() as u64;
            data.extend_from_slice(bytes);
            header.insert(
                (*name).to_string(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len() as u64]}),
            );
        }
        let h = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        out
    }

    /// 最小 HTTP Range 测试服务器：只支持 GET + 单段 Range，返回 206。
    fn spawn_range_server(files: Arc<HashMap<String, Vec<u8>>>) -> (String, Arc<AtomicBool>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let files = files.clone();
                        std::thread::spawn(move || {
                            // 监听 socket 设了 nonblocking；Windows 上 accept 出来的 socket 可能继承该模式，
                            // 请求字节稍晚到达时 read 会立刻 WouldBlock 并返回，导致客户端连接被重置。
                            let _ = stream.set_nonblocking(false);
                            let mut buf = [0u8; 8192];
                            let mut req = Vec::new();
                            loop {
                                match stream.read(&mut buf) {
                                    Ok(0) => break,
                                    Ok(n) => {
                                        req.extend_from_slice(&buf[..n]);
                                        if req.windows(4).any(|w| w == b"\r\n\r\n") {
                                            break;
                                        }
                                    }
                                    Err(_) => return,
                                }
                            }
                            let text = String::from_utf8_lossy(&req);
                            let first = text.lines().next().unwrap_or("");
                            let path = first.split_whitespace().nth(1).unwrap_or("/");
                            let range = text
                                .lines()
                                .find_map(|l| l.strip_prefix("Range: bytes=").or_else(|| l.strip_prefix("range: bytes=")))
                                .and_then(|v| v.trim().split_once('-'))
                                .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
                            let Some(data) = files.get(path.trim_start_matches('/')) else {
                                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                                return;
                            };
                            let Some((start, end)) = range else {
                                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                                return;
                            };
                            let end = end.min(data.len() - 1);
                            let body = &data[start..=end];
                            let head = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                start, end, data.len(), body.len()
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(body);
                            let _ = stream.flush();
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://127.0.0.1:{}/", port), stop)
    }

    /// 端到端（本地 Range 服务器）：复用基座副本 → 替换张量写入正确 offset → 元数据/发布。
    #[tokio::test]
    async fn build_overlay_end_to_end_with_local_range_server() {
        let data = temp_dir("e2e");
        let base_dir = data.join("models").join("base");
        std::fs::create_dir_all(&base_dir).unwrap();
        let base_shard = "model-00011-of-00041.safetensors";
        let untouched_shard = "model-00001-of-00041.safetensors";
        let base_bytes = make_shard(&[
            ("filler", "U8", vec![8], b"BASE0000"),
            ("layers.10.attn.wo_b.mul1", "I32", vec![], &[1, 0, 0, 0]),
            ("layers.10.attn.wo_b.suh", "F16", vec![2], &[2, 0, 0, 0]),
        ]);
        std::fs::write(base_dir.join(base_shard), &base_bytes).unwrap();
        std::fs::write(base_dir.join(untouched_shard), b"UNTOUCHED").unwrap();
        std::fs::write(
            base_dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"exl3","codebook":"mul1"}}"#,
        )
        .unwrap();
        std::fs::write(base_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(
            base_dir.join("model.safetensors.index.json"),
            json!({"weight_map": {
                "filler": base_shard,
                "layers.10.attn.wo_b.mul1": base_shard,
                "layers.10.attn.wo_b.suh": base_shard,
                "other": untouched_shard,
            }})
            .to_string(),
        )
        .unwrap();
        std::fs::write(base_dir.join(".done"), "").unwrap();
        std::fs::create_dir_all(base_dir.join(".hfd")).unwrap();
        std::fs::write(base_dir.join(".hfd").join("repo_metadata.json"), "{}").unwrap();
        std::fs::write(base_dir.join("notes.txt"), "keep me").unwrap();

        // 来源分片：布局与基座不同（suh 在前，mul1 在后），验证按名字/来源 offset 取数。
        let src_shard = make_shard(&[
            ("layers.10.attn.wo_b.suh", "F16", vec![2], &[9, 9, 9, 9]),
            ("layers.10.attn.wo_b.mul1", "I32", vec![], &[7, 0, 0, 0]),
        ]);
        let mut files = HashMap::new();
        files.insert(base_shard.to_string(), src_shard);
        let (prefix, stop) = spawn_range_server(Arc::new(files));

        let paths = crate::Paths {
            data: data.clone(),
            models: data.join("models"),
            logs: data.join("logs"),
            config: data.join("config.json"),
        };
        let ctx = Ctx::new(paths);
        let spec = ModelOverlaySpec {
            base_model: "base".to_string(),
            repo: "org/repo".to_string(),
            revision: "rev".to_string(),
            tensor_template: "layers.{layer}.attn.wo_b.{tensor}".to_string(),
            tensors: vec!["mul1".to_string(), "suh".to_string()],
            layer_min: 10,
            layer_max: 10,
        };
        let names = expand_tensor_names(&spec).unwrap();
        let http = DownloadHttp {
            client: reqwest::Client::builder().build().unwrap(),
            mirror_policy: MirrorPolicy::Direct,
        };
        let model_id = "ablit";
        let model_dir = data.join("models").join(model_id);
        std::fs::create_dir_all(&model_dir).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));

        let total = build_overlay_file(
            &ctx,
            model_id,
            &data,
            &model_dir,
            &spec,
            &names,
            &http,
            &[prefix],
            &cancel,
        )
        .await
        .expect("叠加应成功");

        // 输出文件仍是合法 safetensors，大小与基座分片一致，替换张量按基座 offset 写入。
        let out = std::fs::read(model_dir.join(base_shard)).unwrap();
        assert_eq!(out.len(), base_bytes.len());
        let hdr = read_local_header(&model_dir.join(base_shard)).unwrap().0;
        let read_tensor = |name: &str| -> Vec<u8> {
            let t = hdr.tensors.get(name).unwrap();
            let s = hdr.data_start + t.begin;
            let e = hdr.data_start + t.end;
            out[s as usize..e as usize].to_vec()
        };
        assert_eq!(read_tensor("layers.10.attn.wo_b.mul1"), vec![7, 0, 0, 0]);
        assert_eq!(read_tensor("layers.10.attn.wo_b.suh"), vec![9, 9, 9, 9]);
        assert_eq!(read_tensor("filler"), b"BASE0000".to_vec());
        assert_eq!(
            std::fs::read(model_dir.join(untouched_shard)).unwrap(),
            b"UNTOUCHED"
        );
        assert_eq!(
            std::fs::read(model_dir.join("notes.txt")).unwrap(),
            b"keep me"
        );
        assert!(!model_dir.join(".hfd").exists(), ".hfd 不应复制");
        assert!(!model_dir.join(".done").exists(), "build 阶段不写 .done");
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("model_overlay.json")).unwrap())
                .unwrap();
        assert_eq!(meta["base_model"], "base");
        assert_eq!(meta["tensor_count"], 2);
        assert_eq!(meta["rewritten_shards"][0], base_shard);
        assert_eq!(meta["layer_min"], 10);
        assert!(!data.join(".overlay-tmp").join(model_id).exists());
        assert_eq!(
            ctx.st().downloading_progress.lock().unwrap().get(model_id).copied(),
            Some(100)
        );
        assert_eq!(
            total,
            (base_bytes.len() as u64) + 4 + 4,
            "总进度 = 复制分片 + 两个替换张量"
        );
        stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[tokio::test]
    async fn build_overlay_rejects_mismatched_source_tensor() {
        let data = temp_dir("mismatch");
        let base_dir = data.join("models").join("base");
        std::fs::create_dir_all(&base_dir).unwrap();
        let base_shard = "model-00011-of-00041.safetensors";
        std::fs::write(
            base_dir.join(base_shard),
            make_shard(&[("layers.10.attn.wo_b.mul1", "I32", vec![], &[1, 0, 0, 0])]),
        )
        .unwrap();
        std::fs::write(
            base_dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"exl3","codebook":"mul1"}}"#,
        )
        .unwrap();
        std::fs::write(base_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(
            base_dir.join("model.safetensors.index.json"),
            json!({"weight_map": {"layers.10.attn.wo_b.mul1": base_shard}}).to_string(),
        )
        .unwrap();
        std::fs::write(base_dir.join(".done"), "").unwrap();

        // 来源的同名张量 dtype 不同 → 必须在写入前失败，且不留下最终目录/暂存目录。
        let mut files = HashMap::new();
        files.insert(
            base_shard.to_string(),
            make_shard(&[("layers.10.attn.wo_b.mul1", "F32", vec![1], &[0u8; 4])]),
        );
        let (prefix, stop) = spawn_range_server(Arc::new(files));
        let ctx = Ctx::new(crate::Paths {
            data: data.clone(),
            models: data.join("models"),
            logs: data.join("logs"),
            config: data.join("config.json"),
        });
        let spec = ModelOverlaySpec {
            base_model: "base".to_string(),
            repo: "org/repo".to_string(),
            revision: "rev".to_string(),
            tensor_template: "layers.{layer}.attn.wo_b.{tensor}".to_string(),
            tensors: vec!["mul1".to_string()],
            layer_min: 10,
            layer_max: 10,
        };
        let names = expand_tensor_names(&spec).unwrap();
        let http = DownloadHttp {
            client: reqwest::Client::builder().build().unwrap(),
            mirror_policy: MirrorPolicy::Direct,
        };
        let model_dir = data.join("models").join("ablit");
        std::fs::create_dir_all(&model_dir).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let err = build_overlay_file(
            &ctx,
            "ablit",
            &data,
            &model_dir,
            &spec,
            &names,
            &http,
            &[prefix],
            &cancel,
        )
        .await
        .expect_err("dtype 不一致应失败");
        assert!(err.to_string().contains("dtype"), "错误信息应指出 dtype: {}", err);
        assert!(!model_dir.join("model_overlay.json").exists());
        assert!(!data.join(".overlay-tmp").join("ablit").exists());
        stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&data);
    }

    /// 真机数据校验（手动运行，不参与 CI）：
    /// `ADM_OVERLAY_STOCK_HEADERS=<stock headers dir> ADM_OVERLAY_STOCK_INDEX=<base index.json>
    ///  cargo test -p adm-core plan_against_real_stock_and_source_headers -- --ignored --nocapture`
    ///
    /// 基座头来自 gx10 上 `backup-stock-20261223/model/DeepSeek-V4.1-Flash-1214` 的
    /// 26 个分片（只拷 8+header_len 字节）；来源头经 hf-mirror 实时 Range 读取。验证 104 个
    /// 替换张量在真实分片上全部 dtype/shape/长度一致，并打印目标 offset 摘要。
    #[tokio::test]
    #[ignore = "manual real-data validation; needs stock headers dir + network"]
    async fn plan_against_real_stock_and_source_headers() {
        let dir = PathBuf::from(
            std::env::var("ADM_OVERLAY_STOCK_HEADERS").expect("ADM_OVERLAY_STOCK_HEADERS"),
        );
        let idx_path =
            PathBuf::from(std::env::var("ADM_OVERLAY_STOCK_INDEX").expect("ADM_OVERLAY_STOCK_INDEX"));
        let idx: Value =
            serde_json::from_str(&std::fs::read_to_string(&idx_path).unwrap()).unwrap();
        let wm = idx["weight_map"].as_object().unwrap();
        let spec = sample_spec();
        let names = expand_tensor_names(&spec).unwrap();
        let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for n in &names {
            let shard = wm
                .get(n)
                .unwrap_or_else(|| panic!("stock index 缺少张量 {}", n))
                .as_str()
                .unwrap()
                .to_string();
            by_shard.entry(shard).or_default().push(n.clone());
        }
        assert_eq!(by_shard.len(), 26, "应覆盖 26 个分片");

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap();
        let prefixes = source_prefixes(
            MirrorPolicy::HfMirrorFirst,
            spec.repo.trim(),
            spec.revision.trim(),
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let mut total_bytes = 0u64;
        let mut seen = 0usize;
        for (shard, list) in &by_shard {
            let head_path = dir.join(
                shard
                    .strip_suffix(".safetensors")
                    .expect("shard 后缀")
                    .to_string()
                    + ".head",
            );
            let local = std::fs::read(&head_path)
                .unwrap_or_else(|e| panic!("读取 {} 失败: {}", head_path.display(), e));
            let base = parse_safetensors_header(&local).expect("解析基座头");
            let (src, src_total) = fetch_remote_header(&client, &prefixes, shard, &cancel)
                .await
                .unwrap_or_else(|e| panic!("读取来源头 {} 失败: {}", shard, e));
            for n in list {
                let b = base.tensors.get(n).expect("基座头缺张量");
                let s = src.tensors.get(n).expect("来源头缺张量");
                let p = plan_patch(n, b, s, base.data_start, src.data_start)
                    .unwrap_or_else(|e| panic!("{}: {}", n, e));
                assert_eq!(p.dest_offset, base.data_start + b.begin);
                assert_eq!(p.src_offset, src.data_start + s.begin);
                assert!(p.dest_offset + p.len <= base.data_start + base.max_end);
                assert!(p.src_offset + p.len <= src.data_start + src.max_end);
                total_bytes += p.len;
                seen += 1;
            }
            eprintln!(
                "{}: base_header={} src_header={} src_total={} tensors={}",
                shard,
                base.data_start,
                src.data_start,
                src_total,
                list.len()
            );
        }
        assert_eq!(seen, 104);
        assert_eq!(total_bytes, 682_266_728, "104 个张量字节数应等于公开整包差值");
        eprintln!("OK: {} tensors, {} bytes", seen, total_bytes);
    }
}
