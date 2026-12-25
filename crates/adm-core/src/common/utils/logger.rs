//! 统一运行日志：**按日一个 JSONL 文件**，web / cli / docker / core 全部写入同一处。
//!
//! - 路径：`<data>/logs/YYYY-MM-DD.jsonl`（旧版 `YYYY-MM-DD.log` 仍可读，不再写入）
//! - 每行一个 JSON 对象，字段见 `doc/logging.md`；`source` / `category` / `tag` 用于分类检索
//! - 保留 7 天；设置页「运行日志」读取时格式化为旧版文本样式展示，原始文件保持 JSONL
//! - 写入失败静默（日志绝不能影响主流程）；单行一次 `write_all`，多进程/多线程追加安全

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use chrono::{Local, SecondsFormat};
use serde::Serialize;
use serde_json::Value;

use crate::common::error::AppError;

const MAX_LOG_DAYS: i64 = 7;
const MAX_READ_LINES: usize = 5000;
/// 单次读取上限：运行日志页会高频刷新，只回读文件尾部，避免整文件读入内存
const MAX_READ_BYTES: u64 = 2 * 1024 * 1024;
const SCHEMA_VERSION: u32 = 1;

/// 日志来源（顶层分类）
pub mod source {
    pub const CORE: &str = "core";
    pub const WEB: &str = "web";
    pub const CLI: &str = "cli";
    pub const DOCKER: &str = "docker";
}

/// 日志业务分类（稳定字符串，供 AI / jq 过滤）
pub mod category {
    pub const SERVER: &str = "server";
    pub const AUTH: &str = "auth";
    pub const RPC: &str = "web.rpc";
    pub const WEB: &str = "web";
    pub const CLI: &str = "cli";
    pub const SETTINGS: &str = "settings";
    pub const MODEL: &str = "model";
    pub const MODEL_RUNTIME: &str = "model.runtime";
    pub const DOCKER: &str = "docker";
    pub const DOWNLOAD: &str = "download";
    pub const SYNC: &str = "sync";
    pub const DGX: &str = "dgx";
    pub const NETWORK: &str = "network";
    pub const PERMISSION: &str = "permission";
    pub const APP: &str = "app";
    pub const GENERAL: &str = "general";
}

/// 一条日志（`ts` / `pid` / `host` / `schema` 由写入器补齐）
#[derive(Debug, Default)]
pub struct LogEvent<'a> {
    pub level: &'a str,
    pub source: &'a str,
    pub category: &'a str,
    pub tag: &'a str,
    pub message: &'a str,
    pub model_id: Option<&'a str>,
    pub container: Option<&'a str>,
    /// docker 容器输出流：stdout / stderr
    pub stream: Option<&'a str>,
    /// 结构化上下文（检索/聚合用）
    pub extra: Option<Value>,
}

#[derive(Serialize)]
struct Record<'a> {
    ts: String,
    level: &'a str,
    source: &'a str,
    category: &'a str,
    tag: &'a str,
    message: &'a str,
    schema: u32,
    app: &'static str,
    pid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    host: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    container: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra: Option<&'a Value>,
}

pub fn get_log_dir() -> Result<PathBuf, AppError> {
    // ADM_DATA_DIR 优先（与数据目录保持一致，便于测试隔离）
    if let Ok(v) = std::env::var("ADM_DATA_DIR") {
        let v = v.trim().to_string();
        if !v.is_empty() {
            let log_dir = PathBuf::from(v).join("logs");
            std::fs::create_dir_all(&log_dir)
                .map_err(|e| AppError::msg(format!("创建日志目录失败: {}", e)))?;
            return Ok(log_dir);
        }
    }

    // Linux: ~/.local/share/com.adm.be/logs/（与多机 vLLM 流水日志同目录，统一管理）
    #[cfg(target_os = "linux")]
    {
        if let Some(dir) = dirs::data_local_dir() {
            let log_dir = dir.join("com.adm.be").join("logs");
            std::fs::create_dir_all(&log_dir)
                .map_err(|e| AppError::msg(format!("创建日志目录失败: {}", e)))?;
            return Ok(log_dir);
        }
    }

    // Windows / 兜底：保持原样 ~/.adm-be/logs/
    let home = dirs::home_dir()
        .ok_or(AppError::msg("无法获取用户目录"))?;
    let log_dir = home.join(".adm-be").join("logs");
    if !log_dir.exists() {
        fs::create_dir_all(&log_dir)
            .map_err(|e| AppError::msg(format!("创建日志目录失败: {}", e)))?;
    }
    Ok(log_dir)
}

/// 当前格式日志文件（`.jsonl`）
pub fn log_path(date: &str) -> Result<PathBuf, AppError> {
    validate_date(date)?;
    Ok(get_log_dir()?.join(format!("{}.jsonl", date)))
}

/// 旧版文本日志文件（`.log`，只读兼容）
pub fn legacy_log_path(date: &str) -> Result<PathBuf, AppError> {
    validate_date(date)?;
    Ok(get_log_dir()?.join(format!("{}.log", date)))
}

/// 优先返回已存在的当天日志文件（jsonl > 旧版 log），都不存在时返回 jsonl 路径
pub fn active_log_path(date: &str) -> Result<PathBuf, AppError> {
    let jsonl = log_path(date)?;
    if jsonl.exists() {
        return Ok(jsonl);
    }
    let legacy = legacy_log_path(date)?;
    if legacy.exists() {
        return Ok(legacy);
    }
    Ok(jsonl)
}

fn validate_date(date: &str) -> Result<(), AppError> {
    let b = date.as_bytes();
    let ok = b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 { *c == b'-' } else { c.is_ascii_digit() }
        });
    if ok {
        Ok(())
    } else {
        Err(AppError::msg("日志日期格式应为 YYYY-MM-DD"))
    }
}

pub fn today_str() -> String {
    Local::now().format("%Y-%m-%d").to_string()
}

/// 写一条日志（失败静默；每行一次 append，保证 JSONL 完整）
pub fn log_event(ev: LogEvent<'_>) {
    let now = Local::now();
    let Ok(dir) = get_log_dir() else { return };
    let path = dir.join(format!("{}.jsonl", now.format("%Y-%m-%d")));
    let host = host_name();
    let record = Record {
        ts: now.to_rfc3339_opts(SecondsFormat::Millis, false),
        level: norm_level(ev.level),
        source: ev.source,
        category: ev.category,
        tag: ev.tag,
        message: ev.message,
        schema: SCHEMA_VERSION,
        app: crate::VERSION,
        pid: std::process::id(),
        host: if host.is_empty() { None } else { Some(host) },
        model_id: ev.model_id,
        container: ev.container,
        stream: ev.stream,
        extra: ev.extra.as_ref(),
    };
    let Ok(mut line) = serde_json::to_string(&record) else { return };
    line.push('\n');
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// 兼容旧调用：按 tag 推断 source / category
pub fn write_log(level: &str, tag: &str, message: &str) {
    let (source, category) = classify_tag(tag);
    log_event(LogEvent {
        level,
        source,
        category,
        tag,
        message,
        ..Default::default()
    });
}

/// Web 前端 / 服务端（经 `write_app_log` 上报）日志
pub fn web_log(level: &str, tag: &str, message: &str) {
    let (_, category) = classify_tag(tag);
    log_event(LogEvent {
        level,
        source: source::WEB,
        category,
        tag,
        message,
        ..Default::default()
    });
}

/// 服务端显式事件（RPC / 登录 / 启停等）
pub fn web_event(level: &str, category: &str, tag: &str, message: &str, extra: Value) {
    log_event(LogEvent {
        level,
        source: source::WEB,
        category,
        tag,
        message,
        extra: Some(extra),
        ..Default::default()
    });
}

/// CLI 命令事件
pub fn cli_event(level: &str, message: &str, extra: Value) {
    log_event(LogEvent {
        level,
        source: source::CLI,
        category: category::CLI,
        tag: "CLI",
        message,
        extra: Some(extra),
        ..Default::default()
    });
}

/// 统一的「模型/容器日志」出口：先落盘（docker 源，带 model_id/stream），再发 `model-log` 事件。
pub fn model_log(
    ctx: &crate::ctx::Ctx,
    model_id: &str,
    level: &str,
    tag: &str,
    line: &str,
    source: &str,
) {
    log_event(LogEvent {
        level,
        source: source::DOCKER,
        category: classify_tag(tag).1,
        tag,
        message: line,
        model_id: Some(model_id),
        stream: Some(source),
        ..Default::default()
    });
    let _ = ctx.emit(
        "model-log",
        serde_json::json!({ "model_id": model_id, "line": line, "source": source }),
    );
}

pub fn classify_tag(tag: &str) -> (&'static str, &'static str) {
    match tag.trim().to_ascii_uppercase().as_str() {
        "VLLM" | "SGLANG" | "COMFYUI" | "TENSORFOLD" => (source::DOCKER, category::MODEL_RUNTIME),
        "DOCKER" => (source::DOCKER, category::DOCKER),
        "MODEL" => (source::CORE, category::MODEL),
        "DOWNLOAD" => (source::CORE, category::DOWNLOAD),
        "SYNC" => (source::CORE, category::SYNC),
        "DGX" => (source::CORE, category::DGX),
        "PROXY" => (source::CORE, category::NETWORK),
        "PERMISSION" => (source::CORE, category::PERMISSION),
        "SERVER" => (source::WEB, category::SERVER),
        "RPC" => (source::WEB, category::RPC),
        "AUTH" => (source::WEB, category::AUTH),
        "WEB" => (source::WEB, category::WEB),
        "CLI" => (source::CLI, category::CLI),
        "APP" => (source::CORE, category::APP),
        _ => (source::CORE, category::GENERAL),
    }
}

fn norm_level(level: &str) -> &'static str {
    match level.trim().to_ascii_uppercase().as_str() {
        "TRACE" | "DEBUG" => "DEBUG",
        "WARN" | "WARNING" => "WARN",
        "ERROR" | "ERR" | "FATAL" => "ERROR",
        _ => "INFO",
    }
}

fn host_name() -> &'static str {
    static HOST: OnceLock<String> = OnceLock::new();
    HOST.get_or_init(|| {
        std::env::var("HOSTNAME")
            .or_else(|_| std::env::var("COMPUTERNAME"))
            .unwrap_or_default()
    })
}

fn read_tail_file(path: &Path) -> Result<String, AppError> {
    let mut file = fs::File::open(path)
        .map_err(|e| AppError::msg(format!("读取日志失败: {}", e)))?;
    let len = file.metadata()
        .map_err(|e| AppError::msg(format!("读取日志失败: {}", e)))?
        .len();
    let skip = len.saturating_sub(MAX_READ_BYTES);
    if skip > 0 {
        file.seek(SeekFrom::Start(skip))
            .map_err(|e| AppError::msg(format!("读取日志失败: {}", e)))?;
    }
    let mut bytes = Vec::with_capacity((len - skip) as usize);
    (&mut file)
        .take(MAX_READ_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| AppError::msg(format!("读取日志失败: {}", e)))?;
    // 从文件中段开始读时丢弃被截断的首行
    if skip > 0 {
        match bytes.iter().position(|b| *b == b'\n') {
            Some(pos) => { bytes.drain(..=pos); }
            None => bytes.clear(),
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// 读取日志并格式化为旧版 `[时间] [级别] [标签] 内容` 文本（设置页展示 / `adm-dgxSpark logs`）
pub fn read_log(date: &str) -> Result<String, AppError> {
    let jsonl = log_path(date)?;
    if jsonl.exists() {
        let text = read_tail_file(&jsonl)?;
        return Ok(format_text(&text, true));
    }
    let legacy = legacy_log_path(date)?;
    if legacy.exists() {
        let text = read_tail_file(&legacy)?;
        return Ok(format_text(&text, false));
    }
    Ok(String::new())
}

/// 旧版文本行 → 最小 JSON 记录：保持 `read_log_raw` 的输出始终是合法 JSONL
fn legacy_line_to_value(date: &str, line: &str, offset: &str) -> Value {
    // 旧格式：[HH:MM:SS.mmm] [LEVEL] [TAG] message
    let parsed = line.strip_prefix('[').and_then(|rest| {
        let (time, rest) = rest.split_once("] [")?;
        let (level, rest) = rest.split_once("] [")?;
        let (tag, message) = rest.split_once("] ")?;
        Some((time, level, tag, message))
    });
    match parsed {
        Some((time, level, tag, message)) => serde_json::json!({
            "ts": format!("{}T{}{}", date, time, offset),
            "level": norm_level(level),
            "source": "legacy",
            "category": "legacy",
            "tag": tag,
            "message": message,
            "schema": SCHEMA_VERSION,
            "app": crate::VERSION,
            "pid": std::process::id(),
            "legacy": true,
        }),
        None => serde_json::json!({
            "ts": format!("{}T00:00:00{}", date, offset),
            "level": "INFO",
            "source": "legacy",
            "category": "legacy",
            "tag": "",
            "message": line,
            "schema": SCHEMA_VERSION,
            "app": crate::VERSION,
            "pid": std::process::id(),
            "legacy": true,
        }),
    }
}

fn legacy_text_to_jsonl(date: &str, text: &str) -> String {
    let offset = Local::now().format("%:z").to_string();
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(MAX_READ_LINES);
    let mut out = String::new();
    for line in &lines[start..] {
        if line.trim().is_empty() {
            continue;
        }
        let value = legacy_line_to_value(date, line, &offset);
        if let Ok(s) = serde_json::to_string(&value) {
            out.push_str(&s);
            out.push('\n');
        }
    }
    out
}

/// 读取原始日志（JSONL 文件保持逐行 JSON；用于导出 / `adm-dgxSpark logs --json` / AI 分析）
pub fn read_log_raw(date: &str) -> Result<String, AppError> {
    let jsonl = log_path(date)?;
    if jsonl.exists() {
        let text = read_tail_file(&jsonl)?;
        let lines: Vec<&str> = text.lines().collect();
        let start = lines.len().saturating_sub(MAX_READ_LINES);
        let mut out = String::new();
        for line in &lines[start..] {
            // 过滤并发写入产生的半行，保证输出可被逐行 JSON 解析
            if serde_json::from_str::<Value>(line).is_ok() {
                out.push_str(line);
                out.push('\n');
            }
        }
        return Ok(out);
    }
    let legacy = legacy_log_path(date)?;
    if legacy.exists() {
        let text = read_tail_file(&legacy)?;
        return Ok(legacy_text_to_jsonl(date, &text));
    }
    Ok(String::new())
}

fn format_text(text: &str, jsonl: bool) -> String {
    let total = text.lines().count();
    let start = total.saturating_sub(MAX_READ_LINES);
    let mut out = String::new();
    if total > MAX_READ_LINES {
        out.push_str(&format!("... (仅显示最后 {} 行)\n", MAX_READ_LINES));
    }
    for (i, line) in text.lines().enumerate() {
        if i < start { continue; }
        if jsonl {
            out.push_str(&format_jsonl_line(line));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// 单条 JSONL → 旧版可读文本；非 JSON 行原样返回
pub fn format_jsonl_line(line: &str) -> String {
    let Ok(v) = serde_json::from_str::<Value>(line) else {
        return line.to_string();
    };
    let ts = v.get("ts").and_then(Value::as_str).unwrap_or("");
    let time = chrono::DateTime::parse_from_rfc3339(ts)
        .map(|d| d.format("%H:%M:%S%.3f").to_string())
        .unwrap_or_else(|_| ts.to_string());
    let level = v.get("level").and_then(Value::as_str).unwrap_or("INFO");
    let tag = v.get("tag").and_then(Value::as_str).unwrap_or("");
    let message = v.get("message").and_then(Value::as_str).unwrap_or("");
    if tag.is_empty() {
        format!("[{}] [{}] {}", time, level, message)
    } else {
        format!("[{}] [{}] [{}] {}", time, level, tag, message)
    }
}

pub fn list_log_dates() -> Result<Vec<String>, AppError> {
    let dir = get_log_dir()?;
    let mut dates = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                let stem = name
                    .strip_suffix(".jsonl")
                    .or_else(|| name.strip_suffix(".log"));
                if let Some(stem) = stem {
                    if validate_date(stem).is_ok() {
                        dates.insert(stem.to_string());
                    }
                }
            }
        }
    }
    let mut out: Vec<String> = dates.into_iter().collect();
    out.reverse();
    Ok(out)
}

pub fn cleanup_old_logs() {
    let dir = match get_log_dir() { Ok(d) => d, Err(_) => return };
    let cutoff = Local::now().date_naive() - chrono::Duration::days(MAX_LOG_DAYS);
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                let stem = name
                    .strip_suffix(".jsonl")
                    .or_else(|| name.strip_suffix(".log"));
                if let Some(stem) = stem {
                    if let Ok(date) = chrono::NaiveDate::parse_from_str(stem, "%Y-%m-%d") {
                        if date < cutoff {
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    }
}

pub fn init() {
    cleanup_old_logs();
}

pub fn clear_all_logs() -> Result<(), AppError> {
    let dir = get_log_dir()?;
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.ends_with(".log") || name.ends_with(".jsonl") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_temp_dir<T>(f: impl FnOnce() -> T) -> T {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("adm-logger-test-{}-{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        let old = std::env::var("ADM_DATA_DIR").ok();
        std::env::set_var("ADM_DATA_DIR", &dir);
        let out = f();
        match old {
            Some(v) => std::env::set_var("ADM_DATA_DIR", v),
            None => std::env::remove_var("ADM_DATA_DIR"),
        }
        let _ = fs::remove_dir_all(&dir);
        out
    }

    #[test]
    fn tag_classification_is_stable() {
        assert_eq!(classify_tag("vLLM"), (source::DOCKER, category::MODEL_RUNTIME));
        assert_eq!(classify_tag("SGLang"), (source::DOCKER, category::MODEL_RUNTIME));
        assert_eq!(classify_tag("TensorFold"), (source::DOCKER, category::MODEL_RUNTIME));
        assert_eq!(classify_tag("DOCKER"), (source::DOCKER, category::DOCKER));
        assert_eq!(classify_tag("MODEL"), (source::CORE, category::MODEL));
        assert_eq!(classify_tag("RPC"), (source::WEB, category::RPC));
        assert_eq!(classify_tag("CLI"), (source::CLI, category::CLI));
        assert_eq!(classify_tag("unknown"), (source::CORE, category::GENERAL));
    }

    #[test]
    fn writes_jsonl_and_formats_for_ui() {
        with_temp_dir(|| {
            let date = today_str();
            web_event(
                "INFO",
                category::RPC,
                "RPC",
                "web rpc start_model -> HTTP 200",
                serde_json::json!({"cmd": "start_model", "status": 200}),
            );
            write_log("WARN", "vLLM", "server is loading weights");

            let raw = read_log_raw(&date).unwrap();
            let lines: Vec<Value> = raw.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            // 并行测试可能同时向同一 ADM_DATA_DIR 写日志：按消息定位本测试的两条记录
            let mine: Vec<&Value> = lines
                .iter()
                .filter(|l| {
                    l["tag"] == "RPC" || l["message"] == "server is loading weights"
                })
                .collect();
            assert_eq!(mine.len(), 2);
            assert_eq!(mine[0]["source"], "web");
            assert_eq!(mine[0]["category"], "web.rpc");
            assert_eq!(mine[0]["extra"]["cmd"], "start_model");
            assert_eq!(mine[1]["source"], "docker");
            assert_eq!(mine[1]["category"], "model.runtime");
            assert_eq!(mine[1]["message"], "server is loading weights");

            let text = read_log(&date).unwrap();
            assert!(text.contains("[INFO] [RPC] web rpc start_model -> HTTP 200"));
            assert!(text.contains("[WARN] [vLLM] server is loading weights"));
        });
    }

    #[test]
    fn read_log_falls_back_to_legacy_text_file() {
        with_temp_dir(|| {
            let date = "2026-01-02";
            let legacy = legacy_log_path(date).unwrap();
            fs::write(&legacy, "[00:00:00.000] [INFO] [APP] legacy line\n").unwrap();
            assert_eq!(
                read_log(date).unwrap(),
                "[00:00:00.000] [INFO] [APP] legacy line\n"
            );
            assert_eq!(list_log_dates().unwrap(), vec![date.to_string()]);
        });
    }

    #[test]
    fn read_log_raw_converts_legacy_text_to_jsonl() {
        with_temp_dir(|| {
            let date = "2026-01-04";
            fs::write(
                legacy_log_path(date).unwrap(),
                "[12:34:56.789] [WARN] [APP] legacy line\n",
            )
            .unwrap();
            let raw = read_log_raw(date).unwrap();
            let v: Value = serde_json::from_str(raw.trim()).expect("legacy raw 必须是合法 JSON");
            assert_eq!(v["source"], "legacy");
            assert_eq!(v["category"], "legacy");
            assert_eq!(v["level"], "WARN");
            assert_eq!(v["tag"], "APP");
            assert_eq!(v["message"], "legacy line");
            assert!(v["ts"].as_str().unwrap().contains("2026-01-04T12:34:56.789"));
        });
    }

    #[test]
    fn model_log_records_docker_metadata() {
        with_temp_dir(|| {
            let date = today_str();
            let ctx = crate::ctx::Ctx::new(crate::ctx::Paths::resolve().unwrap());
            model_log(&ctx, "minimax-h3", "INFO", "vLLM", "Uvicorn running", "stdout");

            let raw = read_log_raw(&date).unwrap();
            let lines: Vec<Value> = raw.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            let rec = lines
                .iter()
                .find(|l| l["message"] == "Uvicorn running")
                .expect("未找到 model_log 记录");
            assert_eq!(rec["source"], "docker");
            assert_eq!(rec["category"], "model.runtime");
            assert_eq!(rec["model_id"], "minimax-h3");
            assert_eq!(rec["stream"], "stdout");
        });
    }

    #[test]
    fn read_log_returns_tail_without_partial_first_line() {
        with_temp_dir(|| {
            let date = "2026-01-03";
            let mut body = String::new();
            for i in 0..40000 {
                body.push_str(&format!(
                    "{{\"ts\":\"2026-01-03T00:00:00.000+08:00\",\"level\":\"INFO\",\"source\":\"core\",\"category\":\"general\",\"tag\":\"T\",\"message\":\"line-{:06} padding-padding-padding-padding-padding\"}}\n",
                    i
                ));
            }
            fs::write(log_path(date).unwrap(), &body).unwrap();

            let out = read_log(date).unwrap();
            assert!(out.contains("line-039999"));
            assert!(!out.contains("line-000000"));
            let first = out.lines().next().unwrap_or("");
            assert!(first.starts_with("...") || first.starts_with("[00:00:00.000]"));
            assert!(out.lines().count() <= MAX_READ_LINES + 1);
        });
    }
}
