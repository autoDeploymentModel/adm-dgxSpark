//! 应用上下文：替代原 Tauri `AppHandle`。
//!
//! - `Ctx` 是命令函数的第一个参数（`Arc<Ctx>` / `&Ctx`）；
//! - `Deref<Target = AppState>` 让历史代码里的 `state.xxx` / `app.xxx` 字段访问原样可用；
//! - `emit` 替代 `AppHandle::emit`，由 `adm-server` 的 SSE hub 订阅转发。

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::broadcast;

#[derive(Debug, Clone)]
pub struct Paths {
    /// 应用数据目录（`ADM_DATA_DIR` 优先）
    pub data: PathBuf,
    /// `<data>/models`
    pub models: PathBuf,
    /// 运行日志目录（Windows 下仍是 `~/.adm-be/logs`）
    pub logs: PathBuf,
    /// `<data>/config.json`
    pub config: PathBuf,
}

impl Paths {
    pub fn resolve() -> Result<Self, crate::common::error::AppError> {
        let data = crate::common::config::data_dir()?;
        let logs = crate::common::utils::logger::get_log_dir()?;
        Ok(Self {
            models: data.join("models"),
            config: data.join("config.json"),
            data,
            logs,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Event {
    pub topic: String,
    pub payload: serde_json::Value,
}

pub struct Ctx {
    pub state: crate::app_state::AppState,
    pub paths: Paths,
    pub version: &'static str,
    tx: broadcast::Sender<Event>,
}

impl Ctx {
    pub fn new(paths: Paths) -> Arc<Self> {
        // 1024 帧缓冲：慢客户端由订阅端丢弃，生产者永不阻塞
        let (tx, _rx) = broadcast::channel(1024);
        Arc::new(Self {
            state: crate::app_state::AppState::new(),
            paths,
            version: crate::VERSION,
            tx,
        })
    }

    /// 发布事件（等价于原 `app.emit`）
    /// 发布事件（等价于原 `app.emit`）。无订阅者时返回 Err，调用方通常 `.ok()` 忽略。
    pub fn emit(
        &self,
        topic: &str,
        payload: serde_json::Value,
    ) -> Result<(), broadcast::error::SendError<Event>> {
        self.tx
            .send(Event {
                topic: topic.to_string(),
                payload,
            })
            .map(|_| ())
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.tx.subscribe()
    }

    /// 显式取 AppState（替代 `app.st()`）
    pub fn st(&self) -> &crate::app_state::AppState {
        &self.state
    }
}

impl Deref for Ctx {
    type Target = crate::app_state::AppState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}
