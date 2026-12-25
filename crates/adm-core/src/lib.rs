pub mod app_state;
pub mod common;
pub mod ctx;
pub mod lifecycle;
pub mod pages;

/// 应用版本：以 workspace 版本为准（原 tauri.conf.json 的 version 字段）
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use common::error::{AppError, AppResult};
pub use ctx::{Ctx, Event, Paths};
