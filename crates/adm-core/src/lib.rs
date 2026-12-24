pub mod app_state;
pub mod common;
pub mod ctx;
pub mod lifecycle;
pub mod pages;

/// 应用版本：以 workspace 版本为准（原 tauri.conf.json 的 version 字段）
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// 命令行短名：与登录页提示、文档中的 `adm ...` 保持一致
pub const CLI_NAME: &str = "adm";

pub use common::error::{AppError, AppResult};
pub use ctx::{Ctx, Event, Paths};
