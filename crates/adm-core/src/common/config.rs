use std::path::PathBuf;
use crate::common::error::AppError;

pub fn get_exe_dir() -> Result<PathBuf, AppError> {
    std::env::current_exe()
        ?
        .parent()
        .ok_or(AppError::msg("无法获取可执行文件目录"))
        .map(|p| p.to_path_buf())
}

/// 应用数据目录。
///
/// - `ADM_DATA_DIR` 优先（与 `scripts/docker/` 的约定一致，也便于测试隔离）
/// - Linux: `~/.local/share/com.adm.be/`（用户目录，有写权限）
/// - Windows / 兜底：可执行文件同目录
pub fn data_dir() -> Result<PathBuf, AppError> {
    if let Ok(v) = std::env::var("ADM_DATA_DIR") {
        let v = v.trim().to_string();
        if !v.is_empty() {
            let dir = PathBuf::from(v);
            std::fs::create_dir_all(&dir)
                .map_err(|e| AppError::msg(format!("创建数据目录失败: {}", e)))?;
            return Ok(dir);
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Some(dir) = dirs::data_local_dir() {
            let data_dir = dir.join("com.adm.be");
            std::fs::create_dir_all(&data_dir)
                .map_err(|e| AppError::msg(format!("创建数据目录失败: {}", e)))?;
            return Ok(data_dir);
        }
    }

    get_exe_dir()
}
