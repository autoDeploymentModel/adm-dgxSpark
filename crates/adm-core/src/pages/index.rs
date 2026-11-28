// index.html 对应逻辑（系统信息）

use std::sync::Arc;

use crate::common::error::AppError;
use crate::common::types::SystemInfo;
use crate::common::utils::platform;
use crate::ctx::Ctx;

pub async fn get_system_info(state: Arc<Ctx>) -> Result<SystemInfo, AppError> {
    let mut sys = state
        .sys
        .lock()
        .map_err(|e| format!("锁获取失败: {}", e))?;
    sys.refresh_all();

    let total_ram = sys.total_memory();
    let used_ram = sys.used_memory();
    let cpu_usage = sys.global_cpu_usage();
    let cpu_physical_cores = sys.physical_core_count().unwrap_or(0);
    let cpu_logical_cores = sys.cpus().len();

    let (total_vram, used_vram, has_gpu) = platform::get_gpu_info();

    Ok(SystemInfo {
        total_ram,
        used_ram,
        total_vram,
        used_vram,
        has_gpu,
        cpu_usage,
        cpu_physical_cores,
        cpu_logical_cores,
    })
}
