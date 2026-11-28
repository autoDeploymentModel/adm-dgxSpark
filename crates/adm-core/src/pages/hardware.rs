//! 硬件信息（替代原 Tauri `hwinfo` 插件的 4 个命令）。
//!
//! 前端只读取 `cpu.model` / `cpu.threads` / `ram.sizeMb` / `gpu.model` / `gpu.vramMb`，
//! 字段名与原插件保持一致，避免改渲染逻辑。

use crate::common::error::AppError;
use crate::common::utils::platform;
use crate::ctx::Ctx;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HwCpu {
    pub model: String,
    pub threads: usize,
    pub cores: usize,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HwRam {
    pub size_mb: u64,
    pub used_mb: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HwGpu {
    pub model: String,
    pub vram_mb: u64,
    pub vram_used_mb: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HwOs {
    pub name: String,
    pub version: String,
    pub arch: String,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub cpu: HwCpu,
    pub ram: HwRam,
    pub gpu: HwGpu,
    pub os: HwOs,
}

/// 读取 GPU 型号（nvidia-smi 优先，失败时退回 "GPU"/"无 GPU"）
fn gpu_model_name(has_gpu: bool) -> String {
    if let Ok(out) = platform::create_hidden_command("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = text.lines().map(|l| l.trim()).find(|l| !l.is_empty()) {
                return first.to_string();
            }
        }
    }
    if has_gpu {
        "GPU".to_string()
    } else {
        "无 GPU".to_string()
    }
}

pub fn get_hardware_info(ctx: &Ctx) -> Result<HardwareInfo, AppError> {
    let mut sys = ctx
        .sys
        .lock()
        .map_err(|e| AppError::msg(format!("锁获取失败: {}", e)))?;
    sys.refresh_all();

    let cpu_model = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_default();
    let threads = sys.cpus().len();
    let cores = sys.physical_core_count().unwrap_or(threads);

    let (total_vram, used_vram, has_gpu) = platform::get_gpu_info();

    let os_name = match std::env::consts::OS {
        "linux" => "Linux",
        "windows" => "Windows",
        "macos" => "macOS",
        other => other,
    };

    Ok(HardwareInfo {
        cpu: HwCpu {
            model: if cpu_model.is_empty() {
                "CPU".to_string()
            } else {
                cpu_model
            },
            threads,
            cores,
        },
        ram: HwRam {
            size_mb: sys.total_memory() / 1024 / 1024,
            used_mb: sys.used_memory() / 1024 / 1024,
        },
        gpu: HwGpu {
            model: gpu_model_name(has_gpu),
            vram_mb: total_vram / 1024 / 1024,
            vram_used_mb: used_vram / 1024 / 1024,
        },
        os: HwOs {
            name: os_name.to_string(),
            version: sysinfo::System::os_version().unwrap_or_default(),
            arch: std::env::consts::ARCH.to_string(),
        },
    })
}
