//! 引擎容器退出诊断：在 `docker rm -f` 之前抓取退出原因并落盘。
//!
//! 背景：模型「日志显示启动成功、随后测试页/首页都显示未启动、docker 里也没有容器」——
//! 旧实现退出处理直接 `docker rm -f`，退出码 / OOMKilled / 容器日志尾部全部丢失，
//! 用户与开发都无从判断是 OOM、段错误还是被外部停止。
//!
//! 本模块把结论写进统一的按日 JSONL 运行日志（`<data>/logs/YYYY-MM-DD.jsonl`，
//! source=docker / category=model.runtime），并通过 [`ContainerExit`]
//! 把可读结论带进 `model-log` / `model-stopped` 事件（前端可提示）。

use std::fmt::Write as _;

use serde::Serialize;

use crate::common::utils::platform::docker_cmd;
use crate::ctx::Ctx;

/// 容器退出快照（序列化后作为 `model-stopped.reason` 的附加字段）
#[derive(Debug, Clone, Default, Serialize)]
pub struct ContainerExit {
    pub container: String,
    /// docker inspect `.State.Status`（running / exited / dead / 空 = 容器已不存在）
    pub status: String,
    pub exit_code: Option<i64>,
    pub oom_killed: Option<bool>,
    pub finished_at: String,
    /// 中文结论 + 处理建议（可直接展示）
    pub summary: String,
    /// 诊断报告所在的统一运行日志路径（按日 JSONL）
    pub report_path: Option<String>,
    /// 容器日志尾部（只用于日志展示，不进事件 payload）
    #[serde(skip)]
    pub logs_tail: String,
}

fn run_docker(args: &[&str]) -> (bool, String) {
    match docker_cmd().args(args).output() {
        Ok(o) => {
            let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
            if text.trim().is_empty() {
                text = String::from_utf8_lossy(&o.stderr).into_owned();
            }
            (o.status.success(), text.trim().to_string())
        }
        Err(e) => (false, format!("执行 docker 失败: {}", e)),
    }
}

/// 由 inspect 结果给出中文结论。`inspect_ok=false` 表示容器已不存在。
fn classify(inspect_ok: bool, status: &str, exit_code: Option<i64>, oom_killed: Option<bool>) -> String {
    if !inspect_ok {
        return "容器已不存在（可能已被外部 docker rm、镜像加速器清理或 docker daemon 重启），无法取得退出码".to_string();
    }
    // 运行中（或重启中）的容器 ExitCode 字段恒为 0、FinishedAt 为空，不能据此判断引擎正常退出
    if status == "running" || status == "restarting" || status == "paused" {
        return format!(
            "引擎前台进程已退出，但容器仍在运行（状态 {}）：退出码对运行中容器无意义。\
             若引擎已转后台运行可继续使用；否则请查看容器日志尾部确认",
            status
        );
    }
    let exit_code = exit_code.unwrap_or(-1);
    if oom_killed == Some(true) {
        return format!(
            "容器被 OOM Killer 杀掉（exit={}，OOMKilled=true）：启动后就绪即耗尽内存。DGX Spark 为 CPU/GPU 统一内存，\
             请调低设置页「GPU 显存利用率」（如 0.86 → 0.80）、上下文长度（ctx_size）或 max-num-seqs 后重试；\
             可用 `dmesg -T | grep -i oom` 确认内核 OOM 记录",
            exit_code
        );
    }
    if exit_code == 0 {
        return "引擎进程正常退出（exit=0）".to_string();
    }
    if exit_code == 143 {
        return "引擎收到 SIGTERM 退出（exit=143）：通常是手动停止 / 容器被 docker stop（非崩溃）".to_string();
    }
    if exit_code == 137 {
        return "引擎被强制杀死（exit=137，OOMKilled=false）：多为 docker stop 超时后的 SIGKILL 或外部 kill -9，请结合落盘报告里的日志尾部判断".to_string();
    }
    format!(
        "引擎进程异常退出（exit={}）：多为 CUDA/驱动/权重或自定义 kernel 崩溃，详见落盘报告的日志尾部",
        exit_code
    )
}

/// 抓取容器退出原因并把「结论 + docker logs 尾部」写入统一运行日志（JSONL）。
pub fn diagnose(_app: &Ctx, model_id: &str, engine: &str, container: &str) -> ContainerExit {
    let mut out = ContainerExit {
        container: container.to_string(),
        ..Default::default()
    };
    let fmt = "{{.State.Status}}|{{.State.ExitCode}}|{{.State.OOMKilled}}|{{.State.Error}}|{{.State.FinishedAt}}";
    let (inspect_ok, inspect) = run_docker(&["inspect", "--format", fmt, container]);
    let mut state_error = String::new();
    if inspect_ok {
        let mut parts = inspect.split('|');
        out.status = parts.next().unwrap_or("").trim().to_string();
        out.exit_code = parts.next().and_then(|v| v.trim().parse::<i64>().ok());
        out.oom_killed = parts.next().map(|v| v.trim().eq_ignore_ascii_case("true"));
        state_error = parts.next().unwrap_or("").trim().to_string();
        out.finished_at = parts.next().unwrap_or("").trim().to_string();
    }
    out.summary = classify(inspect_ok, &out.status, out.exit_code, out.oom_killed);

    let (logs_ok, logs) = run_docker(&["logs", "--tail", "80", container]);
    out.logs_tail = logs.clone();
    let mut report = String::new();
    let _ = writeln!(
        report,
        "[{}] 引擎容器退出诊断（model={} engine={}）",
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
        model_id,
        engine
    );
    let _ = writeln!(report, "容器: {}", container);
    let _ = writeln!(
        report,
        "状态: {}（exit_code={:?} oom_killed={:?} finished_at={} error={}）",
        if out.status.is_empty() { "<不存在>" } else { out.status.as_str() },
        out.exit_code,
        out.oom_killed,
        if out.finished_at.is_empty() { "-" } else { out.finished_at.as_str() },
        if state_error.is_empty() { "-" } else { state_error.as_str() }
    );
    let _ = writeln!(report, "结论: {}", out.summary);
    let _ = writeln!(
        report,
        "--- docker logs --tail 80（抓取{}）---",
        if logs_ok { "成功" } else { "失败/为空" }
    );
    let _ = writeln!(report, "{}", if logs.is_empty() { "<empty>" } else { logs.as_str() });

    let path = crate::common::utils::logger::log_path(&crate::common::utils::logger::today_str()).ok();
    out.report_path = path.map(|p| p.to_string_lossy().to_string());
    crate::common::utils::logger::log_event(crate::common::utils::logger::LogEvent {
        level: "ERROR",
        source: crate::common::utils::logger::source::DOCKER,
        category: crate::common::utils::logger::category::MODEL_RUNTIME,
        tag: engine,
        message: &report,
        model_id: Some(model_id),
        container: Some(&out.container),
        extra: Some(serde_json::json!({
            "event": "container.exit",
            "container": out.container,
            "status": out.status,
            "exit_code": out.exit_code,
            "oom_killed": out.oom_killed,
            "finished_at": out.finished_at,
        })),
        ..Default::default()
    });
    out
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn oom_and_signals_are_distinguished() {
        let oom = classify(true, "exited", Some(137), Some(true));
        assert!(oom.contains("OOM"), "{}", oom);
        assert!(oom.contains("显存利用率"), "{}", oom);
        // SIGKILL 但非 OOM：不能误报成内存不足
        let killed = classify(true, "exited", Some(137), Some(false));
        assert!(!killed.contains("OOM Killer"), "{}", killed);
        assert!(classify(true, "exited", Some(143), Some(false)).contains("SIGTERM"));
    }

    #[test]
    fn normal_exit_and_missing_container_are_distinguished() {
        assert!(classify(true, "exited", Some(0), Some(false)).contains("正常退出"));
        assert!(classify(false, "", None, None).contains("容器已不存在"));
        let segv = classify(true, "exited", Some(139), Some(false));
        assert!(segv.contains("exit=139"), "{}", segv);
    }

    #[test]
    fn running_container_is_not_reported_as_normal_exit() {
        // 运行中容器 ExitCode 恒为 0：不能据此误报「引擎正常退出」
        let running = classify(true, "running", Some(0), Some(false));
        assert!(!running.contains("正常退出"), "{}", running);
        assert!(running.contains("容器仍在运行"), "{}", running);
    }
}
