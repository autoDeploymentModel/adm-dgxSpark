use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use sysinfo::System;

pub struct AppState {
    pub running_process: Mutex<Option<u32>>,
    pub running_model_id: Mutex<Option<String>>,
    pub running_port: Mutex<Option<u16>>,
    /// 当前运行的 vLLM Docker 容器名（仅 docker 部署方式使用）
    pub running_container: Mutex<Option<String>>,
    /// 当前运行的推理引擎（"vllm" / "sglang"；None = 未运行）
    pub running_engine: Mutex<Option<String>>,
    pub downloading_progress: Mutex<HashMap<String, u8>>,
    pub downloading_phase: Mutex<HashMap<String, String>>,
    /// 正在拉取镜像的 model_id 集合：镜像与权重下载互斥（同一模型不允许并发），
    /// 也用于挡住「重复点击拉镜」
    pub pulling_images: Mutex<HashSet<String>>,
    /// 下载取消标志：model_id → AtomicBool（置 true 后当前下载立即停止，保留 .part 续传）
    pub download_cancel: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub sys: Mutex<System>,
    /// config.json 读-改-写 互斥锁（防止前端操作并发写 config.json 互相覆盖）
    pub config_write_lock: std::sync::Mutex<()>,
    /// 全局标识：是否有模型成功启动
    pub model_running: Mutex<bool>,
    pub model_generation: Mutex<u64>,
    /// 启动进行中标志：挡住重复点击 / 并发触发的 start_model
    /// （两次启动会把同一台机器上的 head 拉起两次，两个实例抢 master 端口直接崩）
    pub start_in_progress: Mutex<bool>,
    /// 正在启动的模型 ID（与 start_in_progress 同步设置/清除，供 get_model_status 区分启动中与已启动）
    pub starting_model_id: Mutex<Option<String>>,
    /// 「预期停止」标记（模型 ID）：由 stop_model / 退出清理设置，由退出监控线程消费。
    /// 保存模型 ID 而非 bool，避免旧进程的退出监控在新模型启动后误命中。
    pub stop_expected: Mutex<Option<String>>,
    /// TensorFold 双机准备互斥锁（Some = 正在准备，值 = model_id）
    pub tensorfold_busy: Mutex<Option<String>>,
    /// TensorFold 内存看门狗任务取消句柄
    pub tensorfold_watchdog: Mutex<Option<tokio::task::AbortHandle>>,
    /// TensorFold 容器日志转发任务取消句柄
    pub tensorfold_tasks: Mutex<Vec<tokio::task::AbortHandle>>,
    /// TensorFold 存活监控任务取消句柄
    pub tensorfold_liveness: Mutex<Option<tokio::task::AbortHandle>>,
}

/// 「停止中」守卫：只有非正常返回（`?` bail）才清除标记；
/// 正常停止路径调用 [`StopGuard::disarm`] 保留标记，等退出监控线程消费。
pub struct StopGuard<'a> {
    state: &'a AppState,
    model_id: String,
    disarmed: bool,
}

impl<'a> StopGuard<'a> {
    pub fn new(state: &'a AppState, model_id: impl Into<String>) -> Self {
        Self { state, model_id: model_id.into(), disarmed: false }
    }

    /// 停止流程正常结束：标记留给退出监控线程消费（由 `take_stop_expected` 清除）。
    pub fn disarm(mut self) {
        self.disarmed = true;
    }
}

impl Drop for StopGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            self.state.clear_stop_if(&self.model_id);
        }
    }
}

/// 「启动进行中」守卫：start_model 无论正常返回还是中途 bail，Drop 时都会解除标志。
pub struct StartGuard<'a> {
    pub state: &'a AppState,
}

impl Drop for StartGuard<'_> {
    fn drop(&mut self) {
        self.state.end_start();
    }
}

impl AppState {
    pub fn new() -> Self {
        Self {
            running_process: Mutex::new(None),
            running_model_id: Mutex::new(None),
            running_port: Mutex::new(None),
            running_container: Mutex::new(None),
            running_engine: Mutex::new(None),
            downloading_progress: Mutex::new(HashMap::new()),
            downloading_phase: Mutex::new(HashMap::new()),
            pulling_images: Mutex::new(HashSet::new()),
            download_cancel: Mutex::new(HashMap::new()),
            sys: Mutex::new(System::new_all()),
            config_write_lock: std::sync::Mutex::new(()),
            model_running: Mutex::new(false),
            model_generation: Mutex::new(0),
            start_in_progress: Mutex::new(false),
            starting_model_id: Mutex::new(None),
            stop_expected: Mutex::new(None),
            tensorfold_busy: Mutex::new(None),
            tensorfold_watchdog: Mutex::new(None),
            tensorfold_tasks: Mutex::new(Vec::new()),
            tensorfold_liveness: Mutex::new(None),
        }
    }

    /// 尝试进入「启动中」状态：已在启动中返回 false（调用方应拒绝本次启动）
    pub fn try_begin_start(&self) -> bool {
        let mut g = self.start_in_progress.lock().unwrap_or_else(|e| e.into_inner());
        if *g {
            return false;
        }
        *g = true;
        true
    }

    /// 记录本次启动流程的模型 ID（`start_model_inner` 取得 StartGuard 后立即调用）
    pub fn begin_start_model(&self, model_id: &str) {
        *self.starting_model_id.lock().unwrap_or_else(|e| e.into_inner()) = Some(model_id.to_string());
    }

    /// 退出「启动中」状态（启动流程结束 / 失败时调用，正常由 StartGuard Drop 触发）
    pub fn end_start(&self) {
        *self.start_in_progress.lock().unwrap_or_else(|e| e.into_inner()) = false;
        *self.starting_model_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// 标记「预期停止」（stop_model / 退出清理开头调用）
    pub fn begin_stop(&self, model_id: &str) {
        *self.stop_expected.lock().unwrap_or_else(|e| e.into_inner()) = Some(model_id.to_string());
    }

    /// 退出监控线程消费预期停止标记：命中返回 true 并清除，避免影响下一次异常退出判断
    pub fn take_stop_expected(&self, model_id: &str) -> bool {
        let mut g = self.stop_expected.lock().unwrap_or_else(|e| e.into_inner());
        let hit = matches!(g.as_deref(), Some(k) if k.is_empty() || k == model_id);
        if hit {
            *g = None;
        }
        hit
    }

    /// 仅清除指定模型的标记（stop_model 非正常返回路径）
    fn clear_stop_if(&self, model_id: &str) {
        let mut g = self.stop_expected.lock().unwrap_or_else(|e| e.into_inner());
        let hit = matches!(g.as_deref(), Some(k) if k.is_empty() || k == model_id);
        if hit {
            *g = None;
        }
    }

    #[allow(dead_code)]
    pub fn get_running_pid(&self) -> Option<u32> {
        self.running_process.lock().map(|g| *g).unwrap_or(None)
    }

    #[allow(dead_code)]
    pub fn set_running_pid(&self, pid: u32) {
        *self.running_process.lock().unwrap_or_else(|e| e.into_inner()) = Some(pid);
    }

    #[allow(dead_code)]
    pub fn clear_running(&self) {
        *self.running_process.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.running_model_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.running_port.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.running_container.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.running_engine.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.model_running.lock().unwrap_or_else(|e| e.into_inner()) = false;
    }

    pub fn set_model_running(&self, running: bool) {
        *self.model_running.lock().unwrap_or_else(|e| e.into_inner()) = running;
    }

    pub fn bump_model_generation(&self) -> u64 {
        let mut g = self.model_generation.lock().unwrap_or_else(|e| e.into_inner());
        *g += 1;
        *g
    }

    #[allow(dead_code)]
    pub fn get_model_generation(&self) -> u64 {
        *self.model_generation.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_marker_is_model_scoped_and_consumed_once() {
        let state = AppState::new();
        state.begin_stop("m1");
        // 其他模型的退出监控不能消费/清除该标记
        assert!(!state.take_stop_expected("m2"));
        assert!(state.take_stop_expected("m1"));
        // 已消费：下一次异常退出不会被误判为预期停止
        assert!(!state.take_stop_expected("m1"));

        // 空标记（未知模型 ID）作为通配，兼容清理路径
        state.begin_stop("");
        assert!(state.take_stop_expected("any-model"));
    }
}
