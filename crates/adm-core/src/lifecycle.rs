//! 进程退出清理：从原 `src-tauri/src/lib.rs` 的 `cleanup_processes` 迁入。
//! 入口改为 SIGINT/SIGTERM（见 adm-cli），幂等。

use crate::ctx::Ctx;

/// 清理所有子进程（模型 / 容器）。幂等，重复调用安全。
pub fn cleanup_processes(ctx: &Ctx) {
    // 标记「预期停止」：引擎退出线程据此不把这次退出当成异常（不误报 OOM/崩溃）
    let stopping_model = ctx
        .running_model_id
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    ctx.begin_stop(&stopping_model);
    // 强杀记录中的模型/SD 进程（整棵进程树）
    let pid_opt = ctx.running_process.lock().ok().and_then(|l| *l);
    if let Some(pid) = pid_opt {
        crate::common::utils::platform::kill_process_tree(pid);
    }

    // 推理引擎容器：多机 rank-0 先清理远端节点，再删本机容器
    let container_opt = ctx.running_container.lock().ok().and_then(|l| l.clone());
    if let Some(container) = container_opt {
        // 明确记录「模型随 ADM 退出而停止」：否则下次只看到 docker 里空空如也、
        // 页面显示未启动，误以为模型自己崩了
        crate::common::utils::logger::write_log(
            "INFO",
            "MODEL",
            &format!(
                "ADM 退出：按设计停止模型容器 {}（模型不会在 ADM 之外继续运行）；如需常驻请用 systemd 托管 adm-dgxSpark serve",
                container
            ),
        );
        if container.ends_with("-rank-0") {
            if let Ok(json) = std::fs::read_to_string(&ctx.paths.config) {
                if let Ok(parsed) = serde_json::from_str::<crate::common::types::Settings>(&json) {
                    let mn = parsed.multi_node_args;
                    let key: Option<String> = if mn.ssh_key_path.trim().is_empty() {
                        None
                    } else {
                        Some(mn.ssh_key_path.trim().to_string())
                    };
                    // 远端容器名与运行中容器同源（<base>-rank-<i>，兼容 vLLM / SGLang / TensorFold 前缀）
                    let base = container.strip_suffix("-rank-0").unwrap_or(&container);
                    for (i, node) in mn.nodes.iter().enumerate().skip(1) {
                        if node.is_self {
                            continue;
                        }
                        let c = format!("{}-rank-{}", base, i);
                        let script = crate::common::ssh::stop_container_script(&c);
                        let _ = crate::common::ssh::ssh_run_blocking(
                            &node.ip,
                            &node.ssh_user,
                            node.ssh_port,
                            key.as_deref(),
                            &script,
                            std::time::Duration::from_secs(3),
                        );
                    }
                    // TensorFold：顺带删除 vision sidecar（本地由下方 docker rm 处理，远端在此清理）
                    if base.starts_with("adm-tensorfold-") {
                        let vision = format!("{}-vision", base);
                        for node in mn.nodes.iter().skip(1) {
                            if node.is_self {
                                continue;
                            }
                            let script = format!(
                                "docker rm -f {} >/dev/null 2>&1 || true",
                                crate::common::ssh::sh_quote(&vision)
                            );
                            let _ = crate::common::ssh::ssh_run_blocking(
                                &node.ip,
                                &node.ssh_user,
                                node.ssh_port,
                                key.as_deref(),
                                &script,
                                std::time::Duration::from_secs(3),
                            );
                        }
                    }
                }
            }
        }
        let _ = crate::common::utils::platform::docker_cmd()
            .args(["stop", "-t", "3", &container])
            .output();
        let _ = crate::common::utils::platform::docker_cmd()
            .args(["rm", "-f", &container])
            .output();
        let base = container.strip_suffix("-rank-0").unwrap_or(&container);
        if base.starts_with("adm-tensorfold-") {
            let vision = format!("{}-vision", base);
            let _ = crate::common::utils::platform::docker_cmd()
                .args(["stop", "-t", "3", &vision])
                .output();
            let _ = crate::common::utils::platform::docker_cmd()
                .args(["rm", "-f", &vision])
                .output();
        }
    }

    // 兜底：按进程名清理任何残留的 llama-server 子进程
    #[cfg(target_os = "windows")]
    {
        crate::common::utils::platform::kill_process_by_name("llama-server.exe");
    }
    #[cfg(not(target_os = "windows"))]
    {
        crate::common::utils::platform::kill_process_by_name("llama-server");
    }
}
