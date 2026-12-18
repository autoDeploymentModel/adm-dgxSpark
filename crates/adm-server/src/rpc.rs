//! RPC 分发：`POST /api/rpc/<cmd>`（契约见 spec §4.2）。
//!
//! 每个命令一个 `XxxArgs`（camelCase，缺字段走 Default），错误统一映射为
//! `{ok:false, code, error}` + 对应 HTTP 状态码。

use std::net::SocketAddr;
use std::sync::Arc;

use adm_core::common::types::{LaunchParams, Settings};
use adm_core::pages::{comfyui, dgx_deploy, hardware, index, model_list, settings, tensorfold};
use adm_core::AppError;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{test_ui, AppSrv};

/// 全部 40 个命令（用于区分「未知命令 404」与迁移期占位）
const KNOWN: &[&str] = &[
    "get_system_info",
    "get_hardware_info",
    "scan_local_models",
    "scan_part_files",
    "fetch_model_list",
    "download_model",
    "start_model",
    "stop_model",
    "get_model_status",
    "delete_local_model",
    "get_downloading_models",
    "get_downloading_phases",
    "cancel_download",
    "save_settings",
    "load_settings",
    "get_app_version",
    "read_log",
    "list_log_dates",
    "open_log_dir",
    "fix_docker_permission",
    "write_app_log",
    "clear_all_logs",
    "get_docker_mirror_config",
    "save_docker_mirror_config",
    "get_docker_proxy_config",
    "save_docker_proxy_config",
    "multi_node_probe",
    "ensure_ssh_key",
    "push_image_to_remote",
    "sync_model_to_remote",
    "get_app_data_dir",
    "get_local_username",
    "logout_current_user",
    "dgx_deploy_run",
    "comfyui_setup_status",
    "pull_comfyui_image",
    "start_test_ui",
    "stop_test_ui",
    "tensorfold_setup_status",
    "tensorfold_prepare",
];

// ===== 参数结构体 =====

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct DownloadModelArgs {
    model_id: String,
    model_files: Option<Vec<String>>,
    vllm_image: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct StartModelArgs {
    model_id: String,
    params: LaunchParams,
    device: Option<String>,
    vllm_image: Option<String>,
    vllm_flags: Option<Vec<String>>,
    vllm_env: Option<Vec<String>>,
    extra_mounts: Option<Vec<String>>,
    engine: Option<String>,
    engine_image: Option<String>,
    engine_command: Option<Vec<String>>,
    engine_ready_patterns: Option<Vec<String>>,
    engine_ready_probe: Option<bool>,
    engine_ready_path: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ModelIdArgs {
    model_id: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct SaveSettingsArgs {
    settings: Option<Settings>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ReadLogArgs {
    date: Option<String>,
    /// text（默认，设置页展示）| jsonl（原始逐行 JSON，导出/AI 分析）
    format: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct WriteAppLogArgs {
    level: String,
    tag: String,
    message: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct MirrorsArgs {
    mirrors: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ProxyArgs {
    proxy: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ProbeArgs {
    ip: String,
    user: String,
    port: u16,
    key: Option<String>,
    model_dir: Option<String>,
    image: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct PushImageArgs {
    ip: String,
    user: String,
    port: u16,
    key: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct SyncModelArgs {
    ip: String,
    user: String,
    port: u16,
    key: Option<String>,
    remote_model_dir: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct DgxDeployArgs {
    b_addr: String,
    b_port: u16,
    b_user: String,
    b_pass: String,
    a_user: String,
    a_pass: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ComfySetupArgs {
    model_id: String,
    image: String,
    model_files: Option<Vec<String>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ComfyPullArgs {
    model_id: String,
    image: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct StartTestUiArgs {
    port: Option<u16>,
}

// ===== 分发 =====

/// 需要留痕的写操作 / 长任务（只读命令不写日志，避免刷屏与日志自反馈）
const LOGGED_ACTIONS: &[&str] = &[
    "download_model",
    "start_model",
    "stop_model",
    "delete_local_model",
    "cancel_download",
    "save_settings",
    "clear_all_logs",
    "fix_docker_permission",
    "save_docker_mirror_config",
    "save_docker_proxy_config",
    "multi_node_probe",
    "ensure_ssh_key",
    "push_image_to_remote",
    "sync_model_to_remote",
    "dgx_deploy_run",
    "pull_comfyui_image",
    "start_test_ui",
    "stop_test_ui",
    "tensorfold_prepare",
];

fn should_log_rpc(cmd: &str, status: u16) -> bool {
    // 日志读取类命令绝不记录：否则日志页轮询会自己写日志，形成自反馈
    if matches!(cmd, "read_log" | "list_log_dates" | "write_app_log") {
        return false;
    }
    LOGGED_ACTIONS.contains(&cmd) || status >= 400
}

fn log_rpc(srv: &AppSrv, cmd: &str, resp: &Response, started: std::time::Instant, ip: &str) {
    let status = resp.status().as_u16();
    if !should_log_rpc(cmd, status) {
        return;
    }
    let ms = started.elapsed().as_millis() as u64;
    let level = if status >= 500 {
        "ERROR"
    } else if status >= 400 {
        "WARN"
    } else {
        "INFO"
    };
    let model_id = srv.ctx.running_model_id.lock().ok().and_then(|g| g.clone());
    let port = srv.ctx.running_port.lock().ok().and_then(|g| *g);
    adm_core::common::utils::logger::web_event(
        level,
        adm_core::common::utils::logger::category::RPC,
        "RPC",
        &format!("web rpc {} -> HTTP {} ({}ms)", cmd, status, ms),
        json!({
            "cmd": cmd,
            "status": status,
            "ok": status < 400,
            "duration_ms": ms,
            "model_id": model_id,
            "port": port,
            "ip": ip,
        }),
    );
}

pub async fn dispatch(
    State(srv): State<Arc<AppSrv>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Path(cmd): Path<String>,
    body: Bytes,
) -> Response {
    let started = std::time::Instant::now();
    let ip = addr.ip().to_string();
    let resp = route(srv.clone(), cmd.clone(), body).await;
    log_rpc(&srv, &cmd, &resp, started, &ip);
    resp
}

async fn route(srv: Arc<AppSrv>, cmd: String, body: Bytes) -> Response {
    if !KNOWN.contains(&cmd.as_str()) {
        return not_found(&cmd);
    }

    let ctx = srv.ctx.clone();
    let result: Result<Value, AppError> = match cmd.as_str() {
        // ── index ──
        "get_system_info" => to_value(index::get_system_info(ctx.clone()).await),
        "get_hardware_info" => to_value(hardware::get_hardware_info(&ctx)),

        // ── model_list ──
        "scan_local_models" => to_value(model_list::scan_local_models(ctx.clone()).await),
        "scan_part_files" => to_value(model_list::scan_part_files(ctx.clone()).await),
        "fetch_model_list" => to_value(model_list::fetch_model_list().await),
        "download_model" => match parse::<DownloadModelArgs>(&body) {
            Ok(a) => to_value(
                model_list::download_model(ctx.clone(), a.model_id, a.model_files, a.vllm_image)
                    .await,
            ),
            Err(resp) => return resp,
        },
        "start_model" => match parse::<StartModelArgs>(&body) {
            Ok(a) => {
                // 启动可能持续数十分钟，且 TensorFold 在拉起容器前即发布运行态以支持取消；
                // 放入独立任务执行，避免浏览器刷新 / 断开连接时 axum 丢弃处理器 future
                // 导致启动半途中止、容器与运行态残留（JoinHandle 被 drop 时任务仍继续运行）。
                let task_ctx = ctx.clone();
                let joined = tokio::spawn(async move {
                    model_list::start_model(
                        task_ctx.clone(),
                        task_ctx,
                        a.model_id,
                        a.params,
                        a.device,
                        a.vllm_image,
                        a.vllm_flags,
                        a.vllm_env,
                        a.extra_mounts,
                        a.engine,
                        a.engine_image,
                        a.engine_command,
                        a.engine_ready_patterns,
                        a.engine_ready_probe,
                        a.engine_ready_path,
                    )
                    .await
                })
                .await;
                to_value(
                    joined.unwrap_or_else(|e| {
                        Err(AppError::msg(format!("启动任务异常终止: {}", e)))
                    }),
                )
            }
            Err(resp) => return resp,
        },
        "stop_model" => to_value(model_list::stop_model(ctx.clone(), ctx.clone()).await),
        "get_model_status" => to_value(model_list::get_model_status(ctx.clone()).await),
        "delete_local_model" => match parse::<ModelIdArgs>(&body) {
            Ok(a) => to_value(model_list::delete_local_model(ctx.clone(), ctx.clone(), a.model_id).await),
            Err(resp) => return resp,
        },
        "get_downloading_models" => to_value(model_list::get_downloading_models(ctx.clone()).await),
        "get_downloading_phases" => to_value(model_list::get_downloading_phases(ctx.clone()).await),
        "cancel_download" => match parse::<ModelIdArgs>(&body) {
            Ok(a) => to_value(model_list::cancel_download(ctx.clone(), a.model_id).await),
            Err(resp) => return resp,
        },

        // ── settings ──
        "save_settings" => match parse::<SaveSettingsArgs>(&body) {
            Ok(a) => match a.settings {
                Some(s) => to_value(settings::save_settings(ctx.clone(), s).await),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "ok": false,
                            "code": "invalid_input",
                            "error": "缺少 settings"
                        })),
                    )
                        .into_response()
                }
            },
            Err(resp) => return resp,
        },
        "load_settings" => to_value(settings::load_settings(ctx.clone()).await),
        "get_app_version" => to_value(settings::get_app_version(ctx.clone()).await),
        "read_log" => match parse::<ReadLogArgs>(&body) {
            Ok(a) => to_value(settings::read_log(a.date, a.format).await),
            Err(resp) => return resp,
        },
        "list_log_dates" => to_value(settings::list_log_dates().await),
        "open_log_dir" => to_value(settings::open_log_dir().await),
        "fix_docker_permission" => to_value(settings::fix_docker_permission().await),
        "write_app_log" => match parse::<WriteAppLogArgs>(&body) {
            Ok(a) => to_value(settings::write_app_log(a.level, a.tag, a.message).await),
            Err(resp) => return resp,
        },
        "clear_all_logs" => to_value(settings::clear_all_logs().await),
        "get_docker_mirror_config" => to_value(settings::get_docker_mirror_config().await),
        "save_docker_mirror_config" => match parse::<MirrorsArgs>(&body) {
            Ok(a) => to_value(settings::save_docker_mirror_config(a.mirrors).await),
            Err(resp) => return resp,
        },
        "get_docker_proxy_config" => to_value(settings::get_docker_proxy_config().await),
        "save_docker_proxy_config" => match parse::<ProxyArgs>(&body) {
            Ok(a) => to_value(settings::save_docker_proxy_config(a.proxy).await),
            Err(resp) => return resp,
        },
        "multi_node_probe" => match parse::<ProbeArgs>(&body) {
            Ok(a) => to_value(
                settings::multi_node_probe(
                    ctx.clone(),
                    a.ip,
                    a.user,
                    a.port,
                    a.key,
                    a.model_dir,
                    a.image,
                )
                .await,
            ),
            Err(resp) => return resp,
        },
        "ensure_ssh_key" => to_value(settings::ensure_ssh_key().await),
        "push_image_to_remote" => match parse::<PushImageArgs>(&body) {
            Ok(a) => to_value(
                settings::push_image_to_remote(ctx.clone(), a.ip, a.user, a.port, a.key).await,
            ),
            Err(resp) => return resp,
        },
        "sync_model_to_remote" => match parse::<SyncModelArgs>(&body) {
            Ok(a) => to_value(
                settings::sync_model_to_remote(
                    ctx.clone(),
                    a.ip,
                    a.user,
                    a.port,
                    a.key,
                    a.remote_model_dir,
                )
                .await,
            ),
            Err(resp) => return resp,
        },
        "get_app_data_dir" => to_value(settings::get_app_data_dir(ctx.clone()).await),
        "get_local_username" => to_value(settings::get_local_username().await),
        "logout_current_user" => Err(AppError::Conflict(
            "服务模式下不支持注销当前用户，请在服务器终端执行注销或重启 adm 服务".to_string(),
        )),

        // ── dgx_deploy ──
        "dgx_deploy_run" => match parse::<DgxDeployArgs>(&body) {
            Ok(a) => to_value(
                dgx_deploy::dgx_deploy_run(
                    ctx.clone(),
                    a.b_addr,
                    a.b_port,
                    a.b_user,
                    a.b_pass,
                    a.a_user,
                    a.a_pass,
                )
                .await,
            ),
            Err(resp) => return resp,
        },

        // ── comfyui ──
        "comfyui_setup_status" => match parse::<ComfySetupArgs>(&body) {
            Ok(a) => to_value(
                comfyui::comfyui_setup_status(ctx.clone(), a.model_id, a.image, a.model_files).await,
            ),
            Err(resp) => return resp,
        },
        "pull_comfyui_image" => match parse::<ComfyPullArgs>(&body) {
            Ok(a) => to_value(comfyui::pull_comfyui_image(ctx.clone(), a.model_id, a.image).await),
            Err(resp) => return resp,
        },

        // ── tensorfold ──
        "tensorfold_setup_status" => match parse::<ModelIdArgs>(&body) {
            Ok(a) => to_value(tensorfold::tensorfold_setup_status(ctx.clone(), a.model_id).await),
            Err(resp) => return resp,
        },
        "tensorfold_prepare" => match parse::<ModelIdArgs>(&body) {
            Ok(a) => to_value(tensorfold::tensorfold_prepare(ctx.clone(), a.model_id).await),
            Err(resp) => return resp,
        },

        // ── test_ui ──
        "start_test_ui" => match parse::<StartTestUiArgs>(&body) {
            Ok(a) => {
                let port = a
                    .port
                    .or_else(|| ctx.running_port.lock().ok().and_then(|g| *g));
                Ok(Value::from(test_ui::start(port)))
            }
            Err(resp) => return resp,
        },
        "stop_test_ui" => {
            test_ui::stop();
            Ok(Value::Null)
        }

        _ => return not_found(&cmd),
    };

    match result {
        Ok(data) => Json(json!({"ok": true, "data": data})).into_response(),
        Err(e) => map_err(e),
    }
}

/// 解析参数体：空 body 走 Default，非法 JSON → 400
fn parse<T: serde::de::DeserializeOwned + Default>(body: &Bytes) -> Result<T, Response> {
    if body.is_empty() {
        return Ok(T::default());
    }
    serde_json::from_slice::<T>(body).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "code": "invalid_input",
                "error": format!("参数解析失败: {}", e)
            })),
        )
            .into_response()
    })
}

fn to_value<T: serde::Serialize>(r: Result<T, AppError>) -> Result<Value, AppError> {
    let v = r?;
    serde_json::to_value(v).map_err(|e| AppError::msg(format!("序列化失败: {}", e)))
}

fn not_found(cmd: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({"ok": false, "code": "not_found", "error": format!("未知命令: {}", cmd)})),
    )
        .into_response()
}

pub fn map_err(e: AppError) -> Response {
    let (status, code) = match &e {
        AppError::InvalidInput(_) => (StatusCode::BAD_REQUEST, "invalid_input"),
        AppError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
        AppError::Conflict(_) => (StatusCode::CONFLICT, "conflict"),
        AppError::Cancelled(_) => (
            StatusCode::from_u16(499).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            "cancelled",
        ),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "internal"),
    };
    (
        status,
        Json(json!({"ok": false, "code": code, "error": e.to_string()})),
    )
        .into_response()
}
