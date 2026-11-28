//! 路由装配。顺序即契约（spec §4.1）。

use std::sync::Arc;

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use crate::{auth, events, rpc, static_files, AppSrv};

async fn health(State(srv): State<Arc<AppSrv>>) -> Json<serde_json::Value> {
    let running_model = srv
        .ctx
        .running_model_id
        .lock()
        .ok()
        .and_then(|g| g.clone());
    let running_port = srv.ctx.running_port.lock().ok().and_then(|g| *g);
    Json(json!({
        "ok": true,
        "data": {
            "version": adm_core::VERSION,
            "pid": std::process::id(),
            "uptimeSec": srv.started.elapsed().as_secs(),
            "running": { "modelId": running_model, "port": running_port }
        }
    }))
}

pub fn build(state: Arc<AppSrv>) -> Router {
    let protected = Router::new()
        .route("/api/rpc/{cmd}", post(rpc::dispatch))
        .route("/api/events", get(events::stream))
        .route("/api/session", get(auth::session_info))
        .route("/api/auth/logout", post(auth::logout))
        .route_layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth::require,
        ));

    Router::new()
        .route("/api/health", get(health))
        .route("/api/auth/login", post(auth::login))
        .merge(protected)
        // 内置测试页：/test-ui/* 与根路径 /props、/v1/* 同源（llama-ui 兼容相对与绝对路径）
        .route("/props", axum::routing::any(crate::test_ui::handle_any))
        .route("/v1", axum::routing::any(crate::test_ui::handle_any))
        .route("/v1/{*rest}", axum::routing::any(crate::test_ui::handle_any))
        .route("/test-ui", axum::routing::any(crate::test_ui::handle_any))
        .route("/test-ui/", axum::routing::any(crate::test_ui::handle_any))
        .route("/test-ui/{*rest}", axum::routing::any(crate::test_ui::handle_any))
        .fallback(get(static_files::serve))
        .with_state(state)
}
