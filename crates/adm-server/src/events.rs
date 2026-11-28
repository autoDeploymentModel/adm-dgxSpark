//! SSE：`GET /api/events?topics=a,b`。
//!
//! - 缺省订阅除 `model-log` 外的全部事件（日志量大，需显式订阅）
//! - 全局递增 `id` + 512 条环形缓冲；重连带 `Last-Event-ID` 时只补发状态类事件
//! - 心跳 15s；慢客户端在广播层丢弃，不阻塞生产者

use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream::Stream;
use tokio::sync::broadcast;

use crate::AppSrv;

const HISTORY_CAP: usize = 512;

/// 事件分发中心：给每个事件分配全局 id、保留最近 512 条、广播给所有 SSE 连接。
pub struct EventHub {
    seq: AtomicU64,
    history: Mutex<VecDeque<(u64, adm_core::Event)>>,
    tx: broadcast::Sender<(u64, adm_core::Event)>,
}

impl EventHub {
    pub fn new() -> Arc<Self> {
        let (tx, _rx) = broadcast::channel(1024);
        Arc::new(Self {
            seq: AtomicU64::new(0),
            history: Mutex::new(VecDeque::with_capacity(HISTORY_CAP)),
            tx,
        })
    }

    pub fn publish(&self, ev: adm_core::Event) {
        let id = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut h = self.history.lock().unwrap_or_else(|e| e.into_inner());
            h.push_back((id, ev.clone()));
            while h.len() > HISTORY_CAP {
                h.pop_front();
            }
        }
        let _ = self.tx.send((id, ev));
    }

    pub fn subscribe(&self) -> broadcast::Receiver<(u64, adm_core::Event)> {
        self.tx.subscribe()
    }

    /// 重连补发：只回放状态类事件（进度类不补，避免 UI 回退）
    pub fn replay_since(&self, last_id: u64) -> Vec<(u64, adm_core::Event)> {
        let h = self.history.lock().unwrap_or_else(|e| e.into_inner());
        h.iter()
            .filter(|(id, ev)| *id > last_id && is_state_topic(&ev.topic))
            .cloned()
            .collect()
    }
}

fn is_state_topic(topic: &str) -> bool {
    matches!(
        topic,
        "model-started" | "model-stopped" | "sudo-permission-fixed"
    )
}

fn included(topics: &Option<HashSet<String>>, topic: &str) -> bool {
    match topics {
        Some(set) => set.contains(topic) || set.contains("all"),
        None => topic != "model-log",
    }
}

fn frame_for(id: u64, ev: &adm_core::Event) -> Event {
    let data = serde_json::to_string(&ev.payload).unwrap_or_else(|_| "null".to_string());
    Event::default()
        .id(id.to_string())
        .event(ev.topic.clone())
        .data(data)
}

/// 把核心事件总线镜像到 EventHub（id 分配与缓冲都在 hub 内完成）
pub fn spawn_mirror(ctx: Arc<adm_core::Ctx>, hub: Arc<EventHub>) {
    let mut rx = ctx.subscribe();
    tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(ev) => hub.publish(ev),
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });
}

pub async fn stream(
    State(srv): State<Arc<AppSrv>>,
    Query(q): Query<HashMap<String, String>>,
    headers: HeaderMap,
) -> Response {
    let topics: Option<HashSet<String>> = q.get("topics").map(|raw| {
        raw.split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect()
    });

    let last_id = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    let replay = last_id
        .map(|id| srv.events.replay_since(id))
        .unwrap_or_default();

    let rx = srv.events.subscribe();
    let stream = build_stream(rx, topics, replay);
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("ping"))
        .into_response()
}

fn build_stream(
    rx: broadcast::Receiver<(u64, adm_core::Event)>,
    topics: Option<HashSet<String>>,
    replay: Vec<(u64, adm_core::Event)>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(
        (rx, topics, VecDeque::from(replay)),
        |(mut rx, topics, mut pending)| async move {
            loop {
                if let Some((id, ev)) = pending.pop_front() {
                    if !included(&topics, &ev.topic) {
                        continue;
                    }
                    return Some((Ok(frame_for(id, &ev)), (rx, topics, pending)));
                }
                match rx.recv().await {
                    Ok((id, ev)) => {
                        if !included(&topics, &ev.topic) {
                            continue;
                        }
                        return Some((Ok(frame_for(id, &ev)), (rx, topics, pending)));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        },
    )
}
