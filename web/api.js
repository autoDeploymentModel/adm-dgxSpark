// 前端传输层：替代 Tauri 的 invoke / listen。
// 契约见 doc/web-cli-implementation-spec.md §4.2 / §4.3。

const RPC_BASE = "/api/rpc/";

/**
 * @param {string} message
 * @param {string} code
 * @returns {Error}
 */
function apiError(message, code) {
  const err = new Error(message);
  /** @type {any} */ (err).code = code;
  return err;
}

/**
 * 调用后端命令。
 * @param {string} cmd 命令名（与 Rust 侧一致）
 * @param {Record<string, unknown>} [args] camelCase 参数
 */
export async function invoke(cmd, args) {
  let res;
  try {
    res = await fetch(RPC_BASE + encodeURIComponent(cmd), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(args || {}),
      credentials: "same-origin",
    });
  } catch (e) {
    throw apiError("无法连接服务器（请确认 adm-dgxSpark serve 仍在运行）", "network");
  }

  if (res.status === 401) {
    // 会话过期：回到服务端登录页
    location.reload();
    throw apiError("未登录或会话已过期", "unauthorized");
  }

  let body = null;
  try {
    body = await res.json();
  } catch (_) {
    body = null;
  }
  if (!res.ok || !body || body.ok === false) {
    throw apiError(
      (body && body.error) || "请求失败（HTTP " + res.status + "）",
      (body && body.code) || "http_" + res.status
    );
  }
  return body.data;
}

/** topic -> Set<handler> */
const handlers = new Map();
let source = null;
let rebuildTimer = 0;

/**
 * 订阅后端事件；回调参数保持 Tauri 形状 `{ payload }`，视图无需改动。
 * @param {string} topic
 * @param {(event: { payload: any }) => void} cb
 * @returns {() => void} 取消订阅
 */
export function listen(topic, cb) {
  if (!handlers.has(topic)) handlers.set(topic, new Set());
  handlers.get(topic).add(cb);
  scheduleRebuild();
  return function unsubscribe() {
    const set = handlers.get(topic);
    if (!set) return;
    set.delete(cb);
    // 取消订阅后同步收缩 SSE topics（如离开日志页时退掉 model-log）
    if (set.size === 0) handlers.delete(topic);
    scheduleRebuild();
  };
}

function activeTopics() {
  return Array.from(handlers.keys()).filter(function (k) {
    const set = handlers.get(k);
    return set && set.size > 0;
  });
}

function scheduleRebuild() {
  if (rebuildTimer) return;
  rebuildTimer = setTimeout(function () {
    rebuildTimer = 0;
    rebuild();
  }, 0);
}

function rebuild() {
  if (source) {
    source.close();
    source = null;
  }
  const topics = activeTopics();
  if (topics.length === 0) return;

  const es = new EventSource("/api/events?topics=" + encodeURIComponent(topics.join(",")));
  source = es;

  es.onopen = function () {
    setStreamOk(true);
  };
  es.onerror = function () {
    // EventSource 自带指数退避重连，这里只更新状态提示
    setStreamOk(false);
  };

  topics.forEach(function (topic) {
    es.addEventListener(topic, function (ev) {
      let payload = null;
      try {
        payload = ev.data ? JSON.parse(ev.data) : null;
      } catch (_) {
        payload = null;
      }
      const set = handlers.get(topic);
      if (!set) return;
      set.forEach(function (fn) {
        try {
          fn({ payload: payload });
        } catch (err) {
          console.error("[api] event handler error:", topic, err);
        }
      });
    });
  });
}

function setStreamOk(ok) {
  if (window.__adm_state) window.__adm_state.streamOk = ok;
  try {
    window.dispatchEvent(new CustomEvent("adm-stream", { detail: { ok: ok } }));
  } catch (_) {}
}

// ===== 独立主题订阅（model-log 这类默认不订阅、量大的主题）=====
// 单开一条 SSE，生命周期跟随订阅者；不参与主连接 topics 重建，避免切换日志页时
// 主连接重连丢 model-started / model-stopped 等状态事件。
const isoHandlers = new Map();
let isoSource = null;

/**
 * 订阅单个大体量主题（独立 SSE 连接）。
 * @param {string} topic
 * @param {(event: { payload: any }) => void} cb
 * @returns {() => void} 取消订阅
 */
export function listenIsolated(topic, cb) {
  if (!isoHandlers.has(topic)) isoHandlers.set(topic, new Set());
  isoHandlers.get(topic).add(cb);
  rebuildIsolated();
  return function unsubscribe() {
    const set = isoHandlers.get(topic);
    if (!set) return;
    set.delete(cb);
    if (set.size === 0) isoHandlers.delete(topic);
    rebuildIsolated();
  };
}

function rebuildIsolated() {
  const topics = Array.from(isoHandlers.keys());
  if (topics.length === 0) {
    if (isoSource) { isoSource.close(); isoSource = null; }
    return;
  }
  if (isoSource) { isoSource.close(); isoSource = null; }

  const es = new EventSource("/api/events?topics=" + encodeURIComponent(topics.join(",")));
  isoSource = es;
  topics.forEach(function (topic) {
    es.addEventListener(topic, function (ev) {
      let payload = null;
      try {
        payload = ev.data ? JSON.parse(ev.data) : null;
      } catch (_) {
        payload = null;
      }
      const set = isoHandlers.get(topic);
      if (!set) return;
      set.forEach(function (fn) {
        try {
          fn({ payload: payload });
        } catch (err) {
          console.error("[api] isolated event handler error:", topic, err);
        }
      });
    });
  });
}

/** 退出登录（清除服务端会话） */
export async function logout() {
  try {
    await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
  } catch (_) {}
  location.reload();
}
