// @ts-nocheck 历史视图暂未类型化（jsconfig checkJs 全局开启，新代码请勿加此标记）
import { t as _t } from "../i18n.js";

const template = `
<style>
  #test-root {
    display: flex;
    flex-direction: column;
    height: 100%;
    padding: 20px;
  }

  .page-title {
    font-size: 18px;
    font-weight: 600;
    color: var(--c-text-hi);
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
    flex-shrink: 0;
  }

  .page-title::before {
    content: "";
    display: inline-block;
    width: 4px;
    height: 18px;
    background: var(--c-accent);
    border-radius: 2px;
  }

  #test-chat-pane {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    position: relative;
  }

  .test-chat-toolbar {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-bottom: 8px;
    flex-shrink: 0;
  }

  .test-chat-btn {
    background: var(--c-panel-2);
    border: 1px solid var(--c-border);
    color: var(--c-text-2);
    font-size: 12px;
    padding: 4px 12px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.15s;
  }

  .test-chat-btn:hover {
    border-color: var(--c-accent);
    color: var(--c-text-hi);
  }

  #test-chat-frame {
    flex: 1;
    min-height: 0;
    width: 100%;
    border: 1px solid var(--c-border);
    border-radius: 8px;
    background: var(--c-panel);
  }

  #test-chat-hint {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    top: 34px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 0 24px;
    color: var(--c-text-4);
    font-size: 13px;
    background: var(--c-bg-deep);
    border: 1px solid var(--c-border);
    border-radius: 8px;
  }
</style>
<div id="test-root">
  <div class="page-title">${_t("模型测试")}</div>
  <div id="test-chat-pane">
    <div class="test-chat-toolbar">
      <button class="test-chat-btn" id="test-chat-reload">${_t("刷新")}</button>
    </div>
    <iframe id="test-chat-frame" allow="clipboard-read; clipboard-write; microphone"></iframe>
    <div id="test-chat-hint"></div>
  </div>
</div>
`;

const invoke = () => window.__adm_invoke;
const S = () => window.__adm_state;

// 已加载到 iframe 的模型 id（相同模型不重复重载）
let framedModelId = null;
// 加载序号：模型快速启停时丢弃过期的异步结果，避免旧请求覆盖新状态
let loadSeq = 0;
// iframe 导航看门狗：迟迟不触发 load 时给出可见原因，而不是永远停在“加载中”
let loadWatchTimer = 0;

function showHint(els, text) {
  els.hint.style.display = "flex";
  els.hint.textContent = text;
}

function clearLoadWatch() {
  if (loadWatchTimer) { clearTimeout(loadWatchTimer); loadWatchTimer = 0; }
}

/** 给 Promise 加超时：避免 RPC 长期 pending 时页面停在“加载中” */
function timeoutOf(promise, ms, message) {
  return new Promise(function(resolve, reject) {
    var timer = setTimeout(function() { reject(new Error(message)); }, ms);
    promise.then(
      function(v) { clearTimeout(timer); resolve(v); },
      function(e) { clearTimeout(timer); reject(e); }
    );
  });
}

/** 等代理就绪：/props 503（未绑定或模型未就绪）时不挂 iframe，给出可读原因 */
async function proxyReady(els, seq) {
  var ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
  var timer = ctrl ? setTimeout(function() { ctrl.abort(); }, 8000) : 0;
  try {
    var res = await fetch("/test-ui/props?autoload=false", {
      credentials: "same-origin",
      cache: "no-store",
      signal: ctrl ? ctrl.signal : undefined
    });
    if (timer) clearTimeout(timer);
    if (seq !== loadSeq) return false;
    if (res.ok) return true;
    var detail = "";
    try {
      var body = await res.json();
      detail = (body && body.error && body.error.message) || "";
    } catch (_) {}
    showHint(els, _t("测试页代理未就绪") + "（/props " + res.status +
      (detail ? "：" + detail : "") + "），" + _t("请确认模型已完全启动后点「刷新」"));
    return false;
  } catch (e) {
    if (timer) clearTimeout(timer);
    if (seq !== loadSeq) return false;
    showHint(els, _t("测试页代理未就绪: ") + e);
    return false;
  }
}

/** 清除旧 llama-ui Service Worker / Cache Storage，避免缓存损坏的 CSS 或旧 /props、/v1 响应 */
async function clearLegacyTestUiCache() {
  if (!("serviceWorker" in navigator)) return;
  try {
    var regs = await navigator.serviceWorker.getRegistrations();
    await Promise.all(regs.map(function(r) { return r.unregister(); }));
    if (typeof caches !== "undefined") {
      var keys = await caches.keys();
      await Promise.all(keys.map(function(k) { return caches.delete(k); }));
    }
  } catch (_) {}
}

/** 直接打开 #/test（未经过首页）时，从服务端补齐运行态 */
async function syncRunningState() {
  var st = S();
  if (st.runningModelId && st.runningModelPort) {
    if (!st.modelList || !st.modelList.length) {
      try { st.modelList = await timeoutOf(invoke()("fetch_model_list"), 5000, "fetch_model_list"); } catch (_) {}
    }
    return;
  }
  try {
    var status = await timeoutOf(invoke()("get_model_status"), 5000, "get_model_status");
    if (!status || !status.running || !status.model_id || !status.port) return;
    st.runningModelId = status.model_id;
    st.runningModelPort = status.port;
    if (!st.modelList || !st.modelList.length) {
      try { st.modelList = await timeoutOf(invoke()("fetch_model_list"), 5000, "fetch_model_list"); } catch (_) {}
    }
  } catch (e) {
    console.warn("[test] 获取模型状态失败:", e);
  }
}

function chatEls() {
  return {
    frame: document.getElementById("test-chat-frame"),
    hint: document.getElementById("test-chat-hint"),
    reload: document.getElementById("test-chat-reload")
  };
}

/** 让 iframe 指向内置测试页（惰性启动 Rust 本地服务并把代理指向当前模型端口） */
async function loadChatFrame() {
  var seq = ++loadSeq;
  clearLoadWatch();
  var els = chatEls();
  if (!els.frame || !els.hint) return;
  var st = S();
  var modelId = st.runningModelId;
  var port = st.runningModelPort;

  // 无运行中的模型：显示提示
  if (!modelId || !port) {
    framedModelId = null;
    els.frame.removeAttribute("src");
    els.frame.style.display = "none";
    showHint(els, _t("请先在首页启动模型，启动后即可在此对话测试"));
    return;
  }

  // 同一模型且已加载：直接显示，不打断页面内状态
  if (framedModelId === modelId && els.frame.getAttribute("src")) {
    els.frame.style.display = "block";
    els.hint.style.display = "none";
    return;
  }

  // 音视频生成类模型（扩散引擎，如 MiniMax-H3）没有对话接口：不加载对话 UI，直接给出 API 地址
  var runningModel = (st.modelList || []).find(function(m) { return m.model_id === modelId; });
  if (runningModel && runningModel.support_video) {
    framedModelId = null;
    els.frame.removeAttribute("src");
    els.frame.style.display = "none";
    showHint(els, _t("当前模型为音视频生成模型，请通过视频生成 API 调用：") +
      "http://" + location.hostname + ":" + port + "/v1/videos（异步任务，详见部署文档）");
    return;
  }

  els.hint.style.display = "flex";
  els.hint.textContent = _t("测试页面加载中...");
  try {
    var model = (st.modelList || []).find(function(m) { return m.model_id === modelId; });
    var vision = !!(model && model.support_images);
    await timeoutOf(
      invoke()("start_test_ui", { port: port, modelId: modelId, vision: vision }),
      10000,
      _t("start_test_ui 10 秒未返回（服务端未响应）")
    );
    if (seq !== loadSeq) return;
    await clearLegacyTestUiCache();
    if (seq !== loadSeq) return;
    if (!(await proxyReady(els, seq))) return;
    // 同源挂载（spec D4）：端口来自服务端，主机名取当前页面
    var url = location.origin + "/test-ui/";
    framedModelId = modelId;
    els.frame.onload = function() {
      if (seq !== loadSeq) return;
      clearLoadWatch();
      if (els.frame.getAttribute("src")) els.hint.style.display = "none";
    };
    // 附加 cache-buster：同一地址也能强制 iframe 重新加载（SvelteKit base 按路径计算，不受 query 影响）
    els.frame.src = url + (url.indexOf("?") === -1 ? "?" : "&") + "t=" + Date.now();
    els.frame.style.display = "block";
    loadWatchTimer = setTimeout(function() {
      loadWatchTimer = 0;
      if (seq !== loadSeq) return;
      showHint(els, _t("测试页面加载超时，请点「刷新」重试"));
    }, 25000);
  } catch (e) {
    if (seq !== loadSeq) return;
    clearLoadWatch();
    framedModelId = null;
    els.frame.removeAttribute("src");
    els.frame.style.display = "none";
    showHint(els, _t("测试页面加载失败: ") + e);
  }
}

function handleTauriEvent(type, payload) {
  if (type === "model-started" || type === "model-stopped") {
    framedModelId = null;
    if (type === "model-stopped") {
      // 解绑代理目标：/props 与 /v1/* 返回 503，避免指向已停止的端口
      invoke()("stop_test_ui").catch(function() {});
    }
    loadChatFrame();
  }
}

export default {
  template,
  async mount(root) {
    root.innerHTML = template;

    var els = chatEls();
    if (els.reload) {
      els.reload.addEventListener("click", function() {
        framedModelId = null;
        clearLoadWatch();
        loadChatFrame();
      });
    }
    await syncRunningState();
    loadChatFrame();
  },
  unmount() {
    clearLoadWatch();
  },
  handleTauriEvent: handleTauriEvent
};
