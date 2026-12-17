// @ts-nocheck -- 历史视图暂未类型化（jsconfig checkJs 全局开启，新代码请勿加此标记）
import { t as _t } from "../i18n.js";
const template = `
<style>
  /* 全局 reset（*）由 index.html 壳层统一提供，视图内不重复定义；选择器尽量限定在本视图容器内 */

  .page-title {
    font-size: 18px;
    font-weight: 600;
    color: var(--c-text-hi);
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
    padding: 20px 20px 16px;
  }

  .page-title::before {
    content: "";
    display: inline-block;
    width: 4px;
    height: 18px;
    background: var(--c-accent);
    border-radius: 2px;
  }

  #model-list-root {
    display: flex;
    flex-direction: column;
    height: 100%;
    min-height: 0;
  }

  .filter-bar {
    flex-shrink: 0;
  }

  main {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overflow-x: hidden;
  }

  .card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
    gap: 16px;
    margin: 12px 20px 20px;
  }

  .model-card {
    position: relative;
    background: var(--c-panel);
    border: 1px solid var(--c-border);
    border-radius: 10px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s;
  }

  .model-card:hover {
    border-color: var(--c-accent);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
  }

  .model-card.card-running {
    border-color: rgba(33, 150, 243, 0.5);
    box-shadow: inset 3px 0 0 #2196f3;
  }

  .model-card.card-running:hover {
    box-shadow: inset 3px 0 0 #2196f3, 0 6px 20px rgba(0, 0, 0, 0.3);
  }

  .model-card.card-unavailable {
    opacity: 0.6;
  }

  .card-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }

  .card-header .status-badge {
    flex-shrink: 0;
  }

  .model-name {
    font-weight: 600;
    font-size: 15px;
    color: var(--c-text-hi);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }

  .card-meta {
    font-size: 13px;
    color: var(--c-text-2);
  }

  .card-features {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .card-actions {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    border-top: 1px solid var(--c-border-soft);
    padding-top: 12px;
    margin-top: auto;
  }

  .card-progress {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 3px;
    background: rgba(var(--c-accent-rgb), 0.15);
  }

  .card-progress-fill {
    height: 100%;
    width: 0;
    background: var(--c-accent);
    transition: width 0.3s ease;
  }

  .grid-message {
    grid-column: 1 / -1;
    text-align: center;
    padding: 40px;
    color: var(--c-text-2);
  }

  .feature-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 500;
  }

  .feature-supported {
    background: rgba(76, 175, 80, 0.15);
    color: #4caf50;
    border: 1px solid rgba(76, 175, 80, 0.3);
  }

  .status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 500;
  }

  .status-available {
    background: rgba(76, 175, 80, 0.15);
    color: #4caf50;
    border: 1px solid rgba(76, 175, 80, 0.3);
  }

  .status-unavailable {
    background: rgba(244, 67, 54, 0.15);
    color: #f44336;
    border: 1px solid rgba(244, 67, 54, 0.3);
  }

  .status-running {
    background: rgba(33, 150, 243, 0.15);
    color: #2196f3;
    border: 1px solid rgba(33, 150, 243, 0.3);
  }

  .btn {
    display: inline-block;
    padding: 5px 14px;
    border: none;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
  }

  .btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .btn-download {
    background: var(--c-accent);
    color: #fff;
  }

  .btn-download:hover:not(:disabled) {
    background: var(--c-accent-2);
  }

  .btn-download.downloaded {
    background: #2e7d32;
    cursor: default;
  }

  /* 下载中按钮可点击 = 停止下载 */
  .btn-cancel-download {
    background: #e53935;
  }

  .btn-cancel-download:hover:not(:disabled) {
    background: #c62828;
  }

  .btn-start {
    background: #1e88e5;
    color: #fff;
  }

  .btn-start:hover:not(:disabled) {
    background: #1565c0;
  }

  .btn-view {
    background: #00897b;
    color: #fff;
  }

  .btn-view:hover:not(:disabled) {
    background: #00695c;
  }

  .btn-stop {
    background: #e53935;
    color: #fff;
  }

  .btn-stop:hover:not(:disabled) {
    background: #c62828;
  }

  .btn-delete {
    background: transparent;
    color: #ef5350;
    border: 1px solid #ef5350;
  }

  .btn-delete:hover:not(:disabled) {
    background: #ef5350;
    color: #fff;
  }

  .modal-overlay {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0,0,0,0.5);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 1000;
  }

  .modal-box {
    background: var(--c-panel);
    border-radius: 12px;
    padding: 24px;
    min-width: 360px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
  }

  .modal-box h3 {
    color: #fff;
    font-size: 16px;
    margin-bottom: 12px;
  }

  .modal-box p {
    color: var(--c-text-2);
    font-size: 14px;
    margin-bottom: 20px;
  }

  .modal-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }

  .modal-actions .btn {
    padding: 8px 20px;
    font-size: 13px;
  }

  .btn-cancel {
    background: var(--c-border);
    color: var(--c-text);
  }

  .btn-cancel:hover {
    background: var(--c-border-hi);
  }

  .btn-confirm-delete {
    background: #ef5350;
    color: #fff;
  }

  .btn-confirm-delete:hover {
    background: #d32f2f;
  }

  .empty-state {
    grid-column: 1 / -1;
    text-align: center;
    padding: 60px 20px;
    color: var(--c-text-4);
  }

  .empty-state p {
    font-size: 14px;
  }

  .loading-spinner {
    display: inline-block;
    width: 16px;
    height: 16px;
    border: 2px solid rgba(var(--c-accent-rgb), 0.3);
    border-top-color: var(--c-accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin-right: 8px;
    vertical-align: middle;
  }

  @keyframes spin {
    to { transform: rotate(360deg); }
  }

  .error-toast {
    position: fixed;
    top: 20px;
    right: 20px;
    background: #c62828;
    color: #fff;
    padding: 12px 20px;
    border-radius: 8px;
    font-size: 13px;
    z-index: 1000;
    animation: slideIn 0.3s ease;
    max-width: 400px;
  }

  @keyframes slideIn {
    from { transform: translateX(100%); opacity: 0; }
    to { transform: translateX(0); opacity: 1; }
  }

  .log-line {
    white-space: pre-wrap;
    word-break: break-all;
  }

  .log-line.error {
    color: #ff6b6b;
  }

  .log-line.success {
    color: #69db7c;
  }

  .log-line.info {
    color: #74c0fc;
  }

  .log-line.warning {
    color: #ffd43b;
  }

  .log-line.stderr {
    color: #ff8787;
  }

  .filter-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0 20px 12px;
    flex-shrink: 0;
  }

  .filter-bar label {
    font-size: 13px;
    color: var(--c-text-2);
    white-space: nowrap;
  }

  .filter-bar select {
    background: var(--c-panel);
    color: var(--c-text);
    border: 1px solid var(--c-border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 13px;
    outline: none;
    cursor: pointer;
    min-width: 160px;
  }

  .filter-bar select:focus {
    border-color: var(--c-accent);
  }

  .filter-bar .model-desc-text {
    display: none;
  }

  /* ===== TensorFold 双机准备弹窗（样式前缀 tf-） ===== */
  .tf-modal-box {
    max-width: 580px;
    width: 92%;
    max-height: 88vh;
    overflow-y: auto;
  }

  .tf-modal-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }

  .tf-modal-head h3 {
    margin-bottom: 0;
  }

  .tf-close-btn {
    background: transparent;
    border: none;
    color: var(--c-text-2);
    font-size: 18px;
    line-height: 1;
    padding: 4px 6px;
    cursor: pointer;
  }

  .tf-row {
    font-size: 13px;
    color: var(--c-text-2);
    line-height: 1.8;
    margin-bottom: 6px;
    word-break: break-all;
  }

  .tf-row b {
    color: var(--c-text-hi);
    font-weight: 600;
  }

  .tf-section {
    border-top: 1px solid var(--c-border-soft);
    margin-top: 10px;
    padding-top: 10px;
  }

  .tf-steps {
    list-style: none;
    margin: 0;
    padding: 0;
  }

  .tf-step {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    font-size: 13px;
    line-height: 1.8;
    color: var(--c-text-2);
    padding: 2px 0;
  }

  .tf-step-ico {
    flex-shrink: 0;
    width: 16px;
    text-align: center;
  }

  .tf-step.tf-done .tf-step-ico {
    color: #69db7c;
  }

  .tf-step.tf-run .tf-step-ico {
    color: #74c0fc;
  }

  .tf-step.tf-skip .tf-step-ico {
    color: var(--c-text-4);
  }

  .tf-step.tf-error .tf-step-ico {
    color: #ff6b6b;
  }

  .tf-step-main {
    flex: 1;
    min-width: 0;
    word-break: break-all;
  }

  .tf-step-state {
    font-weight: 600;
    color: var(--c-text-hi);
  }

  .tf-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
  }

  .tf-conflict {
    border: 1px solid rgba(244, 67, 54, 0.4);
    background: rgba(244, 67, 54, 0.08);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
    color: #ff8a80;
    line-height: 1.7;
    margin-top: 10px;
  }

  .tf-hint {
    font-size: 12px;
    color: var(--c-text-3);
    line-height: 1.7;
    margin-top: 6px;
  }

  .tf-blocked-list {
    list-style: none;
    margin: 0 0 16px;
    padding: 0;
  }

  .tf-blocked-list li {
    position: relative;
    padding: 3px 0 3px 14px;
    font-size: 13px;
    line-height: 1.7;
    color: var(--c-text-2);
    word-break: break-all;
  }

  .tf-blocked-list li::before {
    content: "•";
    position: absolute;
    left: 2px;
    color: #ff8a80;
  }

  .tf-log {
    font-family: monospace;
    font-size: 12px;
    color: var(--c-text-2);
    background: var(--c-bg-deep);
    border-radius: 6px;
    padding: 8px 10px;
    margin-top: 8px;
    max-height: 110px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-all;
  }

  .tf-api-url {
    font-family: monospace;
    color: var(--c-text-hi);
    word-break: break-all;
  }

  .tf-btn {
    background: var(--c-bg-deep);
    color: var(--c-text);
    border: 1px solid var(--c-border);
    border-radius: 6px;
    font-size: 12px;
    padding: 6px 12px;
    cursor: pointer;
  }

  .tf-btn:hover:not(:disabled) {
    border-color: var(--c-accent);
  }

  .tf-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .tf-btn-primary {
    background: var(--c-accent);
    border-color: var(--c-accent);
    color: #fff;
  }
</style>
<div id="model-list-root">
<div class="page-title">${_t("模型列表")}</div>
<div class="filter-bar">
  <label for="device-select">${_t("适配机型")}</label>
  <select id="device-select"></select>
</div>
<main>
  <div class="card-grid" id="model-grid">
    <div class="grid-message">
      <span class="loading-spinner"></span>${_t("正在加载模型列表...")}
    </div>
  </div>
</main>
<div id="delete-modal" class="modal-overlay" style="display:none;">
  <div class="modal-box">
    <h3>${_t("确认删除")}</h3>
    <p id="delete-modal-msg">${_t("确定要删除此模型吗？删除后无法恢复。")}</p>
    <div class="modal-actions">
      <button class="btn btn-cancel" id="delete-modal-cancel">${_t("取消")}</button>
      <button class="btn btn-confirm-delete" id="delete-modal-confirm">${_t("确认删除")}</button>
    </div>
  </div>
</div>
<div id="tf-modal" class="modal-overlay" style="display:none;">
  <div class="modal-box tf-modal-box">
    <div class="tf-modal-head">
      <h3 id="tf-modal-title">${_t("双机准备")}</h3>
      <button class="tf-close-btn" id="tf-modal-close" title="${_t("关闭")}">✕</button>
    </div>
    <div id="tf-status-lines">
      <div class="tf-row" id="tf-node-status">${_t("节点：—")}</div>
      <div class="tf-row" id="tf-link-status">${_t("链路：—")}</div>
      <div class="tf-row" id="tf-memory-status">${_t("内存：—")}</div>
      <div class="tf-row" id="tf-disk-status">${_t("磁盘：—")}</div>
    </div>
    <div class="tf-section">
      <div class="tf-row"><b>${_t("API 地址")}</b>：<span class="tf-api-url" id="tf-api-url">—</span></div>
      <div class="tf-actions" style="margin-top:8px;">
        <button class="tf-btn" id="tf-copy-api-btn">${_t("复制 API 地址")}</button>
        <button class="tf-btn" id="tf-goto-test-btn">${_t("去测试页")}</button>
      </div>
    </div>
    <div class="tf-section">
      <div class="tf-row"><b>${_t("准备步骤")}</b></div>
      <ul class="tf-steps" id="tf-steps">
        <li class="tf-step" id="tf-step-1"><span class="tf-step-ico">○</span><span class="tf-step-main"><span class="tf-step-state">${_t("① 镜像")}</span> · <span id="tf-step-1-detail">—</span></span></li>
        <li class="tf-step" id="tf-step-2"><span class="tf-step-ico">○</span><span class="tf-step-main"><span class="tf-step-state">${_t("② 主权重")}</span> · <span id="tf-step-2-detail">—</span></span></li>
        <li class="tf-step" id="tf-step-3"><span class="tf-step-ico">○</span><span class="tf-step-main"><span class="tf-step-state">${_t("③ Engram")}</span> · <span id="tf-step-3-detail">—</span></span></li>
        <li class="tf-step" id="tf-step-4"><span class="tf-step-ico">○</span><span class="tf-step-main"><span class="tf-step-state">${_t("④ 资产")}</span> · <span id="tf-step-4-detail">—</span></span></li>
        <li class="tf-step" id="tf-step-5"><span class="tf-step-ico">○</span><span class="tf-step-main"><span class="tf-step-state">${_t("⑤ 就绪")}</span> · <span id="tf-step-5-detail">—</span></span></li>
      </ul>
      <div class="tf-log" id="tf-progress-line">—</div>
      <div class="tf-actions">
        <button class="tf-btn tf-btn-primary" id="tf-prepare-btn">${_t("一键准备")}</button>
      </div>
    </div>
    <div class="tf-section">
      <div class="tf-row"><b>${_t("只读参数")}</b> <span id="tf-params-line" style="font-family:monospace;font-size:12px;">—</span></div>
      <div class="tf-hint">${_t("参数统一由远程 model.json 配置；改清单后刷新生效；CONTEXT/POOL_TOKENS/PARALLEL/DRAFTS/KV_SPLIT 改动需重新一键准备")}</div>
      <div class="tf-hint">${_t("日志写入统一 JSONL（设置 → 运行日志）")}</div>
    </div>
    <div id="tf-conflict-box" class="tf-conflict" style="display:none;">
      <div id="tf-conflict-msg"></div>
      <div class="tf-actions" style="margin-top:8px;">
        <button class="tf-btn" id="tf-stop-other-btn">${_t("停止当前模型")}</button>
      </div>
    </div>
  </div>
</div>
<div id="tf-blocked-modal" class="modal-overlay" style="display:none;">
  <div class="modal-box tf-modal-box">
    <div class="tf-modal-head">
      <h3>${_t("启动前检查未通过")}</h3>
      <button class="tf-close-btn" id="tf-blocked-close-x" title="${_t("关闭")}">✕</button>
    </div>
    <p style="margin-bottom:12px;line-height:1.7;">${_t("以下准备逻辑尚未完成，请先打开准备弹窗完成一键准备：")}</p>
    <ul id="tf-blocked-list" class="tf-blocked-list"></ul>
    <div class="modal-actions">
      <button class="btn btn-cancel" id="tf-blocked-close-btn">${_t("关闭")}</button>
      <button class="btn btn-view" id="tf-blocked-open-btn">${_t("打开准备弹窗")}</button>
    </div>
  </div>
</div>
</div>
`;

let unlisteners = []; // kept for compat, no longer used (events handled globally)

const invoke = () => window.__adm_invoke;
const listen = () => window.__adm_listen;
const S = () => window.__adm_state;

function formatBytes(bytes) {
  if (bytes === 0) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + sizes[i];
}

function getUrlFilename(url) {
  return url ? url.split('/').pop() : null;
}

// HTML 转义：远端 model.json 内容会拼进 innerHTML / 属性，必须真实转义防注入
function escapeHtml(s) {
  if (s == null) return "";
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isModelAvailable(model) {
  const dev = S().currentDeviceFilter;
  if (!dev || dev === "all") return true;
  const devices = model.model_support_devices || [];
  return devices.length === 0 || devices.includes(dev);
}

// HF 仓库 ID 格式（如 RadixArk/Qwen3.8-Flash-Next-NVFP4，hfd.sh 整仓下载）
function isHfRepoId(entry) {
  if (/^https?:/i.test(entry)) return false;
  const parts = entry.split("/");
  return parts.length === 2 && parts[0] && parts[1];
}

function isModelDownloaded(modelId) {
  const local = S().localModels.find(m => m.model_id === modelId);
  if (!local) return false;
  const model = S().modelList.find(m => m.model_id === modelId);
  // 新格式（多文件目录模型）：所有文件齐全才算下载完成
  if (model && model.model_download_files && model.model_download_files.length > 0) {
    // 清单仅一条 "local"：手动放置并同步的本地模型，仅认 .done 标记
    if (model.model_download_files.length === 1 && model.model_download_files[0] === "local") {
      return local.has_done === true;
    }
    // HF 仓库 ID 格式（hfd.sh 整仓下载）：本地文件名不可预知，以 .done 标记为准
    if (model.model_download_files.every(isHfRepoId)) {
      return local.has_done === true;
    }
    return model.model_download_files.every(function(url) {
      const fname = getUrlFilename(url);
      return fname && local.files.includes(fname);
    });
  }
  return true;
}

function showToast(message) {
  const existing = document.querySelector(".error-toast");
  if (existing) existing.remove();
  const toast = document.createElement("div");
  toast.className = "error-toast";
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 10000);
}

function getFilteredModelList() {
  let list = S().modelList;
  // 应用/服务型条目（hidden_in_list，如 ComfyUI 服务）：不在模型列表渲染，由专用页管理
  list = list.filter(function(m) { return !m.hidden_in_list; });
  // 机型过滤：model_support_devices 为空 = 全机型可用
  const dev = S().currentDeviceFilter;
  if (dev && dev !== "all") {
    list = list.filter(function(m) {
      const devices = m.model_support_devices || [];
      return devices.length === 0 || devices.includes(dev);
    });
  }
  return list;
}

async function populateDeviceFilter() {
  var select = document.getElementById("device-select");
  // 切页时异步 init 可能晚于 unmount 完成：视图已卸载则静默返回
  if (!select) return;
  select.innerHTML = "";

  // 从远端模型配置收集机型集合（保持出现顺序去重），保证新机型接入后自动出现
  const devices = [];
  (S().modelList || []).forEach(function(m) {
    (m.model_support_devices || []).forEach(function(d) {
      if (!devices.includes(d)) devices.push(d);
    });
  });

  var optAll = document.createElement("option");
  optAll.value = "all";
  optAll.textContent = _t("全部机型");
  select.appendChild(optAll);
  devices.forEach(function(d) {
    var opt = document.createElement("option");
    opt.value = d;
    opt.textContent = d;
    select.appendChild(opt);
  });

  // 恢复上次选择（localStorage 记住，仅当机型仍存在时有效）
  var saved = "all";
  try { saved = localStorage.getItem("adm_device_filter") || "all"; } catch (_) {}
  if (saved !== "all" && !devices.includes(saved)) saved = "all";
  select.value = saved;
  S().currentDeviceFilter = saved;

  select.addEventListener("change", function() {
    S().currentDeviceFilter = this.value;
    try { localStorage.setItem("adm_device_filter", this.value); } catch (_) {}
    renderModelTable();
  });
}

function renderModelTable() {
  const grid = document.getElementById("model-grid");
  // 视图未挂载（切页中 / 已卸载）时静默跳过：否则 TypeError 会盖住真实的启动/操作错误
  if (!grid) return;
  const filteredList = getFilteredModelList();
  const st = S();

  if (filteredList.length === 0) {
    grid.innerHTML = '<div class="empty-state"><p>' + _t("暂无可用模型") + '</p></div>';
    return;
  }

  grid.innerHTML = "";

  filteredList.forEach((model) => {
    const available = isModelAvailable(model);
    const downloaded = isModelDownloaded(model.model_id);
    const isRunning = st.runningModelId === model.model_id;
    const isStarting = st.startingModelId === model.model_id;
    const isTf = String(model.engine || "").toLowerCase() === "tensorfold";

    const card = document.createElement("div");
    card.className = "model-card" + (isRunning ? " card-running" : (!available ? " card-unavailable" : ""));

    let statusHtml = "";
    if (isRunning) {
      statusHtml = '<span class="status-badge status-running">' + _t("已启动") + '</span>';
    } else if (isStarting) {
      statusHtml = '<span class="status-badge status-running">' + _t("启动中") + '</span>';
    } else if (available) {
      statusHtml = '<span class="status-badge status-available">' + _t("可用") + '</span>';
    } else {
      statusHtml = '<span class="status-badge status-unavailable">' + _t("不可用") + '</span>';
    }

    const partSize = st.partFiles[model.model_id];
    const downloadingProgress = st.downloadingModels[model.model_id];
    const safeModelId = escapeHtml(model.model_id);
    const modelFilesAttr = model.model_download_files && model.model_download_files.length > 0
      ? ' data-model-files="' + escapeHtml(JSON.stringify(model.model_download_files)) + '"'
      : '';
    const engineImage = (model.engine_image || model.vllm_image) || null;
    const modelImageAttr = engineImage
      ? ' data-model-image="' + escapeHtml(engineImage) + '"'
      : '';
    let downloadBtnHtml = "";
    if (downloaded) {
      downloadBtnHtml = '';
    } else if (downloadingProgress !== undefined) {
      downloadBtnHtml = '<button class="btn btn-download btn-cancel-download" data-model-id="' + safeModelId + '" data-cancel-btn="' + safeModelId + '" id="dl-' + safeModelId + '">' + _t("停止下载") + ' ' + downloadingProgress + '%</button>';
    } else if (partSize && partSize > 0) {
      downloadBtnHtml = '<button class="btn btn-download" data-model-id="' + safeModelId + '"' + modelFilesAttr + modelImageAttr + ' id="dl-' + safeModelId + '">' + _t("继续下载") + '</button>';
    } else if (available) {
      downloadBtnHtml = '<button class="btn btn-download" data-model-id="' + safeModelId + '"' + modelFilesAttr + modelImageAttr + ' id="dl-' + safeModelId + '">' + _t("下载") + '</button>';
    } else {
      downloadBtnHtml = '<button class="btn btn-download" disabled>' + _t("下载") + '</button>';
    }

    let actionsHtml = "";
    if (isRunning) {
      // TensorFold 无 WebUI（测试走底部「测试」Tab）：运行中不显示「查看模型」
      actionsHtml = isTf ? '' : '<button class="btn btn-view" id="view-' + safeModelId + '">' + _t("查看模型") + '</button>';
      actionsHtml += '<button class="btn btn-stop" data-stop-btn="' + safeModelId + '" id="stop-' + safeModelId + '">' + _t("关闭模型") + '</button>';
    } else if (isStarting) {
      // 启动中：从全局 pullProgress 恢复拉取进度显示（切页回来不丢）
      var pullPct = st.pullProgress && st.pullProgress[model.model_id];
      var startBtnText = (pullPct !== undefined && pullPct > 0)
        ? _t("拉取镜像 ") + pullPct + "%"
        : _t("启动中...");
      actionsHtml = '<button class="btn btn-start" disabled id="start-' + safeModelId + '" data-pull-pct="' + (pullPct || 0) + '">' + startBtnText + '</button>';
    } else if (downloaded && available) {
      actionsHtml = '<button class="btn btn-start" data-start-btn="' + safeModelId + '" id="start-' + safeModelId + '">' + _t("启动") + '</button>';
    } else if (downloaded) {
      actionsHtml = '<button class="btn btn-start" disabled>' + _t("启动") + '</button>';
    } else {
      actionsHtml = '';
    }
    if (downloaded && !isRunning) {
      actionsHtml += '<button class="btn btn-delete" data-delete-btn="' + safeModelId + '">' + _t("删除") + '</button>';
    }

    const features = [];
    if (model.support_tools) features.push('<span class="feature-badge feature-supported">' + _t("工具调用") + '</span>');
    if (model.support_reasoning) features.push('<span class="feature-badge feature-supported">' + _t("推理") + '</span>');
    if (model.support_images) features.push('<span class="feature-badge feature-supported">' + _t("图片识别") + '</span>');
    if (model.support_video) features.push('<span class="feature-badge feature-supported">' + _t("音视频生成") + '</span>');
    const featuresHtml = features.length > 0 ? '<div class="card-features">' + features.join('') + '</div>' : '';

    const progressVisible = downloadingProgress !== undefined;
    const progressValue = downloadingProgress !== undefined ? downloadingProgress : 0;

    const engineLower = String(model.engine || "").toLowerCase();
    const engineLabel = engineLower === "sglang" ? ' · SGLang' : (engineLower === "tensorfold" ? ' · TensorFold' : '');
    card.innerHTML =
      '<div class="card-header"><span class="model-name" title="' + safeModelId + '">' + escapeHtml(model.model_id) + '</span>' + statusHtml + '</div>' +
      '<div class="card-meta">' + escapeHtml(model.model_type || '-') + ' · ' + escapeHtml(model.model_size) + engineLabel + '</div>' +
      featuresHtml +
      '<div class="card-actions">' + downloadBtnHtml + actionsHtml + '</div>' +
      '<div class="card-progress" data-progress-wrap="' + safeModelId + '" style="display:' + (progressVisible ? 'block' : 'none') + ';">' +
        '<div class="card-progress-fill" data-progress-bar="' + safeModelId + '" style="width:' + progressValue + '%;"></div>' +
      '</div>';

    grid.appendChild(card);
  });

  bindRowEvents();
}

function bindRowEvents() {
  const st = S();
  // 下载/继续下载/停止下载共用同一个按钮元素，按 class 分发：
  // 非下载中 → handleDownload；下载中（含 handleDownload 内就地加的取消标记）→ handleCancelDownload
  const dlBtns = document.querySelectorAll('#model-grid .btn-download:not(.downloaded):not([disabled])');
  dlBtns.forEach(function(btn) {
    btn.addEventListener('click', function() {
      if (btn.classList.contains("btn-cancel-download")) {
        handleCancelDownload(btn.dataset.cancelBtn || btn.dataset.modelId);
      } else {
        handleDownload(btn);
      }
    });
  });
  const startBtns = document.querySelectorAll('#model-grid .btn-start[data-start-btn]');
  startBtns.forEach(function(btn) {
    btn.addEventListener('click', function() { handleStart(btn); });
  });
  const stopBtns = document.querySelectorAll('#model-grid .btn-stop[data-stop-btn]');
  stopBtns.forEach(function(btn) {
    btn.addEventListener('click', function() { handleStop(btn); });
  });
  const viewBtns = document.querySelectorAll('#model-grid .btn-view');
  viewBtns.forEach(function(btn) {
    btn.addEventListener('click', function() {
      const modelId = btn.id.replace('view-', '');
      goModel(modelId);
    });
  });
  const deleteBtns = document.querySelectorAll('#model-grid .btn-delete[data-delete-btn]');
  deleteBtns.forEach(function(btn) {
    btn.addEventListener('click', function() {
      const modelId = btn.dataset.deleteBtn;
      showDeleteConfirm(modelId);
    });
  });
}

async function handleDownload(btn) {
  const modelId = btn.dataset.modelId;
  console.log("[model_list] 开始下载模型:", modelId);
  // data-model-image 由卡片写入 engine_image（优先）或 vllm_image（回退）
  const engineImage = btn.dataset.modelImage || null;
  let modelFiles = null;
  if (btn.dataset.modelFiles) {
    try { modelFiles = JSON.parse(btn.dataset.modelFiles); } catch (_) { modelFiles = null; }
  }
  // 清单仅一条 "local"：本地模型需手动放置文件并写 .done 标记，不走下载流程
  if (modelFiles && modelFiles.length === 1 && modelFiles[0] === "local") {
    showToast(_t("本地模型请手动放置文件并写入 .done 标记后点击刷新，无需下载"));
    return;
  }
  if (btn) {
    const hasPart = S().partFiles[modelId] && S().partFiles[modelId] > 0;
    btn.textContent = hasPart ? _t("继续下载中...") : "0%";
    btn.disabled = false;
    // 标记为「可点击停止」：bindRowEvents 的委托处理器据此分发到 handleCancelDownload
    btn.classList.add("btn-cancel-download");
  }

  try {
    await invoke()("download_model", { modelId: modelId, modelFiles: modelFiles, vllmImage: engineImage });
    console.log("[model_list] 下载模型 invoke 完成:", modelId);
    // 文件 + 镜像拉取全部完成：清理拉取中状态并重渲染（「启动」按钮恢复可点）
    delete S().startingModelId;
    if (S().pullProgress) delete S().pullProgress[modelId];
    renderModelTable();
  } catch (e) {
    console.error("[model_list] 下载失败:", e);
    delete S().startingModelId;
    var errMsg = String(e);
    if (errMsg.indexOf("正在下载中") !== -1) {
      // 双击竞态：后端仍在下载中，不能清状态（否则真实下载失去停止按钮）
      showToast(errMsg);
      renderModelTable();
    } else {
      delete S().downloadingModels[modelId];
      // 下载中断（hfd 未完成等）保留已下文件：重扫 .part 并提示可续传，避免误以为要从头下
      try {
        const parts = await invoke()("scan_part_files");
        S().partFiles = {};
        for (const p of parts) S().partFiles[p.model_id] = p.existing_size;
      } catch (_) {}
      showToast(_t("下载失败: ") + e + _t("（已保留已下载文件，可再点「下载/继续下载」断点续传）"));
      renderModelTable();
    }
  }
}

// 点击下载中按钮 → 停止下载（Rust 侧置取消标志，保留 .part 供续传；事件驱动 UI 刷新）
async function handleCancelDownload(modelId) {
  console.log("[model_list] 停止下载模型:", modelId);
  // 立即反馈：按钮变「停止中...」并禁点，避免重复触发
  const btn = document.querySelector('#model-grid .btn-cancel-download[data-model-id="' + modelId + '"]');
  if (btn) {
    btn.disabled = true;
    btn.textContent = _t("停止中...");
  }
  try {
    await invoke()("cancel_download", { modelId: modelId });
  } catch (e) {
    console.error("[model_list] 停止下载失败:", e);
    // 后端无正在进行的下载 → 幽灵状态：清掉下载中标记并重渲染（按钮回到 下载/继续下载）
    if (String(e).indexOf("没有正在进行的下载") !== -1) {
      delete S().downloadingModels[modelId];
      renderModelTable();
    } else {
      showToast(_t("停止下载失败: ") + e);
      renderModelTable();
    }
  }
}

// Docker 权限修复弹窗
function showDockerPermissionDialog() {
  // 移除已有弹窗
  var existing = document.getElementById("docker-perm-overlay");
  if (existing) existing.remove();

  var overlay = document.createElement("div");
  overlay.id = "docker-perm-overlay";
  overlay.style.cssText = "position:fixed;inset:0;background:rgba(0,0,0,0.6);z-index:9999;display:flex;justify-content:center;align-items:center;";
  overlay.innerHTML =
    '<div style="background:var(--c-panel);border:1px solid var(--c-border);border-radius:12px;padding:28px 32px;max-width:440px;width:90%;box-shadow:0 8px 32px rgba(0,0,0,0.5);text-align:center;">' +
      '<div style="font-size:36px;margin-bottom:12px;">🔑</div>' +
      '<div style="font-size:18px;font-weight:600;color:var(--c-text-hi);margin-bottom:12px;">' + _t("Docker 权限不足") + '</div>' +
      '<div id="docker-perm-msg" style="font-size:14px;color:var(--c-text-2);line-height:1.7;margin-bottom:24px;">' +
        _t("当前用户无法访问 docker（不在 docker socket 属组，或会话未带上该组身份）。点击下方按钮，系统会弹出密码框按 socket 实际属组修复；修复后无需注销，ADM-BE 即可直接启动模型。") +
      '</div>' +
      '<div style="display:flex;gap:12px;justify-content:center;">' +
        '<button id="docker-perm-fix-btn" style="background:var(--c-accent);color:#fff;border:none;padding:10px 28px;border-radius:8px;font-size:14px;font-weight:500;cursor:pointer;">' + _t("一键修复") + '</button>' +
        '<button id="docker-perm-cancel-btn" style="background:var(--c-overlay);color:var(--c-text);border:none;padding:10px 28px;border-radius:8px;font-size:14px;cursor:pointer;">' + _t("取消") + '</button>' +
      '</div>' +
      '<div id="docker-perm-status" style="margin-top:16px;font-size:13px;color:var(--c-text-3);"></div>' +
    '</div>';
  document.body.appendChild(overlay);

  overlay.querySelector("#docker-perm-cancel-btn").addEventListener("click", function() { overlay.remove(); });
  overlay.querySelector("#docker-perm-fix-btn").addEventListener("click", async function() {
    var statusEl = overlay.querySelector("#docker-perm-status");
    var fixBtn = overlay.querySelector("#docker-perm-fix-btn");
    var msgEl = overlay.querySelector("#docker-perm-msg");
    fixBtn.disabled = true;
    fixBtn.textContent = _t("修复中...");
    statusEl.textContent = "";
    try {
      var msg = await invoke()("fix_docker_permission");
      if (msg === "PERMISSION_FIXED" || msg === "PERMISSION_FIXED_LOGOUT_HINT") {
        // PERMISSION_FIXED = 复验通过（无需注销）；LOGOUT_HINT = 已按属组修复但本会话仍未生效（需注销重登）
        msgEl.innerHTML = msg === "PERMISSION_FIXED"
          ? _t("权限已修复，无需注销。若希望在终端里也免 sudo，可稍后注销重新登录。请关闭本弹窗后重新点击「启动」。")
          : _t("已按 docker socket 实际属组修复权限，但本会话仍需注销重新登录才能生效。请注销重登并重启 ADM-BE 后重试。");
        statusEl.style.color = "#4caf50";
        statusEl.textContent = "";
        fixBtn.style.display = "none";
        overlay.querySelector("#docker-perm-cancel-btn").textContent = _t("关闭");
      } else {
        statusEl.style.color = "#4caf50";
        statusEl.textContent = msg;
        fixBtn.textContent = _t("已修复，请重启");
        fixBtn.disabled = false;
        fixBtn.onclick = function() { overlay.remove(); };
      }
    } catch (err) {
      var errStr = String(err);
      if (errStr.indexOf("PKEXEC_CANCELLED") !== -1) {
        // 用户取消了密码框
        statusEl.style.color = "var(--c-text-3)";
        statusEl.textContent = _t("已取消，可重新点击修复");
        fixBtn.disabled = false;
        fixBtn.textContent = _t("一键修复");
      } else if (errStr.indexOf("FALLBACK_TERMINAL") !== -1) {
        // pkexec 不可用，切换为终端命令提示
        var parts = errStr.split("|");
        var user = parts[1] || "";
        var cmd = parts.slice(2).join("|");
        msgEl.innerHTML = _t("系统不支持自动修复，请在终端手动执行以下命令（无需注销，重启 ADM-BE 后即可使用）：");
        statusEl.style.color = "var(--c-text-2)";
        statusEl.innerHTML = '<code style="display:block;background:var(--c-bg-deep);padding:12px 16px;border-radius:6px;font-family:monospace;font-size:13px;text-align:left;white-space:pre-wrap;margin-top:8px;">' + escapeHtml(cmd) + '</code>';
        fixBtn.style.display = "none";
      } else {
        statusEl.style.color = "#f44336";
        statusEl.textContent = _t("修复失败: ") + err;
        fixBtn.disabled = false;
        fixBtn.textContent = _t("一键修复");
      }
    }
  });
}

// 启动请求进行中标志：挡住重复点击（重复启动会在同一台机器上拉起两个 head，
// 两个实例抢分布式 master 端口 → EADDRINUSE 直接崩）
let startBusy = false;

async function handleStart(btn) {
  if (startBusy) {
    console.log("[model_list] 启动进行中，忽略重复点击");
    return;
  }
  const modelId = btn.dataset.startBtn;
  console.log("[model_list] 启动模型:", modelId);
  // TensorFold：启动前检测全部准备逻辑（节点 / 链路 / 镜像 / 主权重 / Engram / 资产 / 指纹），
  // 未完成则不调用 start_model，弹出对应缺失项提示（可一键打开准备弹窗）
  const tfInfo = (S().modelList || []).find(function(m) { return m.model_id === modelId; });
  if (tfInfo && String(tfInfo.engine || "").toLowerCase() === "tensorfold") {
    startBusy = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = _t("检测准备状态...");
    }
    let tfSt = null;
    try {
      tfSt = await refreshTensorfoldStatus(modelId);
    } finally {
      startBusy = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = _t("启动");
      }
    }
    if (!tfSt) {
      showToast(_t("获取双机准备状态失败，请稍后重试"));
      renderModelTable();
      return;
    }
    const blockers = tfCollectStartBlockers(tfSt);
    if (blockers.length > 0) {
      renderModelTable();
      showTensorfoldBlockedDialog(modelId, blockers);
      return;
    }
  }
  // 互斥守卫：ComfyUI 服务（hidden_in_list 条目）运行中时，禁止直接启动模型
  const comfyEntry = (S().modelList || []).find(function(m) {
    return String(m.engine || "").toLowerCase() === "comfyui";
  });
  if (comfyEntry && S().runningModelId === comfyEntry.model_id) {
    showToast(_t("ComfyUI 正在运行，请先在「视频生成」页停止后再启动该模型"));
    return;
  }
  // 置位必须在所有早退分支之后：早退在 try/finally 之外，先置位会让本页启动永久卡死
  startBusy = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = _t("启动中...");
  }
  try {
    const settings = await invoke()("load_settings");
    const params = settings.launch_params || settings.launchParams;

    if (!params) {
      console.error("[DEBUG] params is undefined! settings keys:", Object.keys(settings));
    }

    const device = S().currentDeviceFilter && S().currentDeviceFilter !== "all" ? S().currentDeviceFilter : null;

    // 每次启动前重新拉取远程 model.json，保证 vllm_flags / vllm_image 用的是最新线上配置
    // （用户改远程清单后无需重启应用 / 重新进入列表页；拉取失败则沿用内存列表，不阻塞启动）
    try {
      const fresh = await invoke()("fetch_model_list");
      if (Array.isArray(fresh) && fresh.length) S().modelList = fresh;
    } catch (e) {
      console.warn("[model_list] 启动前刷新模型清单失败，沿用内存列表:", e);
    }

    // 模型配置的 vllm_image（完整镜像名，旧字段）与 engine/engine_image → 区分 vLLM / SGLang 启动路径
    const model = (S().modelList || []).find(m => m.model_id === modelId);
    const engine = (model && model.engine) || null;
    const engineImage = (model && (model.engine_image || model.vllm_image)) || null;
    const vllmImage = (model && model.vllm_image) || null;
    // 模型配置的 vllm_flags（官方推荐启动参数）→ 优先级最高
    const vllmFlags = (model && model.vllm_flags) || null;
    // 模型配置的 vllm_env（官方推荐容器环境变量，KEY=VALUE）→ 注入 docker -e，优先级最高
    const vllmEnv = (model && model.vllm_env) || null;
    // 模型配置的 vllm_extra_mounts（附加挂载清单：model_id 列表 / 显式 `host:container` 映射）→ 逐条挂载
    const extraMounts = (model && model.vllm_extra_mounts && model.vllm_extra_mounts.length) ? model.vllm_extra_mounts : null;
    // 模型配置的 engine_command（容器内启动命令覆盖，如 SGLang 扩散服务 ["sglang","serve"]）
    const engineCommand = (model && model.engine_command && model.engine_command.length) ? model.engine_command : null;
    // 模型配置的 engine_ready_patterns（追加就绪关键字）/ engine_ready_probe（HTTP /health 探活）
    const engineReadyPatterns = (model && model.engine_ready_patterns && model.engine_ready_patterns.length) ? model.engine_ready_patterns : null;
    const engineReadyProbe = !!(model && model.engine_ready_probe);
    // 就绪探活路径（默认 /health；ComfyUI 用 /system_stats 等）
    const engineReadyPath = (model && model.engine_ready_path) || null;

    S().startingModelId = modelId;
    renderModelTable();

    await invoke()("start_model", { modelId: modelId, params: params, device: device, vllmImage: vllmImage, vllmFlags: vllmFlags, vllmEnv: vllmEnv, extraMounts: extraMounts, engine: engine, engineImage: engineImage, engineCommand: engineCommand, engineReadyPatterns: engineReadyPatterns, engineReadyProbe: engineReadyProbe, engineReadyPath: engineReadyPath });
    console.log("[model_list] 启动模型 invoke 完成:", modelId);
  } catch (e) {
    console.error("[model_list] 启动失败:", e);
    S().startingModelId = null;
    var errMsg = String(e);
    try { invoke()("write_app_log", { level: "ERROR", tag: "MODEL", message: "[启动失败] " + errMsg }); } catch (_) {}
    if (errMsg.indexOf("DOCKER_PERMISSION_DENIED") !== -1) {
      showDockerPermissionDialog();
    } else {
      showToast(_t("启动失败: ") + e);
    }
    renderModelTable();
  } finally {
    startBusy = false;
  }
}

async function handleStop(btn) {
  console.log("[model_list] 停止模型");
  if (btn) {
    btn.disabled = true;
    btn.textContent = _t("停止中...");
  }
  const prevModelId = S().runningModelId;
  try {
    await invoke()("stop_model");
    S().runningModelId = null;
    S().runningModelPort = null;
    if (prevModelId) {
      try { await refreshTensorfoldStatus(prevModelId); } catch (_) {}
      if (tfModalModelId === prevModelId) renderTensorfoldModal();
    }
    renderModelTable();
  } catch (e) {
    showToast(_t("停止失败: ") + e);
    if (btn) { btn.disabled = false; btn.textContent = _t("关闭模型"); }
  }
}

function goModel(modelId) {
  const port = S().runningModelPort || 5678;
  // 浏览器直接访问服务端所在主机（远程访问时 127.0.0.1 会指向客户端）
  window.openUrl("http://" + location.hostname + ":" + port);
}

function showDeleteConfirm(modelId) {
  const modal = document.getElementById("delete-modal");
  document.getElementById("delete-modal-msg").textContent = _t("确定要删除模型 \"") + modelId + _t("\" 吗？删除后无法恢复。");
  modal.style.display = "flex";
  modal.dataset.modelId = modelId;
}

function hideDeleteConfirm() {
  document.getElementById("delete-modal").style.display = "none";
}

async function handleDelete(modelId) {
  try {
    await invoke()("delete_local_model", { modelId: modelId });
    const idx = S().localModels.findIndex(function(m) { return m.model_id === modelId; });
    if (idx !== -1) S().localModels.splice(idx, 1);
    delete S().partFiles[modelId];
    renderModelTable();
  } catch (e) {
    showToast(_t("删除失败: ") + e);
  }
}

function updateProgressBar(modelId, progress) {
  const wrap = document.querySelector('[data-progress-wrap="' + modelId + '"]');
  if (wrap) wrap.style.display = "block";
  const bar = document.querySelector('[data-progress-bar="' + modelId + '"]');
  if (bar) bar.style.width = progress + "%";
}

// 字节/秒 → 可读速度：>=1MB/s 显示 MB/s，否则显示 KB/s（如 100KB/s）
function formatSpeed(bps) {
  if (!bps || bps <= 0) return "";
  const units = ["B/s", "KB/s", "MB/s", "GB/s"];
  let v = bps;
  let u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  let s = v >= 100 ? v.toFixed(0) : v.toFixed(1);
  if (s.endsWith(".0")) s = s.slice(0, -2);
  return s + units[u];
}

// ===== TensorFold 双机准备弹窗 =====
let tfModalModelId = null;
let tfBlockedModelId = null;
let tfPrepareBusy = false;
let tfStepEvents = {};
let tfProgressText = "";
let tfLastLog = "";
let tfModelLogUnsub = null;

function tfFindModel(modelId) {
  return (S().modelList || []).find(function(m) { return m.model_id === modelId; }) || null;
}

function tfStatusOf(modelId) {
  const map = S().tensorfoldStatus || {};
  return map[modelId] || null;
}

async function refreshTensorfoldStatus(modelId) {
  try {
    const res = await invoke()("tensorfold_setup_status", { modelId: modelId });
    if (!S().tensorfoldStatus) S().tensorfoldStatus = {};
    S().tensorfoldStatus[modelId] = res;
    return res;
  } catch (e) {
    console.warn("[tensorfold] 获取准备状态失败:", e);
    return null;
  }
}

function tfPortOf(modelId) {
  const model = tfFindModel(modelId);
  const env = (model && model.vllm_env) || [];
  for (let i = 0; i < env.length; i++) {
    const s = String(env[i] || "").trim();
    if (s.indexOf("PORT=") === 0) {
      const p = parseInt(s.slice(5).trim(), 10);
      if (p > 0) return p;
    }
  }
  return 8888;
}

function tfApiBase(modelId) {
  return "http://" + location.hostname + ":" + tfPortOf(modelId) + "/v1";
}

function tfStepAuto(i, status) {
  const s = status || {};
  if (i === 1) {
    const im = s.image || {};
    const ready = !!(im.local && im.worker);
    return {
      phase: ready ? "done" : "",
      detail: _t("镜像") + " " + (im.name || "—") + " · " + _t("本机") + " " + (im.local ? "✓" : "✗") + " · " + _t("节点") + " " + (im.worker ? "✓" : "✗")
    };
  }
  if (i === 2) {
    const w = s.weights || {};
    const ready = !!(w.localReady && w.workerReady);
    let d = _t("主权重") + " · " + _t("本地") + " " + (w.localReady ? "✓" : "✗") + " · " + _t("节点") + " " + (w.workerReady ? "✓" : "✗");
    if (w.missing && w.missing.length) d += " · " + _t("缺失") + " " + w.missing.slice(0, 8).join(", ");
    d += " · " + _t("用卡片『下载』按钮下载主权重");
    return { phase: ready ? "done" : "", detail: d };
  }
  if (i === 3) {
    const e = s.engram || {};
    const ready = !!(e.srcReady && e.packedR0 && e.packedR1);
    return {
      phase: ready ? "done" : "",
      detail: "Engram（" + String(e.revision || "—").slice(0, 8) + "）· " + _t("源") + " " + (e.srcReady ? "✓" : "✗") + " · rank0 " + (e.packedR0 ? "✓" : "✗") + " · rank1 " + (e.packedR1 ? "✓" : "✗")
    };
  }
  if (i === 4) {
    const a = s.assets || {};
    const ready = !!a.ready;
    return {
      phase: ready ? "done" : "",
      detail: _t("运行时资产") + " · context " + (a.context || "—") + (ready ? "" : " · " + _t("未生成"))
    };
  }
  const p = s.prepared || {};
  const ready = !!p.ready;
  return {
    phase: ready ? "done" : "",
    detail: p.fingerprintMatch ? _t("指纹匹配") : _t("尚未就绪（指纹未匹配）")
  };
}

function tfStepView(i, status) {
  const auto = tfStepAuto(i, status);
  const ev = tfStepEvents[i];
  if (ev) {
    if (ev.phase === "error") return { state: "error", detail: ev.detail || auto.detail };
    if (ev.phase === "start" || ev.phase === "run") {
      let d = ev.detail || _t("进行中...");
      if (ev.percent !== undefined && ev.percent !== null) d += " · " + ev.percent + "%";
      return { state: "run", detail: d };
    }
    if (ev.phase === "done" || ev.phase === "skip") return { state: ev.phase, detail: ev.detail || auto.detail };
  }
  if (!status) return { state: "", detail: _t("等待状态...") };
  return { state: auto.phase, detail: auto.detail };
}

function tfStepHint(i, status) {
  const s = status || {};
  if (i === 1) {
    const im = s.image || {};
    if (!im.local) return _t("请先在本机执行 scripts/docker/dsv41-tensorfold/build-image.sh 构建镜像");
    return _t("请在准备弹窗执行一键准备同步镜像到 worker");
  }
  if (i === 2) {
    const w = s.weights || {};
    if (!w.localReady) return _t("请用卡片「下载」按钮下载主权重");
    return _t("请在准备弹窗执行一键准备同步主权重到 worker");
  }
  if (i === 3) return _t("请在准备弹窗执行一键准备（下载并打包 Engram）");
  if (i === 4) return _t("请在准备弹窗执行一键准备（生成运行时资产）");
  return _t("请在准备弹窗执行一键准备 / 重新准备");
}

// 启动前检查：检测全部准备逻辑是否已走完，返回未完成项（空数组 = 可以启动）
function tfCollectStartBlockers(status) {
  const blockers = [];
  if (!status) return blockers;
  const nodes = status.nodes || {};
  if (!nodes.configured) {
    blockers.push(_t("节点：未配置 2 台节点") + " · " + _t("请在设置页「DGX直连配置」填写 head 与 worker"));
  } else if (!nodes.workerOk) {
    blockers.push(_t("节点：worker SSH 不可达") + " · " + _t("请检查节点 IP / SSH 密钥或密码"));
  }
  const link = status.link || {};
  if (nodes.configured && nodes.workerOk && !link.ok) {
    blockers.push(_t("链路：双机直连不可用") + (link.detail ? " · " + link.detail : ""));
  }
  const steps = [
    { i: 1, ok: !!(status.image && status.image.local && status.image.worker) },
    { i: 2, ok: !!(status.weights && status.weights.localReady && status.weights.workerReady) },
    { i: 3, ok: !!(status.engram && status.engram.srcReady && status.engram.packedR0 && status.engram.packedR1) },
    { i: 4, ok: !!(status.assets && status.assets.ready) },
    { i: 5, ok: !!(status.prepared && status.prepared.ready) }
  ];
  const labels = ["① 镜像", "② 主权重", "③ Engram", "④ 资产", "⑤ 就绪"];
  steps.forEach(function(step) {
    if (step.ok) return;
    const auto = tfStepAuto(step.i, status);
    const detail = (auto && auto.detail) || _t("未就绪");
    const hint = tfStepHint(step.i, status);
    blockers.push(_t(labels[step.i - 1]) + "：" + detail + (hint ? " · " + hint : ""));
  });
  return blockers;
}

function showTensorfoldBlockedDialog(modelId, blockers) {
  const modal = document.getElementById("tf-blocked-modal");
  const list = document.getElementById("tf-blocked-list");
  if (!modal || !list) return;
  tfBlockedModelId = modelId;
  list.innerHTML = "";
  (blockers || []).forEach(function(text) {
    const li = document.createElement("li");
    li.textContent = text;
    list.appendChild(li);
  });
  modal.style.display = "flex";
}

function closeTensorfoldBlockedDialog() {
  const modal = document.getElementById("tf-blocked-modal");
  if (modal) modal.style.display = "none";
  tfBlockedModelId = null;
}

function renderTensorfoldModal() {
  if (!tfModalModelId) return;
  const modal = document.getElementById("tf-modal");
  if (!modal) return;
  const modelId = tfModalModelId;
  const status = tfStatusOf(modelId);
  const model = tfFindModel(modelId);
  const setText = function(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  setText("tf-modal-title", _t("双机准备") + " · " + modelId);
  if (status) {
    const nodes = status.nodes || {};
    setText("tf-node-status", _t("节点：") + (nodes.configured ? (nodes.workerOk ? _t("worker SSH 可达") : _t("worker SSH 不可达")) : _t("未配置 2 台节点")));
    const link = status.link || {};
    let linkText = _t("链路：");
    if (!link.ok) {
      linkText += _t("不可用") + (link.detail ? " — " + link.detail : "");
    } else {
      const rails = (link.headRails || []).length;
      linkText += rails > 1 ? _t("双轨") + "（" + rails + _t(" 轨）") : _t("单轨") + "（1" + _t(" 轨）");
      if (link.headDev || link.workerDev) linkText += " · " + (link.headDev || "—") + " ↔ " + (link.workerDev || "—");
      if (link.detail) linkText += " · " + link.detail;
    }
    setText("tf-link-status", linkText);
    const mem = status.memory || {};
    setText("tf-memory-status", _t("内存：") + "head " + Number(mem.headAvailGib || 0).toFixed(1) + " GiB / worker " + Number(mem.workerAvailGib || 0).toFixed(1) + " GiB");
    const disk = status.disk || {};
    setText("tf-disk-status", _t("磁盘：") + "head " + Number(disk.headFreeGib || 0).toFixed(0) + " GiB / worker " + Number(disk.workerFreeGib || 0).toFixed(0) + " GiB");
  } else {
    setText("tf-node-status", _t("节点：—"));
    setText("tf-link-status", _t("链路：—"));
    setText("tf-memory-status", _t("内存：—"));
    setText("tf-disk-status", _t("磁盘：—"));
  }
  setText("tf-api-url", tfApiBase(modelId));
  setText("tf-params-line", model && model.vllm_env && model.vllm_env.length ? model.vllm_env.join(" · ") : "—");
  for (let i = 1; i <= 5; i++) {
    const view = tfStepView(i, status);
    const li = document.getElementById("tf-step-" + i);
    if (li) {
      li.className = "tf-step" + (view.state ? " tf-" + view.state : "");
      const ico = li.querySelector(".tf-step-ico");
      if (ico) ico.textContent = view.state === "done" ? "✓" : view.state === "skip" ? "–" : view.state === "run" ? "…" : view.state === "error" ? "✗" : "○";
    }
    setText("tf-step-" + i + "-detail", view.detail);
  }
  const tailEl = document.getElementById("tf-progress-line");
  if (tailEl) {
    const tail = [tfProgressText, tfLastLog].filter(function(x) { return !!x; }).join("\n");
    tailEl.textContent = tail || (tfPrepareBusy ? _t("准备中...") : "—");
    tailEl.scrollTop = tailEl.scrollHeight;
  }
  const runningThis = !!(status && status.running) || S().runningModelId === modelId;
  const anyRunning = !!S().runningModelId || runningThis;
  const prepBtn = document.getElementById("tf-prepare-btn");
  if (prepBtn) {
    prepBtn.disabled = tfPrepareBusy || anyRunning;
    prepBtn.textContent = tfPrepareBusy ? _t("准备中...") : ((status && status.prepared && status.prepared.ready) ? _t("重新准备") : _t("一键准备"));
  }
  const conflictBox = document.getElementById("tf-conflict-box");
  if (conflictBox) {
    const other = S().runningModelId && S().runningModelId !== modelId;
    conflictBox.style.display = other ? "block" : "none";
    if (other) setText("tf-conflict-msg", _t("当前已有模型运行：") + S().runningModelId + _t("，请先停止后再准备（准备与启动/下载互斥）。"));
  }
}

function openTensorfoldModal(modelId) {
  if (tfModalModelId !== modelId) {
    if (!tfPrepareBusy) {
      tfStepEvents = {};
      tfProgressText = "";
      tfLastLog = "";
    }
    tfModalModelId = modelId;
  }
  if (!tfModelLogUnsub && typeof window.__adm_listen_isolated === "function") {
    tfModelLogUnsub = window.__adm_listen_isolated("model-log", function(ev) {
      const p = (ev && ev.payload) || {};
      if (tfModalModelId && p.model_id === tfModalModelId) {
        tfLastLog = String(p.line || "");
        renderTensorfoldModal();
      }
    });
  }
  const modal = document.getElementById("tf-modal");
  if (modal) modal.style.display = "flex";
  renderTensorfoldModal();
  refreshTensorfoldStatus(modelId).then(function() {
    if (tfModalModelId === modelId) {
      renderTensorfoldModal();
      renderModelTable();
    }
  });
}

function closeTensorfoldModal() {
  const modal = document.getElementById("tf-modal");
  if (modal) modal.style.display = "none";
  tfModalModelId = null;
  if (tfModelLogUnsub) {
    try { tfModelLogUnsub(); } catch (_) {}
    tfModelLogUnsub = null;
  }
}

async function handleTensorfoldPrepare() {
  if (tfPrepareBusy || !tfModalModelId) return;
  const modelId = tfModalModelId;
  if (S().runningModelId) {
    showToast(_t("请先停止当前模型再准备"));
    return;
  }
  tfPrepareBusy = true;
  tfStepEvents = {};
  tfLastLog = "";
  tfProgressText = _t("开始预检...");
  renderTensorfoldModal();
  renderModelTable();
  try {
    await invoke()("tensorfold_prepare", { modelId: modelId });
    tfProgressText = _t("准备完成");
  } catch (e) {
    tfProgressText = _t("准备失败: ") + e;
    showToast(_t("准备失败: ") + e);
  } finally {
    tfPrepareBusy = false;
    await refreshTensorfoldStatus(modelId);
    if (tfModalModelId === modelId) renderTensorfoldModal();
    renderModelTable();
  }
}

async function handleTfStopOther() {
  const btn = document.getElementById("tf-stop-other-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = _t("停止中...");
  }
  try {
    await invoke()("stop_model");
    S().runningModelId = null;
    S().runningModelPort = null;
    if (tfModalModelId) await refreshTensorfoldStatus(tfModalModelId);
    renderTensorfoldModal();
    renderModelTable();
  } catch (e) {
    showToast(_t("停止失败: ") + e);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = _t("停止当前模型");
    }
  }
}

function handleTfCopyApi() {
  if (!tfModalModelId) return;
  const url = tfApiBase(tfModalModelId);
  const done = function() { showToast(_t("已复制 API 地址")); };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(url).then(done).catch(function() { showToast(url); });
  } else {
    showToast(url);
  }
}

async function handleTauriEvent(type, payload) {
  // 状态已在 index.html 全局监听中更新，这里只做 DOM 更新
  const st = S();
  const { model_id, progress, error, port } = payload || {};

  switch (type) {
    case "download-progress": {
      const btn = document.querySelector('[data-model-id="' + model_id + '"]');
      if (btn && btn.classList.contains("btn-cancel-download")) {
        const speedText = payload && payload.speed ? " · " + formatSpeed(payload.speed) : "";
        btn.textContent = _t("停止下载") + " " + progress + "%" + speedText;
      }
      updateProgressBar(model_id, progress);
      if (tfModalModelId && model_id === tfModalModelId) {
        tfProgressText = _t("下载") + " " + progress + "%" + ((payload && payload.speed) ? " · " + formatSpeed(payload.speed) : "");
        renderTensorfoldModal();
      }
      break;
    }
    case "download-cancelled": {
      // 重新扫描 .part 大小 → 按钮显示「继续下载」，保留断点
      try {
        const parts = await invoke()("scan_part_files");
        st.partFiles = {};
        for (const p of parts) st.partFiles[p.model_id] = p.existing_size;
      } catch (_) {}
      renderModelTable();
      showToast(_t("已停止下载"));
      {
        const m = tfFindModel(model_id);
        if (m && String(m.engine || "").toLowerCase() === "tensorfold") {
          await refreshTensorfoldStatus(model_id);
          if (tfModalModelId === model_id) renderTensorfoldModal();
        }
      }
      break;
    }
    case "download-complete": {
      if (payload && payload.type === "image-pull-failed") {
        // error 优先（含缺配置/解析失败等具体原因），无 error 时回退镜像名
        const reason = payload.error || payload.image || "";
        showToast(_t("镜像拉取失败：") + reason + _t("；请检查网络或手动 docker pull，启动前需先补拉镜像"), true);
      }
      renderModelTable();
      if (model_id) {
        const m = tfFindModel(model_id);
        if (m && String(m.engine || "").toLowerCase() === "tensorfold") {
          await refreshTensorfoldStatus(model_id);
          if (tfModalModelId === model_id) renderTensorfoldModal();
          renderModelTable();
        }
      }
      break;
    }
    case "download-error": {
      showToast(_t("下载失败 [") + model_id + _t("]: ") + error);
      renderModelTable();
      break;
    }
    case "image-push-progress": {
      if (tfModalModelId) {
        tfProgressText = _t("镜像同步") + " " + (payload.phase || "") + " " + (payload.percent || 0) + "%" + (payload.detail ? " · " + payload.detail : "");
        renderTensorfoldModal();
      }
      break;
    }
    case "model-sync-progress": {
      if (tfModalModelId) {
        tfProgressText = _t("模型同步") + " " + (payload.phase || "") + " " + (payload.percent || 0) + "%" + (payload.detail ? " · " + payload.detail : "");
        renderTensorfoldModal();
      }
      break;
    }
    case "tensorfold-prepare": {
      const stepNo = Number(payload.step);
      const phase = String(payload.phase || "");
      const detail = String(payload.detail || "");
      if (model_id) {
        if (!st.tensorfoldPrepare) st.tensorfoldPrepare = {};
        st.tensorfoldPrepare[model_id] = { step: stepNo, phase: phase, detail: detail, percent: payload.percent };
      }
      if (tfModalModelId && model_id === tfModalModelId) {
        if (stepNo >= 1 && stepNo <= 5) {
          tfStepEvents[stepNo] = { phase: phase, detail: detail, percent: payload.percent };
        }
        if (detail) {
          tfProgressText = detail + (payload.percent !== undefined && payload.percent !== null ? " · " + payload.percent + "%" : "");
        }
        if (phase === "error" && detail) showToast(_t("准备失败: ") + detail);
        renderTensorfoldModal();
      }
      break;
    }
    case "model-pull-progress": {
      const startBtn = document.getElementById("start-" + model_id);
      if (startBtn) {
        const prev = parseInt(startBtn.dataset.pullPct || "-1", 10);
        if (prev >= 0 && progress < prev) {
          startBtn.textContent = _t("切换镜像源重试中...");
        } else if (progress >= 99 && progress < 100) {
          // 最后一层下载完后的 digest 校验/解压阶段无进度输出，给出说明避免误认为卡死
          startBtn.textContent = _t("拉取镜像 ") + progress + "%" + _t("（校验/解压中...）");
        } else {
          startBtn.textContent = _t("拉取镜像 ") + progress + "%";
        }
        // 拉取中禁点（覆盖「下载完成后自动拉镜」阶段：按钮还未被启动流程声明为拉取中）
        startBtn.disabled = true;
        startBtn.dataset.pullPct = progress;
      }
      updateProgressBar(model_id, progress);
      break;
    }
    case "model-started":
    case "model-stopped": {
      if (model_id) {
        const m = tfFindModel(model_id);
        if (m && String(m.engine || "").toLowerCase() === "tensorfold") {
          await refreshTensorfoldStatus(model_id);
        }
      }
      renderModelTable();
      renderTensorfoldModal();
      break;
    }
    case "model-error": {
      showToast(_t("模型错误 [") + model_id + _t("]: ") + error);
      renderModelTable();
      break;
    }
  }
}

async function init() {
  console.log("[model_list] init() 开始");
  const st = S();
  // 基本容器兜底（全局状态未初始化完时 renderModelTable 会直接读这些字段）
  st.localModels = st.localModels || [];
  st.partFiles = st.partFiles || {};
  st.downloadingModels = st.downloadingModels || {};
  st.modelList = st.modelList || [];
  if (!st.tensorfoldStatus) st.tensorfoldStatus = {};

  // 切页回来/已有缓存清单时立即渲染，不等任何 RPC
  if (st.modelList.length > 0) {
    renderModelTable();
  }

  // 系统信息不参与模型卡片渲染，放后台（全局 index.html init 也会并行拉取）
  if (!st.systemInfo) {
    (async function() {
      try {
        const si = await invoke()("get_system_info");
        st.systemInfo = si;
        try {
          const hw = await invoke()("get_hardware_info");
          if (hw && hw.gpu && hw.gpu.vramMb) {
            st.systemInfo.total_vram = hw.gpu.vramMb * 1024 * 1024;
            st.systemInfo.has_gpu = true;
          }
          if (hw && hw.ram && hw.ram.sizeMb) {
            st.systemInfo.total_ram = hw.ram.sizeMb * 1024 * 1024;
          }
        } catch (_) {}
      } catch (e) {
        console.error("获取系统信息失败:", e);
      }
    })();
  }

  // 互不依赖的接口并发：避免串行等待（尤其 fetch_model_list 走远程 HTTP）
  const [localR, partsR, dlR, statusR, listR] = await Promise.allSettled([
    invoke()("scan_local_models"),
    invoke()("scan_part_files"),
    invoke()("get_downloading_models"),
    invoke()("get_model_status"),
    invoke()("fetch_model_list")
  ]);

  if (localR.status === "fulfilled") {
    st.localModels = localR.value;
  } else {
    console.error("扫描本地模型失败:", localR.reason);
  }

  if (partsR.status === "fulfilled") {
    st.partFiles = {};
    for (const p of partsR.value) st.partFiles[p.model_id] = p.existing_size;
  } else {
    console.error("扫描未完成下载失败:", partsR.reason);
  }

  // 重新从后端同步下载状态（切页回来时恢复正在下载/已完成的进度）
  if (dlR.status === "fulfilled") {
    st.downloadingModels = dlR.value;
  } else {
    st.downloadingModels = {};
    console.error("获取正在下载的模型失败:", dlR.reason);
  }

  if (statusR.status === "fulfilled") {
    if (statusR.value && statusR.value.running) {
      st.runningModelId = statusR.value.model_id;
      st.runningModelPort = statusR.value.port;
    }
  } else {
    console.error("获取模型状态失败:", statusR.reason);
  }

  if (listR.status === "fulfilled") {
    st.modelList = listR.value;
  } else {
    // 失败时保留既有 modelList（若有），尤其切页返回已有缓存
    showToast(_t("获取模型列表失败: ") + listR.reason);
  }

  await populateDeviceFilter();
  renderModelTable();
  console.log("[model_list] init() 首屏渲染完成, 模型数量:", st.modelList.length);

  // TensorFold 状态需要 SSH 探测 worker / 链路，耗时数秒：首屏卡片渲染后再后台刷新，不阻塞列表
  const tfModels = st.modelList.filter(function(m) {
    return String(m.engine || "").toLowerCase() === "tensorfold";
  });
  if (tfModels.length) {
    Promise.all(tfModels.map(function(m) { return refreshTensorfoldStatus(m.model_id); }))
      .then(function() {
        renderModelTable();
        if (tfModalModelId) renderTensorfoldModal();
        console.log("[model_list] TensorFold 状态后台刷新完成");
      })
      .catch(function(e) {
        console.warn("[model_list] TensorFold 状态后台刷新失败:", e);
      });
  }
}

/* setupListeners removed — events handled globally in index.html */

export default {
  template,
  handleTauriEvent: handleTauriEvent,
  mount(root) {
    console.log("[model_list] mount()");
    root.innerHTML = template;
  if (!S().currentDeviceFilter) S().currentDeviceFilter = "all";
  S().startingModelId = S().startingModelId || null;
  S().tensorfoldStatus = S().tensorfoldStatus || {};
  startBusy = false;

    // 禁用页面右键（屏蔽浏览器默认菜单，删除弹窗在根容器内一并覆盖）
    var listRoot = document.getElementById("model-list-root");
    if (listRoot) listRoot.addEventListener("contextmenu", function(e) { e.preventDefault(); });

    // TensorFold 准备弹窗事件绑定
    var tfModalEl = document.getElementById("tf-modal");
    if (tfModalEl) {
      var tfCloseBtn = document.getElementById("tf-modal-close");
      if (tfCloseBtn) tfCloseBtn.addEventListener("click", closeTensorfoldModal);
      tfModalEl.addEventListener("click", function(e) { if (e.target === tfModalEl) closeTensorfoldModal(); });
      var tfPrepBtn = document.getElementById("tf-prepare-btn");
      if (tfPrepBtn) tfPrepBtn.addEventListener("click", handleTensorfoldPrepare);
      var tfCopyBtn = document.getElementById("tf-copy-api-btn");
      if (tfCopyBtn) tfCopyBtn.addEventListener("click", handleTfCopyApi);
      var tfGotoBtn = document.getElementById("tf-goto-test-btn");
      if (tfGotoBtn) tfGotoBtn.addEventListener("click", function() { location.hash = "#/test"; });
      var tfStopBtn = document.getElementById("tf-stop-other-btn");
      if (tfStopBtn) tfStopBtn.addEventListener("click", handleTfStopOther);
    }

    // TensorFold 启动前检查未通过提示弹窗
    var tfBlockedModalEl = document.getElementById("tf-blocked-modal");
    if (tfBlockedModalEl) {
      var tfBlockedCloseX = document.getElementById("tf-blocked-close-x");
      if (tfBlockedCloseX) tfBlockedCloseX.addEventListener("click", closeTensorfoldBlockedDialog);
      var tfBlockedCloseBtn = document.getElementById("tf-blocked-close-btn");
      if (tfBlockedCloseBtn) tfBlockedCloseBtn.addEventListener("click", closeTensorfoldBlockedDialog);
      tfBlockedModalEl.addEventListener("click", function(e) { if (e.target === tfBlockedModalEl) closeTensorfoldBlockedDialog(); });
      var tfBlockedOpenBtn = document.getElementById("tf-blocked-open-btn");
      if (tfBlockedOpenBtn) tfBlockedOpenBtn.addEventListener("click", function() {
        var mid = tfBlockedModelId;
        closeTensorfoldBlockedDialog();
        if (mid) openTensorfoldModal(mid);
      });
    }

    init();

    document.getElementById("delete-modal-cancel").addEventListener("click", hideDeleteConfirm);
    document.getElementById("delete-modal-confirm").addEventListener("click", async function() {
      const modal = document.getElementById("delete-modal");
      const modelId = modal.dataset.modelId;
      hideDeleteConfirm();
      if (modelId) await handleDelete(modelId);
    });
    document.getElementById("delete-modal").addEventListener("click", function(e) {
      if (e.target === this) hideDeleteConfirm();
    });
  },
  unmount() {
    console.log("[model_list] unmount()");
    closeTensorfoldModal();
    closeTensorfoldBlockedDialog();
  }
};
