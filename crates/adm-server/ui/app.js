const $ = (id) => document.getElementById(id);

const ui = {
  messages: $("messages"),
  empty: $("empty"),
  prompt: $("prompt"),
  send: $("send"),
  stop: $("stop"),
  modelName: $("model-name"),
  modelStatus: $("model-status"),
  topStatus: $("top-status"),
  title: $("chat-title"),
  reasoningEffort: $("reasoning-effort"),
  error: $("error"),
  errorText: $("error-text"),
  retry: $("retry"),
  newChat: $("new-chat"),
};

const state = {
  models: [],
  messages: [],
  busy: false,
  controller: null,
  chatSeq: 0,
};

function setModelStatus(kind, text) {
  ui.modelStatus.className = `status ${kind}`;
  ui.modelStatus.replaceChildren();
  const dot = document.createElement("span");
  dot.className = "dot";
  ui.modelStatus.append(dot, document.createTextNode(text));
}

function showError(message) {
  ui.errorText.textContent = message;
  ui.error.hidden = false;
}

function clearError() {
  ui.error.hidden = true;
  ui.errorText.textContent = "";
}

async function responseError(res) {
  const raw = await res.text().catch(() => "");
  try {
    const body = JSON.parse(raw);
    return new Error(body?.error?.message || raw || `HTTP ${res.status}`);
  } catch {
    return new Error(raw || `HTTP ${res.status}`);
  }
}

async function fetchJsonWithTimeout(url, init = {}, ms = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    if (!res.ok) throw await responseError(res);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function loadModels() {
  clearError();
  setModelStatus("", "连接中…");
  ui.modelName.textContent = "加载中…";
  try {
    const body = await fetchJsonWithTimeout("./v1/models", { cache: "no-store" });
    state.models = (body?.data || []).map((item) => item.id).filter(Boolean);
    if (!state.models.length) throw new Error("模型列表为空，请确认模型已启动");
    ui.modelName.textContent = state.models[0];
    setModelStatus("ok", `${state.models.length} 个模型可用`);
    ui.send.disabled = state.busy;
  } catch (error) {
    state.models = [];
    ui.modelName.textContent = "无可用模型";
    setModelStatus("err", "连接失败");
    ui.send.disabled = true;
    const message = error.name === "AbortError" ? "模型连接超时（8 秒）" : error.message;
    showError(`模型连接失败：${message}`);
  }
}

function createMessage(role) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "你" : "AI";

  const body = document.createElement("div");
  body.className = "message-body";
  const label = document.createElement("div");
  label.className = "role";
  label.textContent = role === "user" ? "你" : "助手";
  const content = document.createElement("div");
  content.className = "content";
  body.append(label, content);

  let reasoning = null;
  let reasoningText = null;
  let stats = null;
  if (role === "assistant") {
    reasoning = document.createElement("details");
    reasoning.className = "reasoning";
    reasoning.hidden = true;
    const summary = document.createElement("summary");
    summary.textContent = "思考过程";
    reasoningText = document.createElement("pre");
    reasoning.append(summary, reasoningText);
    stats = document.createElement("div");
    stats.className = "stats";
    body.append(reasoning, stats);
  }

  article.append(avatar, body);
  ui.messages.append(article);
  ui.empty.hidden = true;
  return { article, content, reasoning, reasoningText, stats };
}

function scrollToBottom() {
  ui.messages.scrollTop = ui.messages.scrollHeight;
}

function formatRate(value) {
  return value == null ? "—" : `${value.toFixed(1)} tok/s`;
}

function addStat(parent, className, label, value) {
  const chip = document.createElement("span");
  chip.className = `stat ${className}`;
  const strong = document.createElement("strong");
  strong.textContent = value;
  chip.append(strong, document.createTextNode(` ${label}`));
  parent.append(chip);
}

function renderStats(parent, values) {
  parent.replaceChildren();
  const estimate = values.estimated ? "~" : "";
  addStat(parent, "prefill", "Prefill", `${estimate}${formatRate(values.prefill)}`);
  addStat(parent, "decode", "Decode", `${estimate}${formatRate(values.decode)}`);
  addStat(parent, "", "Tokens", `${values.promptTokens} / ${values.completionTokens}`);
  addStat(parent, "", "耗时", `${estimate}${(values.totalMs / 1000).toFixed(2)}s`);
}

function updateBusy(busy) {
  state.busy = busy;
  ui.send.disabled = busy || !state.models.length;
  ui.stop.hidden = !busy;
  ui.reasoningEffort.disabled = busy;
  ui.topStatus.textContent = busy ? "生成中…" : "";
}

function resetChat() {
  state.chatSeq += 1;
  state.controller?.abort();
  state.controller = null;
  updateBusy(false);
  state.messages = [];
  ui.messages.replaceChildren(ui.empty);
  ui.empty.hidden = false;
  ui.title.textContent = "新对话";
  clearError();
  ui.prompt.value = "";
  resizePrompt();
  ui.prompt.focus();
}

function resizePrompt() {
  ui.prompt.style.height = "auto";
  ui.prompt.style.height = `${Math.min(ui.prompt.scrollHeight, 180)}px`;
}

function popRecord() {
  const lf = buffer.indexOf("\n\n");
  const crlf = buffer.indexOf("\r\n\r\n");
  let end = -1;
  if (lf >= 0 && (crlf < 0 || lf < crlf)) end = lf + 2;
  else if (crlf >= 0) end = crlf + 4;
  if (end < 0) return null;
  const record = buffer.slice(0, end);
  buffer = buffer.slice(end);
  return record;
}

let buffer = "";

async function streamChat(res, handle, startedAt) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let assistantText = "";
  let reasoningText = "";
  let usage = null;
  let serverTimings = null;
  let firstAt = null;
  let lastAt = null;
  let chunks = 0;
  let done = false;
  let lastStatsAt = 0;
  buffer = "";

  const renderLiveStats = () => {
    if (firstAt == null) return;
    const now = performance.now();
    if (now - lastStatsAt < 100) return;
    lastStatsAt = now;
    const timings = serverTimings || {};
    const promptTokens = timings.prompt_n ?? usage?.prompt_tokens ?? 0;
    const completionTokens = timings.predicted_n ?? usage?.completion_tokens ?? chunks;
    const promptMs = timings.prompt_ms ?? (firstAt - startedAt);
    const decodeMs = timings.predicted_ms ?? (now - firstAt);
    const prefill = promptTokens > 0 && promptMs > 0 ? promptTokens / (promptMs / 1000) : null;
    const decode = completionTokens > 1 && decodeMs > 0 ? completionTokens / (decodeMs / 1000) : null;
    renderStats(handle.stats, {
      prefill,
      decode,
      promptTokens,
      completionTokens,
      totalMs: Math.max(now - startedAt, promptMs + decodeMs),
      estimated: !serverTimings,
    });
  };

  const consume = (record) => {
    const data = record
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return;
    if (data.trim() === "[DONE]") {
      done = true;
      return;
    }
    let payload;
    try {
      payload = JSON.parse(data);
    } catch {
      return;
    }
    if (payload?.error) {
      throw new Error(payload.error.message || payload.error.code || "模型返回错误");
    }
    if (payload?.usage) usage = payload.usage;
    if (payload?.timings) serverTimings = payload.timings;
    const delta = payload?.choices?.[0]?.delta || {};
    const content = typeof delta.content === "string" ? delta.content : "";
    const reasoning = typeof delta.reasoning === "string"
      ? delta.reasoning
      : (typeof delta.reasoning_content === "string" ? delta.reasoning_content : "");
    if (content || reasoning) {
      if (firstAt == null) firstAt = performance.now();
      lastAt = performance.now();
      chunks += 1;
      assistantText += content;
      reasoningText += reasoning;
      handle.content.textContent = assistantText || "正在思考…";
      handle.content.classList.toggle("placeholder", !assistantText);
      if (reasoningText) {
        const wasHidden = handle.reasoning.hidden;
        handle.reasoning.hidden = false;
        if (wasHidden) handle.reasoning.open = true;
        handle.reasoningText.textContent = reasoningText;
      }
      renderLiveStats();
      scrollToBottom();
    }
  };

  while (!done) {
    const { value, done: streamDone } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    let record;
    while ((record = popRecord())) consume(record);
    if (streamDone) break;
  }
  buffer += decoder.decode();
  const tail = buffer.trim();
  if (tail) consume(tail);

  const endedAt = performance.now();
  const timings = serverTimings || {};
  const promptTokens = timings.prompt_n ?? usage?.prompt_tokens ?? 0;
  const completionTokens = timings.predicted_n ?? usage?.completion_tokens ?? chunks;
  const promptMs = timings.prompt_ms ?? (firstAt == null ? 0 : firstAt - startedAt);
  const decodeMs = timings.predicted_ms ?? (firstAt == null ? 0 : endedAt - firstAt);
  const prefill = promptTokens > 0 && promptMs > 0 ? promptTokens / (promptMs / 1000) : null;
  const decode = completionTokens > 0 && decodeMs > 0 ? completionTokens / (decodeMs / 1000) : null;
  renderStats(handle.stats, {
    prefill,
    decode,
    promptTokens,
    completionTokens,
    totalMs: promptMs + decodeMs,
    estimated: !serverTimings,
  });
  handle.content.classList.remove("placeholder");
  if (!assistantText && reasoningText) handle.content.textContent = "（仅返回思考过程，无正文）";
  else if (!assistantText && !reasoningText) handle.content.textContent = "（空响应）";
  return assistantText;
}

async function sendMessage() {
  const text = ui.prompt.value.trim();
  if (!text || state.busy || !state.models.length) return;
  clearError();
  const model = state.models[0];

  state.messages.push({ role: "user", content: text });
  const user = createMessage("user");
  user.content.textContent = text;
  const assistant = createMessage("assistant");
  assistant.content.textContent = "生成中…";
  assistant.content.classList.add("placeholder");
  ui.prompt.value = "";
  resizePrompt();
  scrollToBottom();

  const controller = new AbortController();
  const chatSeq = state.chatSeq;
  state.controller = controller;
  updateBusy(true);
  const startedAt = performance.now();
  try {
    const res = await fetch("./v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model,
        messages: state.messages.map(({ role, content }) => ({ role, content })),
        stream: true,
        temperature: 0,
        chat_template_kwargs: { reasoning_effort: ui.reasoningEffort.value },
      }),
      signal: controller.signal,
    });
    if (!res.ok) throw await responseError(res);
    const contentType = res.headers.get("content-type") || "";
    let answer = "";
    if (contentType.includes("text/event-stream") && res.body) {
      answer = await streamChat(res, assistant, startedAt);
    } else {
      const body = await res.json();
      answer = body?.choices?.[0]?.message?.content || "";
      assistant.content.textContent = answer || "（空响应）";
      const usage = body?.usage || {};
      renderStats(assistant.stats, {
        prefill: null,
        decode: null,
        promptTokens: usage.prompt_tokens || 0,
        completionTokens: usage.completion_tokens || 0,
        totalMs: performance.now() - startedAt,
        estimated: true,
      });
    }
    state.messages.push({ role: "assistant", content: answer });
  } catch (error) {
    if (chatSeq !== state.chatSeq) return;
    if (error.name === "AbortError") {
      assistant.content.textContent += "\n\n[已停止]";
      state.messages.push({ role: "assistant", content: assistant.content.textContent.replace("\n\n[已停止]", "") });
    } else {
      assistant.article.classList.add("error");
      assistant.content.textContent = `请求失败：${error.message}`;
    }
  } finally {
    if (chatSeq !== state.chatSeq) return;
    state.controller = null;
    updateBusy(false);
    scrollToBottom();
    ui.prompt.focus();
  }
}

ui.newChat.addEventListener("click", resetChat);
ui.retry.addEventListener("click", () => {
  if (!state.models.length) loadModels();
  else ui.prompt.focus();
});
ui.send.addEventListener("click", (event) => {
  event.preventDefault();
  sendMessage();
});
ui.stop.addEventListener("click", () => state.controller?.abort());
ui.prompt.addEventListener("input", resizePrompt);
ui.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendMessage();
  }
});

updateBusy(false);
loadModels();
