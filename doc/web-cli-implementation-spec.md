# ADM-BE 实施规格：桌面 GUI → 无 GUI 二进制 + Web 控制台

> **本文档是唯一施工依据**，取代 `doc/web-cli-refactor-plan.md`（已删除）。
> 面向执行者（AI Agent / 工程师）：按 §9 的任务编号顺序执行，每个任务都有明确的涉及文件与完成判据，**不得跳步、不得自行发明契约**。
> 状态：设计已定稿（§1 全部决策已锁），代码尚未改动。

---

## 0. 一句话目标

把 Tauri 桌面应用改造成**单二进制 `adm`**：无窗口、无 WebView、无系统托盘；进程内跑一个 axum HTTP 服务，浏览器访问 `http://<host>:7788` 即得完整功能；CLI 子命令覆盖运维动作；前端仍是原生 HTML/CSS/JS ESM（无框架、无打包器）。

---

## 1. 已锁定的 5 项决策（不再讨论）

| # | 决策 | 结论与理由 |
|---|---|---|
| D1 | 传输层 | **RPC + SSE**。`POST /api/rpc/<cmd>` 把 38 个命令 1:1 机械迁移（当前 40 个：新增 TensorFold 2 个，见 §6.2），前端 4 个视图（3.8k 行）零改动；事件用 SSE，浏览器原生 `EventSource` 自带重连，比 WebSocket 少一半代码。 |
| D2 | 工程结构 | **三 crate workspace**：`adm-core`（业务）/ `adm-server`（HTTP）/ `adm-cli`（bin）。依赖方向单向 `cli → server → core`；core 不依赖 axum 与 clap，保证 CLI 能直接复用业务函数。 |
| D3 | 监听与鉴权 | **默认 `0.0.0.0:7788`**；token 默认强制（首启自动生成），登录页粘贴一次换 HttpOnly cookie；`--host 127.0.0.1` 与 `--no-auth` 是显式退出口。 |
| D4 | WebUI / 测试页地址 | **前端用 `location.hostname` 拼接**，不做同源反向代理。理由：`test.js` 只用 `iframe.src` 与 `load` 事件，从不访问 `contentWindow`，跨源 iframe 完全可用；而 ComfyUI / vLLM 内置 UI 大量使用绝对路径与 WebSocket，塞进 `/comfy/` 子路径必坏。前置条件：测试页服务改绑 `0.0.0.0`，模型服务本来就绑 `0.0.0.0`。 |
| D5 | 桌面版去留 | **P5 后删除全部 Tauri 代码**（`src-tauri/` 残留文件、`tauri.conf.json`、`capabilities/`、`build.rs`）。过渡期靠 `main` 分支保留桌面版做 A/B 回归，不维护双份实现。 |

---

## 2. 硬性不变量（违反即返工）

1. **数据目录不变**：Linux `~/.local/share/com.adm.be/`、Windows 可执行文件目录；`config.json`、`models/`、`logs/`、`hfd.sh` 位置全部原样。新增环境变量 `ADM_DATA_DIR` 可覆盖（与 `scripts/docker/` 已有约定一致）。
2. **既有 38 个命令名逐字不变**（Tauri `invoke("download_model")` → RPC `download_model`；`check_update` 已随自动更新检测一起移除）；当前共 40 个（新增 `tensorfold_setup_status` / `tensorfold_prepare`）。
3. **既有 11 个事件名与 payload 结构不变**（§4.4 表格）；新增 `tensorfold-prepare`（当前 12 个）。
4. **视图契约不变**：`export default { template, mount(root, params), unmount(), handleTauriEvent(type, payload) }`。
5. **全局名字不变**：`window.__adm_invoke`、`window.__adm_listen`、`window.__adm_state`、`window.openUrl`、`window.ADM`。
6. **业务逻辑不改**：docker / ssh / 下载 / DGX 部署 / ComfyUI 的函数体原样搬移，只允许改签名（§6.2）与事件出口（§6.3）。
7. **前端零依赖**：不引入框架、打包器、npm 运行时包；`jsconfig.json` + `checkJs` 保留，`pnpm typecheck` 必须通过。
8. **不用 `unwrap()`** 新增（沿用现有 `lock().unwrap_or_else(|e| e.into_inner())` 模式）；不吞错误。

---

## 3. 目标结构

```
Cargo.toml                      # [workspace] members = ["crates/adm-core","crates/adm-server","crates/adm-cli"]
                                # [workspace.package] version = "1.0.7"（与旧 tauri.conf.json 对齐）
crates/adm-core/
  src/lib.rs                    # pub mod app_state; pub mod common; pub mod ctx; pub mod lifecycle; pub mod pages;
  src/ctx.rs                    # Ctx / EventBus / Paths / emit 辅助
  src/app_state.rs              # 原样（AppState 内部结构不改）
  src/lifecycle.rs              # cleanup_processes()（从 src-tauri/src/lib.rs 迁入）
  src/common/{config,error,ssh,ssh_pw,types}.rs
  src/common/utils/{docker_perm,download,log,logger,platform,proxy}.rs
  src/pages/{index,model_list,settings,dgx_deploy,comfyui,tensorfold,test_ui,mod}.rs
crates/adm-server/
  src/lib.rs                    # pub async fn serve(Opts) -> Result<(), AppError>
  src/router.rs                 # 路由装配（顺序见 §4.1）
  src/rpc.rs                    # 40 命令分发表（含 TensorFold 2 个）
  src/events.rs                 # SSE hub + 512 条环形缓冲
  src/auth.rs                   # token / session / 限速 / Host-Origin 校验
  src/static_files.rs           # include_dir! + --web-dir
  src/test_ui.rs                # 原生 ESM 静态页、/v1 流式代理、timings 合成
crates/adm-cli/
  src/main.rs                   # clap 定义
  src/cmd/{serve,status,model,config,logs,doctor,token,service}.rs
  src/discover.rs               # pid/port 发现 → 走 HTTP or 进程内
web/                            # 原 src/ 整体搬移
  index.html  views/*.js  i18n.js  api.js  types.d.ts  model_types.json
scripts/docker/                 # 不动
doc/                            # 文档更新见 §9-P5
```

`crates/adm-server/ui/` 为原生 `index.html` / `style.css` / `app.js`，由 `include_dir!` 内嵌。

### 3.1 依赖清单

| crate | 依赖 |
|---|---|
| adm-core | `serde`、`serde_json`、`reqwest`、`tokio`、`futures-util`、`sysinfo`、`chrono`、`dirs`、`base64`、`russh`、`russh-keys` |
| adm-server | `adm-core`、`axum`、`tower`、`tower-http`(compression)、`tokio`、`include_dir`、`serde`、`serde_json`、`rand` |
| adm-cli | `adm-core`、`adm-server`、`clap`(derive)、`tokio`、`serde_json`、`reqwest` |

删除：`tauri`、`tauri-build`、`tauri-plugin-{opener,dialog,hwinfo,single-instance}`、`windows`、`@tauri-apps/cli`。

---

## 4. HTTP 契约（实现前先读本节，逐字执行）

### 4.1 路由表

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | `web/index.html`（`Cache-Control: no-cache`） |
| GET | `/*.js|*.css|*.json|*.png` | 内嵌静态资源；`ETag` + `no-cache`；gzip |
| GET | `/api/health` | `{version, pid, uptimeSec, running:{modelId,port,engine}}`，**无需鉴权** |
| GET | `/api/session` | 200 `{ok:true,data:{authed:true}}` / 401 |
| POST | `/api/auth/login` | `{token}` → Set-Cookie + `{ok:true}` |
| POST | `/api/auth/logout` | 清 cookie |
| POST | `/api/rpc/:cmd` | 见 §4.2 |
| GET | `/api/events` | SSE，见 §4.3 |
| GET | `/test-ui/*` | 原生 HTML/CSS/ESM 聊天页 + `/v1/*` 代理（同源挂载，见 §6.6） |
| GET | 其他非 `/api`、非 `/test-ui` | 回退 `index.html`（hash 路由） |

> `/test-ui` 使用相对路径请求 `./v1/models`、`./v1/chat/completions`；根路径 `/v1/*` 别名仍保留，兼容绝对路径请求。

### 4.2 RPC 协议

请求：

```
POST /api/rpc/download_model
Content-Type: application/json
Cookie: adm_session=<sid>

{"modelId":"deepseek-v4","modelFiles":["..."],"vllmImage":"ghcr.io/..."}
```

- 参数名 **camelCase**（与现有前端调用一致）；Rust 侧 `#[serde(rename_all = "camelCase")]`。
- 无参命令传 `{}`（服务端必须容忍空 body）。
- 请求体上限 8 MiB（大文件走 URL，不走 body）；`push_image_to_remote` 等不传大字段。

响应（始终 HTTP 200 以外的语义码 + JSON body）：

```json
{"ok":true,"data":<任意>}
{"ok":false,"code":"invalid_input","error":"参数错误: ..."}
```

| code | HTTP | 来源（`AppError`） |
|---|---|---|
| `invalid_input` | 400 | `InvalidInput` / 反序列化失败 |
| `unauthorized` | 401 | 鉴权失败 |
| `not_found` | 404 | `NotFound` / 未知命令 |
| `conflict` | 409 | `Conflict`（如"模型正在启动中"） |
| `cancelled` | 499 | `Cancelled` |
| `not_implemented` | 501 | 迁移期间未接线的命令（仅 P1 阶段存在） |
| `internal` | 500 | `Other` / `Io` / `Config` / `Network` |

- **服务端不设超时**（`download_model` / `start_model` 可能几十分钟）；前端 `fetch` 不设 `AbortSignal`。
- `get_model_status` 返回 `{ running, starting, model_id, pid, port }`：启动流程进行中（`start_in_progress`，含 TensorFold 拉起容器前的校验阶段及发布运行态后的就绪等待阶段）返回 `starting=true`、`running=false`，`model_id` 取运行中/正在启动的模型 ID；就绪并发出 `model-started` 后才 `running=true`。前端 `model_list.js init()` 据此恢复「启动中」按钮/状态块，不得按 `running` 显示「已启动」。
- `start_model` 在服务端独立任务执行（`rpc.rs` `tokio::spawn`），浏览器刷新/断开连接不会丢弃处理器 future 而中止长耗时启动（响应仍等待任务结束返回给在线客户端）。
- 命令必须可重入安全：现有 `start_in_progress`、`pulling_images` 等互斥逻辑保留（HTTP 并发下它们才真正发挥作用）。
- 匹配 `cmd` 用 `match` 精确匹配，未知命令 → 404 `not_found`，**不得**回显可用命令列表之外的内容。

### 4.3 SSE 协议

```
GET /api/events?topics=model-started,model-stopped,download-progress
Accept: text/event-stream
Cookie: adm_session=<sid>
```

```
id: 41
event: download-progress
data: {"modelId":"m","percent":42,"speed":1048576}
```

- `id` 单调递增（进程内从 1 开始）。
- 每 15s 发 `: ping\n\n`。
- 响应头：`Content-Type: text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`；对该路由**禁用压缩**。
- `topics` 缺省 = 除 `model-log` 外全部；要 `model-log` 必须显式列出。
- 环形缓冲 512 条；`Last-Event-ID` 只补发状态类（`model-started`、`model-stopped`、`sudo-permission-fixed`、`image-push-progress` 终态），进度类不补。
- 慢客户端：`broadcast::try_recv` 循环，积压时丢弃旧帧，**绝不阻塞生产者**。
- 写入磁盘优先于 emit（`logger::model_log` 顺序不变）。

### 4.4 事件清单（名字 / payload 逐一保持）

| 事件 | payload 键 |
|---|---|
| `download-progress` | `model_id`、`progress`、`speed`（可选）、`file`/`type`、`eta_secs`（可选，ModelScope 下载路径提供预计剩余秒数） |
| `download-complete` | `model_id`、`type`、`all`（可选） |
| `download-cancelled` | `model_id`、`type` |
| `model-pull-progress` | `model_id`、`image`、`progress` |
| `model-started` | `model_id`、`port` |
| `model-stopped` | `model_id` |
| `image-push-progress` | `ip`、`phase`、`percent`、`detail` |
| `model-sync-progress` | `ip`、`phase`、`percent`、`detail` |
| `dgx-zero-deploy` | `step`、`phase`、`detail` |
| `tensorfold-prepare` | `model_id`、`step`（0..=5 准备步骤；6 启动阶段）、`phase`（start/skip/run/done/error）、`detail`（`run` 时为当前具体动作）、`percent`（可选）、`eta_secs`（可选，预计剩余秒数） |
| `sudo-permission-fixed` | `group`、`verified`、`needLogout` |
| `model-log` | `model_id`、`line`、`source` |

> 前端 `index.html` 目前还监听 `download-error`、`model-error`，后端从未 emit —— 保留监听无害，**不要**新增这两个事件。字段名以本表为准（下载/拉镜用 `progress`，推镜像/同步用 `percent`）。

### 4.5 鉴权协议

- `<data>/token`：32 位 hex，首次 `serve` 自动生成，权限 `0600`；`ADM_TOKEN` 环境变量可覆盖（CI/容器用）。
- 登录：`POST /api/auth/login {"token":"..."}`，常量时间比较；成功 → `Set-Cookie: adm_session=<sid>; HttpOnly; SameSite=Strict; Path=/; Max-Age=604800`；会话 sid 存 `<data>/sessions.json`（数组，含 `expiresAt`），重启后仍有效。
- 登录页：内嵌在 `web/index.html` 的一个遮罩层（不新增 HTML 文件）。`api.js` 启动时：URL 带 `?token=` 则自动登录并 `history.replaceState` 清掉参数；否则 `GET /api/session`，401 显示遮罩。
- 限速：同 IP 连续 5 次失败 → 该 IP 10s 内一律 429。
- Host 校验：不限制 `Host`（任意 IP / 域名，含反代与公网直连）均可访问；DNS rebinding 防护由登录 token + 会话 cookie 的 `SameSite=Strict` 承担。
- `--no-auth`：跳过鉴权，启动横幅打印警告。

### 4.6 静态资源与 dev 模式

- `include_dir!("$CARGO_MANIFEST_DIR/../../web")` 内嵌；`--web-dir <dir>` 存在时改从磁盘读（热更新，开发用）。
- 所有资源 `Cache-Control: no-cache` + `ETag`（不引入构建期 hash，避免缓存与版本错位）。
- MIME 按扩展名白名单（`.html .js .css .json .svg .png .ico .woff2`），未知扩展名 404。

---

## 5. CLI 规格

```
adm-dgxSpark                            # = adm-dgxSpark serve
adm-dgxSpark serve [--host 0.0.0.0] [--port 7788] [--token <t>|--token-file <p>|--no-auth]
                   [--web-dir <dir>] [--open] [--no-auto-permission]
adm-dgxSpark status [--json]
adm-dgxSpark model list [--json] [--device <id>]
adm-dgxSpark model start <model_id> [--device <id>]
adm-dgxSpark model stop
adm-dgxSpark model download <model_id>
adm-dgxSpark model cancel <model_id>
adm-dgxSpark config get <key> | adm-dgxSpark config set <key> <value>
adm-dgxSpark logs [--date YYYY-MM-DD] [-f] [--json]
adm-dgxSpark doctor [--json]
adm-dgxSpark token [--show|--rotate]
adm-dgxSpark service install [--user <u>] | uninstall      # 仅 Linux
adm-dgxSpark version
```

- 发现规则：读 `<data>/adm.pid`（JSON `{pid,host,port}`）→ 打 `GET /api/health`；可达则子命令**走 HTTP**（`Authorization: Bearer <token>`），否则进程内直调 core 函数并打印"未检测到运行中的服务"提示（`serve` 除外）。
- 退出码：`0` 成功；`1` 业务失败；`2` 用法错误；`3` 已有实例占用端口；`4` 未找到（模型/日志/配置键）；`5` 未授权。
- 所有 `--json` 输出为单行 JSON，字段与 RPC `data` 一致。
- `doctor` 检查项：docker CLI/daemon/权限模式、GPU 可见性、端口占用、磁盘剩余、残留容器（`adm-*` 前缀）、数据目录属主、token 文件权限。
- `serve` 启动横幅（stdout，逐行）：
  ```
  ADM-BE v1.0.7  监听 0.0.0.0:7788
  本机:   http://127.0.0.1:7788/?token=xxxx
  局域网: http://192.168.1.10:7788/
  token:  <data>/token （adm-dgxSpark token 可查看）
  数据目录: <data>
  ```
- 信号：`SIGINT`/`SIGTERM` → `cleanup_processes()`（停容器/杀进程树）→ `axum` graceful shutdown（10s 上限）→ 删除 pid 文件。

---

## 6. Rust 改造规格

### 6.1 `Ctx` / `EventBus` / `Paths`（新增 `crates/adm-core/src/ctx.rs`）

```rust
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::broadcast;

pub struct Paths {
    pub data: PathBuf,      // ~/.local/share/com.adm.be
    pub models: PathBuf,    // <data>/models
    pub logs: PathBuf,      // <data>/logs
    pub config: PathBuf,    // <data>/config.json
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Event {
    pub topic: &'static str,
    pub payload: serde_json::Value,
}

pub struct Ctx {
    pub state: crate::app_state::AppState,
    pub paths: Paths,
    pub version: &'static str,
    tx: broadcast::Sender<Event>,
}

impl Ctx {
    pub fn new(paths: Paths) -> Arc<Self> { /* broadcast::channel(1024) */ }
    pub fn emit(&self, topic: &'static str, payload: serde_json::Value) {
        let _ = self.tx.send(Event { topic, payload });   // 慢客户端由订阅端丢弃
    }
    pub fn subscribe(&self) -> broadcast::Receiver<Event> { self.tx.subscribe() }
}
```

- `AppState` 保持 `Mutex` 结构（不加锁改造），`Ctx` 用 `Arc<Ctx>` 传给所有命令。
- `Paths` 由 `common::config::data_dir()` 计算，移除 `get_data_dir(Option<&AppHandle>)` 参数；`ADM_DATA_DIR` 优先。

### 6.2 命令签名改造规则（共 60 处 `AppHandle`）

统一改写：

```rust
// 改前
#[tauri::command]
pub async fn download_model(app: tauri::AppHandle, state: tauri::State<'_, AppState>, model_id: String, ...) -> Result<(), AppError>

// 改后
pub struct DownloadModelArgs { pub model_id: String, /* camelCase 由 serde 处理 */ }
pub async fn download_model(ctx: &Ctx, args: DownloadModelArgs) -> Result<(), AppError>
```

- 逐命令建立 `XxxArgs` 结构体（`#[derive(serde::Deserialize)]` + `#[serde(rename_all = "camelCase")]`）；可选参数用 `Option<T>` + `#[serde(default)]`。
- `AppState` 访问统一 `&ctx.state`；事件统一 `ctx.emit("name", json!({...}))`；日志统一 `logger::model_log(ctx, ...)`。
- 函数体**不做任何业务改动**；只把 `app.emit(` 换成 `ctx.emit(`、`app` 参数换成 `ctx`。
- （已废弃）自动更新检测整体移除：不再请求 `update.json`，前端也不再有更新弹窗。

参数结构体一览（字段名以 §前端调用点为准，逐个核对，勿猜）：

| 命令 | 参数 |
|---|---|
| `get_system_info`、`scan_local_models`、`scan_part_files`、`fetch_model_list`、`get_model_status`、`get_downloading_models`、`get_downloading_phases`、`stop_model`、`load_settings`、`get_app_version`、`list_log_dates`、`clear_all_logs`、`ensure_ssh_key`、`get_app_data_dir`、`get_local_username`、`open_log_dir`*、`fix_docker_permission`、`get_docker_mirror_config`、`get_docker_proxy_config`、`stop_test_ui` | 无参 |
| `download_model` | `modelId`、`modelFiles: Vec<String>`、`vllmImage: Option<String>` |
| `start_model` | `modelId`、`params: LaunchParams`、`device?`、`vllmImage?`、`vllmFlags?: Vec<String>`、`vllmEnv?: Vec<String>`、`extraMounts?: Vec<String>`、`engine?`、`engineImage?`、`engineCommand?: Vec<String>`、`engineReadyPatterns?: Vec<String>`、`engineReadyProbe?`、`engineReadyPath?` |
| `delete_local_model`、`cancel_download` | `modelId` |
| `save_settings` | `settings: Settings` |
| `read_log` | `date?: String`、`format?: "text" \\| "jsonl"`（默认 text） |
| `write_app_log` | `level`、`tag`、`message` |
| `save_docker_mirror_config` | `mirrors: Vec<String>` |
| `save_docker_proxy_config` | `proxy: String` |
| `multi_node_probe` | `ip`、`user`、`port: u16`、`key?: String`、`modelDir`、`image` |
| `push_image_to_remote` | `ip`、`user`、`port`、`key?` |
| `sync_model_to_remote` | `ip`、`user`、`port`、`key?`、`remoteModelDir` |
| `dgx_deploy_run` | `bAddr`、`bPort`、`bUser`、`bPass`、`aUser`、`aPass` |
| `comfyui_setup_status` | `modelId`、`image`、`modelFiles: Vec<String>` |
| `pull_comfyui_image` | `modelId`、`image` |
| `tensorfold_setup_status` | `modelId` → `TensorfoldSetupStatus`（camelCase，定义见 `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` §4.4.1） |
| `tensorfold_prepare` | `modelId` → 执行幂等准备流水线 0..=5（镜像/主权重/Engram/资产/指纹），长任务（卡片「启动」检测到未完成项时自动调用）；卡片状态块实时显示当前动作/进度/速度/预计剩余（无 ETA 时显示已用时），并覆盖后续 `start_model` 启动阶段（`step=6`） |
| `start_test_ui` | `port?: u16`、`modelId?: String`、`vision?: bool` → **返回 `u16`（端口）**，不再返回 URL（见 D4） |

\* `open_log_dir` 改为返回日志目录路径字符串（`Result<String, AppError>`），不再调用 `xdg-open`；`logout_current_user` 从注册表移除（调用返回 501，前端按钮删除）。

> `delete_local_model` 返回 `Result<String, AppError>`：删除本机 `<data>/models/<modelId>`（及同名 `.gguf`）后，按清单 `engine_image`（空回退 `vllm_image`）删除对应 Docker 镜像（本机 `docker rmi`；若同一镜像仍被其它本地存在的模型共用则保留并在摘要中说明），再按 `multi_node_args.nodes` 遍历非本机节点（`is_self=false` 且 IP 非空），SSH 删除 `<node.model_dir>/<modelId>`（`model_dir` 留空默认 `/home/<ssh_user>/models/<modelId>`，与 `sync_model_to_remote` / 多机 / TensorFold worker 目录规则一致）及该节点上的同一镜像（远端自动探测免密 sudo）；成功返回摘要（镜像 / 远端节点删除范围），本机已删除但镜像或远端失败返回错误（列出失败项与原因）。`modelId` 须为单一安全路径组件（拒绝空值、`.` / `..` 与路径分隔符）。

### 6.3 事件发布点

- 全部 `app.emit(...)` → `ctx.emit(...)`，共 45 处 `model-log` + 其余 10 类事件（分布：`model_list.rs` 约 87 处调用点、`dgx_deploy.rs` 43 处、`settings.rs` 的 `pipe_emit`、`platform.rs` 1 处、`logger.rs` 1 处）。
- `logger::model_log` 签名：`pub fn model_log(ctx: &Ctx, model_id: &str, level: &str, tag: &str, line: &str, source: &str)`。
- `platform.rs::startup_ensure_docker_permission` 的 `AppHandle` 全改 `&Arc<Ctx>`。

### 6.4 启动 / 关闭顺序（`adm-cli/src/cmd/serve.rs`）

1. 解析 `Paths` → `logger::init()`（清理 7 天前日志）。
2. `Ctx::new`；`platform::warm_docker_mode()`（阻塞线程池预热）。
3. `test_ui` 目标状态初始化（不再单独起服务，路由挂主服务）。
4. `axum::serve` 绑定 → 打印横幅 → 写 `adm.pid`。
5. 异步任务：`tokio::spawn(startup_ensure_docker_permission(ctx.clone()))`（仅当 `--no-auto-permission` 未给 **且** 有图形会话时才允许 pkexec 分支，见 §7.2）。
6. 等待信号 → `cleanup_processes(&ctx)` → graceful shutdown → 删 pid → 退出。

### 6.5 错误与日志

- `AppError` 增加 `fn code(&self) -> &'static str`（映射 §4.2）；删除 `impl From<tauri::Error>`。
- `adm-server` 用一个 `IntoResponse for AppError` 实现把 `AppError` → `(StatusCode, Json{ok:false,...})`。
- `dbg_log!` 宏保留（release 编译为空）。

### 6.6 test_ui 迁移（最容易出错，按此执行）

- HTTP 部分（`handle_any`、`static_file`、`proxy_to_model`、`UI_DIR`）位于 `crates/adm-server/src/test_ui.rs`，显式挂载 `/test-ui`、`/test-ui/`、`/test-ui/{*rest}` 与根路径 `/v1/*`。
- 静态页为原生 HTML/CSS/ESM，只发送标准 OpenAI `chat/completions` 请求；不再使用 llama.cpp `/props` 或 llama-ui。
- 代理转发前剥离 `Host`、`Origin` 等头：`Host` 由目标 URL 重写为 `127.0.0.1:<模型端口>`，浏览器 POST 携带的 `Origin`（主服务地址）若透传会被 vLLM 按「Origin 与 Host 不一致」400 拒绝（`Origin header does not match this server`）。
- 监听：不再单独 bind 端口，`start_test_ui` 返回主服务端口。
- 前端 `test.js` 用 `location.origin + "/test-ui/"` 加载 iframe。
- **验证**：Network 里 `v1/models`、`v1/chat/completions` 均 200 且流式返回；每轮显示 prefill / decode 速度；模型未运行时 `/v1/*` 返回 503。

---

## 7. 前端改造规格

### 7.1 `web/api.js`（新增，约 120 行）

```js
export async function invoke(cmd, args)        // POST /api/rpc/<cmd>；失败 throw Error，附带 err.code
export function listen(event, cb)              // 注册监听，返回 unlisten()；内部维护单个 EventSource
export function onAuthLost(cb)                 // 401 时回调（用于弹登录遮罩）
```

- `invoke` 的 `args` 原样 JSON 序列化；**不要**改字段名（视图里传的就是 camelCase）。
- 401 → 触发登录遮罩（`window.ADM.showLogin()`），reject `code:"unauthorized"`。
- `listen`：把 `event` 加入订阅集合，按集合变化重建 `EventSource("/api/events?topics="+names)`；同一事件多订阅者共享一个回调表。
- `EventSource` 报错时不抛异常，仅设置 `window.__adm_state.streamOk=false` 并在页脚显示"实时通道断开，重连中"。

### 7.2 `web/index.html` 改动点（仅这几处）

| 位置 | 改动 |
|---|---|
| 顶脚本 `const invoke = window.__TAURI__?...`（原 350-353 行） | 改 `import { invoke, listen, onAuthLost } from "./api.js";`，继续赋值 `window.__adm_invoke/__adm_listen` |
| `openUrl`（原 417-430） | 只保留 http(s) 白名单 + `window.open(url,"_blank","noopener")` |
| hwinfo 块（原 615-630） | 改 `const hw = await invoke("get_hardware_info")`，字段名保持 `{cpu:{model,threads},ram:{sizeMb},gpu:{model,vramMb},os:{...}}` |
| 新增 | 登录遮罩 DOM（`#login-overlay`）+ `ADM.showLogin/hideLogin`，token 提交走 `api.js`；URL `?token=` 自动登录 |
| 新增 | 页脚实时通道状态点（`#stream-dot`） |

其余（更新弹窗、hash 路由、全局事件注册、`__adm_state`）**不动**。

### 7.3 视图改动点（4 个文件，逐处核对）

| 文件:位置 | 现状 | 改法 |
|---|---|---|
| `model_list.js:989` | `window.openUrl("http://127.0.0.1:"+port)` | `window.openUrl("http://"+location.hostname+":"+port)` |
| `model_list.js:1122/1129` | `plugin:hwinfo|get_gpu_info` / `get_ram_info` | `invoke()("get_hardware_info")`，取 `.gpu` / `.ram` |
| `video.js:309` `webuiUrl()` | `"http://127.0.0.1:"+getPort()` | `"http://"+location.hostname+":"+getPort()` |
| `test.js:159` | 提示文案里的 `http://127.0.0.1:` | 改 `location.hostname` |
| `test.js:168` | `start_test_ui` 返回值当 URL 用 | 返回值改为端口，自行拼 `/test-ui/`（§6.6） |
| `settings.js`（"注销当前用户"按钮） | 调 `logout_current_user` | 删除按钮与调用 |
| `settings.js`（"打开日志目录"） | 调 `open_log_dir` | 改为"复制路径"（`navigator.clipboard.writeText`） |

### 7.4 类型声明

`web/types.d.ts`：去掉 `__TAURI__` / `__TAURI_INTERNALS__`，保留 `__adm_invoke` / `__adm_listen` / `__adm_state` / `openUrl` / `ADM`（补 `showLogin`/`hideLogin`）。`jsconfig.json` 的 `include` 指向 `web/**/*`。

---

## 8. 安全与环境（实现时必须落地，不能只写文档）

1. 默认 `0.0.0.0:7788` + 强制 token（§4.5）；未认证请求对 `/api/*`（除 `/api/health`、`/api/auth/*`）一律 401，**静态资源也要求登录**（否则页面骨架暴露接口清单）。
2. `/api/rpc/*` 不返回堆栈；`AppError` 文案保持现状（已含中文提示）。
3. 启动横幅与 `adm-dgxSpark doctor` 都提示："跨不可信网段请用 SSH 隧道或前置 TLS 反代"。
4. pkexec 分支门控：`pkexec` 存在 **且**（`DISPLAY` 或 `WAYLAND_DISPLAY` 非空）才尝试；否则直接返回 `FALLBACK_TERMINAL|...`（沿用现有字符串协议，前端已能渲染命令）。
5. 以 root 运行时：启动检查 `<data>` 属主，若与 `SUDO_USER` 不一致则告警（`adm-dgxSpark doctor` 同项）。
6. 数据文件权限：`token` `0600`、`sessions.json` `0600`、`config.json` 保持既有行为。

---

## 9. 任务分解（施工顺序，每项独立可验证）

> 约定：每个任务结束必须跑"验证"列的命令并全绿；失败则就地修复，不许进入下一任务。
> 通用验证：`cargo check --workspace`、`cargo test -p adm-core`、`pnpm typecheck`。

### P0 骨架（1 天）

| ID | 任务 | 涉及文件 | 完成判据 / 验证 |
|---|---|---|---|
| P0-1 | 建 workspace 与三 crate；`src-tauri/src/{pages,common,app_state.rs}` 迁入 `adm-core`；`src/` → `web/`；`src-tauri/ui/` → `crates/adm-server/ui/` | 根 `Cargo.toml`、`crates/*/Cargo.toml`、`jsconfig.json` | `cargo check -p adm-core` 通过（此时 core 仍带 tauri 依赖则先临时保留，P0-2 后移除） |
| P0-2 | 去 Tauri：新增 `ctx.rs`，改造 60 处 `AppHandle`、45 处 `model_log`、`get_data_dir`；删除 `#[tauri::command]` 属性；`COMMANDS.md` 式注册表以 `rpc.rs` 为准 | `crates/adm-core/**` | `rg "tauri" crates/adm-core` 无输出；`cargo check -p adm-core` 通过；`cargo test -p adm-core` 通过（含 `multi_node_dist_init_port_normalized`） |
| P0-3 | server 骨架：`/api/health`、静态资源、SPA 回退、`--web-dir`、`/api/rpc` 分发（先接 `load_settings`/`get_system_info`/`get_hardware_info` 三个，其余 501）、SSE hub、token+session+限速+Host 校验 | `crates/adm-server/**`、`crates/adm-cli/src/cmd/serve.rs` | `adm-dgxSpark serve --no-auth` 后浏览器可打开首页、硬件栏有值、语言正常；`/api/rpc/start_model` 返回 501 |
| P0-4 | 前端 transport：`web/api.js`、`index.html` 替换 invoke/listen、登录遮罩、页脚通道状态 | `web/api.js`、`web/index.html` | 浏览器登录（token 来自 `adm-dgxSpark token`）后 `__adm_state` 正常；断网/重启服务后 SSE 自动重连 |

### P1 IPC 全量迁移（2–3 天）

| ID | 任务 | 涉及文件 | 判据 |
|---|---|---|---|
| P1-1 | settings 20 个命令接线（含 SSE 的 `image-push-progress`/`model-sync-progress`/`dgx-zero-deploy` 暂用 501 占位直到 P2） | `pages/settings.rs`、`rpc.rs` | 设置页所有 Tab 可读写、保存后 `config.json` 变化、日志可读、镜像加速/代理可保存 |
| P1-2 | model_list 11 个命令接线 | `pages/model_list.rs`、`rpc.rs` | 列表/扫描/下载/启动/停止/删除全部可用（进度依赖 P2，此阶段先用轮询 `get_downloading_models` 兜底验证） |
| P1-3 | dgx_deploy / comfyui / index 5 个命令接线 | 对应文件、`rpc.rs` | DGX 7 步可跑（事件在 P2 接）、视频页状态卡正确、更新检查弹窗正常 |
| P1-4 | 记录并回归 38 命令对照表（§10 清单） | — | 38 项逐条打勾，无 501 |

### P2 事件（1 天）

| ID | 任务 | 判据 |
|---|---|---|
| P2-1 | 10 类业务事件全部走 `ctx.emit`；`events.rs` 广播 + 环形缓冲 + topics 过滤 | 下载/拉镜/模型启停/DGX/权限修复实时可见；`topics` 过滤生效（不订阅时收不到 `model-log`） |
| P2-2 | `model-log` 背压与落盘顺序 | 大日志下 SSE 不阻塞、客户端断开不影响下载、日志文件完整 |

### P3 收尾去 Tauri（1–2 天）

| ID | 任务 | 判据 |
|---|---|---|
| P3-1 | `get_hardware_info` 自实现（sysinfo + `nvidia-smi` 解析） | 硬件栏数值与 `nvidia-smi`/`free -m` 一致；无 GPU 时不报错 |
| P3-2 | test_ui 并入主服务（§6.6）+ `start_test_ui` 返回端口 | 原生测试页可对话、timings 正常、模型停止后 `/v1/*` 503 |
| P3-3 | 单实例（端口占用 → exit 3）、pid 文件、SIGINT/SIGTERM 清理 | `kill -TERM` 后容器被清、pid 删除；重复启动退出码 3 |
| P3-4 | 删除 `src-tauri/` 全部残留（`tauri.conf.json`、`capabilities/`、`build.rs`、`gen/`、`icons/`、`entitlements.plist`）、`package.json` 去 `@tauri-apps/cli`、脚本改 `cargo` | `rg -i tauri --glob '!doc/**' --glob '!**/*.md'` 无输出；`cargo build --release` 产物不依赖 webkit |

### P4 CLI（1–2 天）

| ID | 任务 | 判据 |
|---|---|---|
| P4-1 | clap 全量子命令 + pid/port 发现 + HTTP 客户端 + 退出码 | `adm-dgxSpark status --json`、`adm-dgxSpark model list`、`adm-dgxSpark logs -f`、`adm-dgxSpark config get/set` 正常；有/无服务两种路径都对 |
| P4-2 | `adm-dgxSpark doctor` + `adm-dgxSpark token --rotate` + `adm-dgxSpark service install`（systemd 单元模板） | `doctor` 能报出 docker 权限/端口/属主问题；`systemctl restart adm` 后会话仍有效（除 rotate 后） |

### P5 打包 / CI / 文档（1 天）

| ID | 任务 | 判据 |
|---|---|---|
| P5-1 | 打包：仅二进制 + `tar.gz`（不打 deb）；CI 去掉 webkit 依赖与 tauri-action，保留 x64/arm64 矩阵 | tag 推送产出 `adm-<ver>-<target>.tar.gz`，解压即用 |
| P5-2 | 文档：重写 `AGENTS.md`（架构/IPC/命令）、新增 `doc/web-cli.md`（部署/反代/TLS/API/排障）、更新 `README.md` 与 `doc/vllm-deployment.md` 的启动示例 | 文档里的命令逐条可执行 |
| P5-3 | 全量回归（§10）+ 旧版 Release 保留说明 | §10 全部通过 |

---

## 10. 验收清单（P5 必过）

启动 / 运维
- [ ] `adm-dgxSpark serve` 启动横幅含本机与局域网 URL；`Ctrl+C` 后容器清理、pid 删除
- [ ] 端口占用 → 退出码 3；`adm-dgxSpark status/logs/doctor` 正常
- [ ] 默认 `0.0.0.0` 下局域网另一台机器能登录；错 token 5 次触发 429
- [ ] `--host 127.0.0.1` 外部不可达；`--no-auth` 有警告；`ADM_DATA_DIR` 生效

首页
- [ ] 硬件栏（内存/显存/CPU/GPU 型号）正确；机型下拉过滤 + localStorage 记忆
- [ ] 更新检查（仅 linux-arm64 弹窗）；跨页共享状态不丢

模型列表
- [ ] 内置清单 / 本地扫描（`.done`、`.part`）/ 机型过滤
- [ ] 下载：进度、速度、断点续传、取消（杀进程组）、完成后自动拉镜像；镜像与权重互斥
- [ ] 启动：vLLM / SGLang / 多机 / ComfyUI；重复点击被挡
- [ ] 停止、删除、打开 WebUI（远程访问地址正确）、测试页可对话、timings 正确

视频生成
- [ ] 状态卡、镜像下载逐层进度、权重逐文件校验与缺失清单、启动/停止/重启、互斥横幅

设置
- [ ] 模型启动参数全字段、多机互联（探活/推镜像/同步模型/SSH key）、DGX 直连 7 步（含回滚）
- [ ] Docker 权限修复（有/无 pkexec 两分支）、镜像加速、代理保存并重启 Docker
- [ ] 运行日志按日查看/清除、语言切换、保存后落盘

---

## 11. 执行纪律（AI 开发专用）

1. **先读后改**：改任何文件前先读完整函数；签名以 `crates/adm-core/src/pages/*.rs` 现签名为准，不猜字段名。
2. **不扩写业务**：迁移任务里禁止顺手重构、重命名、加功能；发现 bug 记入 `doc/refactor-notes.md`，单独处理。
3. **契约优先**：命令名 / 事件名 / 字段名 / 退出码 / 状态码以本文档为准；文档没写的，先补文档再写代码。
4. **每任务一验证**：不止编译通过，要跑该任务"判据"列的运行时检查。
5. **不删无关文件**：`doc/model.json`、`scripts/docker/`、`doc/*.md` 中的历史方案文档保留。
6. **不提交**：除非明确要求；不推送远端。
7. **失败即停**：连续两次修复同一问题失败，写清现象与已排除项再求助，不要盲目试错。
8. **临时桩要显式**：P1 阶段的 `501 not_implemented` 必须集中在 `rpc.rs` 一处并有 `// P1-TODO` 标记，P3 前清零。

---

## 12. 风险与回滚

| 风险 | 触发信号 | 处置 |
|---|---|---|
| 原生测试页静态资源缺失 | `/test-ui/` 的 JS/CSS 404 或 MIME 错误 | 检查 `crates/adm-server/ui/` 的 `index.html` / `style.css` / `app.js` 是否随二进制重新编译内嵌 |
| 长任务被反代/浏览器断开 | `download_model` 前端报 network error | 进度以 SSE 为准；文档给 nginx `proxy_read_timeout 3600s`、`proxy_buffering off` 样例；必要时引入 `?detach=1` |
| 前端跨源 iframe 被企业策略拦截 | iframe 空白 | 提示用户直接用 `/test-ui/` 新标签打开（页面已有"打开"按钮） |
| token 明文嗅探 | 局域网抓包 | 文档强制建议 SSH 隧道 / TLS 反代；P5 可选 `--tls-cert/--tls-key`（不在本次范围） |
| 迁移面过大导致回归遗漏 | §10 有红项 | 按 `main` 分支桌面版逐项 A/B 对比；P0-P3 期间不合并到 main |

**回滚策略**：全部改动在 `refactor/web-cli` 分支；`main` 保持桌面版可构建。P5 验收通过后再合并并删除桌面代码；期间旧桌面版产物与新 tar.gz 在 Release 共存（文件名带 `-desktop` 后缀区分）。

---

## 13. 工作量

| 阶段 | P0 | P1 | P2 | P3 | P4 | P5 | 合计 |
|---|---|---|---|---|---|---|---|
| 人日 | 1 | 2–3 | 1 | 1–2 | 1–2 | 1 | **7–10** |

> 起点：P0-1。开始执行前请确认本文档为最新版本。

---

## 14. 实施记录

### 14.1 进度

| 阶段 | 状态 | 备注 |
|---|---|---|
| P0 | ✅ 完成（2026-11-28） | workspace + 去 Tauri + server 骨架 + 前端 transport 全部落地并通过验证 |
| P1 | ✅ 完成 | 38 命令全部接线（`rpc.rs` 单一分发表）；`open_log_dir` 返回路径、`logout_current_user` 返回 409 |
| P2 | ✅ 完成 | 事件全部经 `Ctx::emit` → SSE；`model-log` 需显式 topics 订阅 |
| P3 | ✅ 完成 | hwinfo 自实现；test_ui 并入主服务；pid/信号退出；`src-tauri/` 已删除 |
| P4 | ✅ 完成 | CLI 全量子命令 + Bearer 鉴权 + `doctor`/`token`/`service` |
| P5 | ✅ 完成 | CI 改 cargo 构建 + tar.gz（仅二进制）；AGENTS.md / README / doc/web-cli.md 重写 |
| TensorFold 双机 | ✅ 完成（2026-12-16；2026-12-17 交互简化；2026-12-18 上游升级 v1.4.5 / 看门狗与诊断加固 / 镜像改按清单 `engine_image` 拉取） | `engine=tensorfold` 落地 DeepSeek-V4.1-Flash-1214 双机 TP=2：设置双轨 RoCEv2、`dgx_deploy` 双轨扩展、`pages/tensorfold.rs` 准备/启停/看门狗、RPC 38→40、前端卡片「启动」自动准备（未完成项直接执行 `tensorfold_prepare`）与按钮阶段状态（无弹窗）、`build-image.sh` 与静态资源；2026-12-18 修复 260K 上下文 + 多图请求被看门狗误杀（看门狗默认门槛 0.5/0.25 GiB，清单默认 `VISION_ON_WORKER=1` + `POOL_TOKENS=1048576` 抬高 head 基线）；`cargo test --workspace`、`pnpm typecheck` 全绿；上游镜像 pin 升级 `v1.4.5`（hash `b8fada8cbca9`，修复 0080 主机程序缓存泄漏等）并同步 vendor vision sidecar；2026-12-18 镜像改为按远程 `model.json` 的 `engine_image` 从 registry 拉取（prepare 步骤 1 / start 本机缺失自动 `pull_docker_image`，`tensorfold_setup_status.image.worker` 校 ident，前端 `model-pull-progress` 并入 step 1）；规格见 `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` |
| 内置模型清单 | ✅ 完成（2026-12-24） | `doc/model.json` 经 `include_str!` 编译期嵌入二进制，`fetch_model_list` 不再访问远程 `https://adm.tuduoduo.top/b/model.json`；首页列表与启动配置以二进制内置清单为准，改清单需重新编译 |
| 模型叠加层 | ✅ 完成（2026-12-24） | 新增清单字段 `model_overlay`（`doc/model.json` 的 `DeepSeek-V4.1-Flash-1214-Ablit` 条目）：基座 `DeepSeek-V4.1-Flash-1214` 下载完成后，复制 26 个待改写分片、未改写文件硬链接基座，并从公开整包仓库按 HTTP Range 取回 104 个替换张量（682,266,728 字节），生成独立 `model_id` 目录与 `.done`，不重下 199 GiB 整包；不访问 gated overlay 仓库、不需要 HF token。实现 `crates/adm-core/src/pages/model_overlay.rs`，下载入口 `model_list::download_model` 分发；契约/磁盘/验证见 `doc/model-overlay.md`。7 个单测 + 1 个 `#[ignore]` 真实 26 分片头校验通过；`cargo test --workspace` 全绿 |

P0 验证结果（Windows / debug 构建）：
- `cargo check --workspace` 通过；`cargo test -p adm-core` 23 passed；`pnpm typecheck` 通过
- `adm-dgxSpark serve --no-auth`：`/api/health` 200、`get_system_info` / `get_hardware_info` / `load_settings` 200、未迁移命令 501、`/` 200
- `adm-dgxSpark serve`（默认鉴权）：未登录 `GET /` 返回登录页、RPC 401；token 登录 200 + Set-Cookie；带 cookie 后 RPC 与首页 200；连错 5 次 429
- SSE `/api/events` 200 `text/event-stream`；静态资源 `/api.js`、`/views/*.js` 200

### 14.2 与正文的偏差（已生效，后续以此为准）

1. **登录页**改为服务端内嵌（`crates/adm-server/src/static_files.rs::LOGIN_HTML`）：未认证时 `GET /` 直接返回登录 HTML，**不下发 SPA 与视图代码**；不再使用 index.html 内的遮罩层。`web/api.js` 收到 401 时 `location.reload()` 回到登录页。§7.2 的「登录遮罩」条目作废。
2. `get_hardware_info` 实现在 `crates/adm-core/src/pages/hardware.rs`（不是 `index.rs`），字段 `{cpu:{model,threads,cores},ram:{sizeMb,usedMb},gpu:{model,vramMb,vramUsedMb},os:{name,version,arch}}`。
3. `pages/test_ui.rs` 已迁至 `crates/adm-server/src/test_ui.rs`，**P0 未挂路由**（P3-2 接线）；当前 `start_test_ui` 返回 501。
4. `--open` 仅做「拉起浏览器」的尽力尝试；`--no-auto-permission` 已被 CLI 接受但权限自检尚未接入（P3/P4）。
5. 构建产物目录暂复用 `src-tauri/target`（`.cargo/config.toml`），P5 删除 `src-tauri` 时改回默认 `target/`。
6. `Ctx::emit` 返回 `Result<(), SendError<Event>>`，历史 `.ok()` 调用点保持可用。
7. 测试页用**显式路由**而非 `nest`：`/test-ui`、`/test-ui/`、`/test-ui/{*rest}` 与根路径 `/v1/*` 都指向 `test_ui::handle_any`，由它剥离前缀（axum `nest` 对尾斜杠 `/test-ui/` 不匹配）。
8. CLI 的 HTTP 客户端改为 `reqwest::Client`（async）：blocking 版本在 tokio 运行时内会 panic（Cannot drop a runtime in a blocking context）。
9. 构建目录迁回默认 `target/`；`src-tauri/`、`.cargo/config.toml`、`scripts/sign-windows.ps1`、`scripts/generate-icons.py` 已删除。
10. 「设置 → 运行日志」实时刷新：面板可见时前端才订阅 `model-log`（离开面板退订），且用 `api.js` 新增的 `listenIsolated` **单开一条 SSE**，不重建主连接 topics，避免切换日志页时重连丢 `model-started`/`model-stopped`；事件只作刷新信号，内容仍从日志文件读取，另保留 2s 轮询兜底只落盘不 emit 的日志（设置保存 / Docker 操作等）。当天日志文件尚未生成时轮询不停，文件出现后自动切入；`logger::read_log` 只读文件尾部（最多 2MB / 5000 行），避免高频刷新整文件读入内存。
11. **统一 JSONL 运行日志**（替代原纯文本 `YYYY-MM-DD.log`）：web / cli / docker / core 全部写入 `<data>/logs/YYYY-MM-DD.jsonl`，每行一个带 `source` / `category` / `tag` / `model_id` / `stream` / `extra` 的 JSON（schema 见 `doc/logging.md`）；旧 `.log` 只读兼容（raw/导出时逐行转换为 JSONL，`source/category=legacy`）。Web：RPC 写操作与错误、登录/退出、服务启停、前端异常上报；CLI：每条命令 start/end（`logs` / `version` 除外，避免日志读取自反馈）；Docker：容器 stdout/stderr、镜像操作、容器退出诊断（不再单独写 `model_exit_*.log` / 多机 `adm_*_rank_0.log`）。设置页仍展示格式化文本，导出改为 `.jsonl`；`adm-dgxSpark logs --json` 输出原始 JSONL。
12. **模型清单内置**（替代原远程拉取）：`pages/model_list.rs::fetch_model_list` 改为解析 `include_str!("../../../../doc/model.json")` 的内置拷贝，运行期不再请求 `https://adm.tuduoduo.top/b/model.json`；首页列表与启动/下载配置均以二进制内置清单为唯一权威源，更新清单需改 `doc/model.json` 并重新编译。
13. **模型叠加层（`model_overlay`，2026-12-24）**：模型清单条目可带 `model_overlay`（`base_model` / `repo` / `revision` / `tensor_template` / `tensors` / `layer_min` / `layer_max`）；`download_model` 的仓库分支命中后不走 hfd，改由 `pages/model_overlay.rs` 组装「基座副本 + Range 取回的替换张量」到独立 `<data>/models/<model_id>`（未改写文件硬链接基座、26 个分片复制后按基座 `data_offsets` 原地写入、`model_overlay.json` 审计、成功后才 `.done` 并拉镜像），详情见 [`model-overlay.md`](model-overlay.md)。不新增 RPC / 事件名；`model_download_files` 仍必填且为仓库条目；`tensorfold_prepare` 按新 `model_id` 自己的目录与 prepared 缓存走既有流程（worker 仍 rsync 完整副本）。`model_list::download_model` 的叠加分支、`pages/mod.rs` 注册、`tensorfold::{local_weights_complete,disk_free_gib}` 可见性放宽属该功能；下载中卡片在按钮下方显示 `download-progress.file` 当前阶段（规划叠加层 i/26、复制叠加分片 i/26、写入替换张量 k/104、拉取引擎镜像），并在 `web/index.html` 的 `downloadingDetail` 状态中保存、刷新后经 `get_downloading_phases` 恢复；其余 12 条不变。

### 14.3 P0 落地文件

- 新增：`Cargo.toml`(workspace)、`.cargo/config.toml`、`crates/adm-core/src/{lib,ctx,lifecycle}.rs`、`crates/adm-core/src/pages/hardware.rs`、`crates/adm-server/src/*`、`crates/adm-cli/src/main.rs`、`web/api.js`
- 迁移：`src-tauri/src/{pages,common,app_state.rs}` → `crates/adm-core/src/`；`src/` → `web/`；`src-tauri/ui/` → `crates/adm-server/ui/`
- 删除：`src-tauri/src/`（旧 `lib.rs` / `main.rs`，清理逻辑已并入 `lifecycle.rs`）
- 改造：`web/index.html`（transport / openUrl / 硬件信息）、`web/views/{model_list,video,test}.js`、`jsconfig.json`、`package.json`、`web/types.d.ts`
