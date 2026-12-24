# ADM-BE 重构实施规格：Rust → Python + uv + FastAPI

> **本文档是施工唯一依据**，面向执行者（AI Agent / 工程师）。按 §9 的任务编号顺序逐项执行：每个任务「先读必读源文件 → 实现 → 跑验证命令与判据 → 更新 §14 实施记录」，**不得跳步、不得合并任务、不得自行发明契约**。
> 状态：设计定稿，代码尚未改动。对照基线：`v1.0.9`（Rust 3 crate ≈ 22.5k 行；原生前端 `web/` ≈ 4.7k 行不改）。
> 执行起点：**P0-1**。外部契约权威源：`doc/web-cli-implementation-spec.md` §4/§5、`doc/logging.md`、各专项部署规格文档；本文档与其冲突时以「Rust 现行代码 + 外部契约文档」为准，先在 §14.2 登记再施工。

---

## 0. 一句话目标与施工流程

把 `adm-core` / `adm-server` / `adm-cli` 用 **Python + uv + FastAPI** 重写：数据目录、日志格式、HTTP/SSE 契约、鉴权、CLI 命令与退出码、页面业务逻辑全部 **1:1 照搬**；前端 `web/` 零改动。

固定施工循环（每个任务都必须走完）：

1. 读：打开该任务「必读源文件」的**完整函数**（不是只看搜索结果），确认当前实现与本文契约没有出入。
2. 写：只做迁移，不做顺手重构；发现旧 bug/文档出入 → 记入 §14.2，不在迁移任务里修。
3. 验：执行任务表「验证」列命令 + 「判据」列运行时检查（失败就地修复；同因连续两次失败 → 停下写清现象与已排除项，见 §11）。
4. 记：在 §14.1 更新状态（`✅ 完成（日期 + 证据）`）、§14.3 登记新增/迁移/删除文件。

通用门禁（每任务结束必跑，P0-1 生成 `uv.lock` 后冻结）：

```bash
uv sync --frozen            # P0-1 首次用 uv sync 生成锁文件
uv run pytest -q
pnpm typecheck
```

---

## 1. 基线快照（施工前核对）

| 项 | 现状（施工时必须保持） |
|---|---|
| 版本 | `Cargo.toml` `[workspace.package] version = "1.0.9"`；`package.json` 1.0.8（不一致，不去改它）；`adm version` 输出 `adm 1.0.9` |
| Rust 体量 | 35 个 `.rs`：`model_list.rs` 5886、`tensorfold.rs` 5765、`dgx_deploy.rs` 1533、`settings.rs` 1147、`test_ui.rs` 887、`logger.rs` 684、`tensorfold_ref_bundle.rs` 679、`main.rs` 683、`platform.rs` 612、`rpc.rs` 526… |
| 前端 | `web/index.html`、`api.js`、`i18n.js`、`types.d.ts`、`model_types.json`、`views/{model_list,settings,test,video}.js` —— **零改动** |
| 静态/内嵌 | `web/**` 内嵌（`include_dir!`）+ `--web-dir` 磁盘；测试页 UI `crates/adm-server/ui/{index.html,style.css,app.js}`；`scripts/docker/dsv41-tensorfold/{seccomp-io-uring.json,vision/**,ref-bundle/**}` 用 `include_str!/include_bytes!` 内嵌 |
| RPC | 40 个命令（`crates/adm-server/src/rpc.rs::KNOWN`） |
| SSE | 12 个事件名；`ctx.emit`/`app.emit` 约 53 处调用点；`logger::model_log` 先落盘再 emit |
| 鉴权 | `<data>/token`（32 hex，0600）+ `sessions.json` + cookie `adm_session` + CLI Bearer + 同 IP 5 次失败限速 10s |
| 日志 | `<data>/logs/YYYY-MM-DD.jsonl`，schema v1（`doc/logging.md`）；旧 `.log` 只读兼容 |
| CLI | 命令名 `adm`（发布产物 `adm-dgxSpark`，另保留 `adm-dgxSpark` 兼容软链/入口）；子命令 `serve`(默认)/`status`/`model list\|start\|stop\|download\|cancel`/`config get\|set`/`logs`/`doctor`/`token`/`service install\|uninstall`/`version`；退出码 `0/1/2/3/4/5` |
| 外部命令 | `docker`、`ssh`/`scp`、`nvidia-smi`、`aria2c`、`script`、`pkexec`、`systemctl`/`journalctl` 等（均经子进程调用；密码路径现由 `russh` 纯 Rust 客户端承担） |
| Rust 单测 | `app_state`、`types`、`container_exit`、`docker_perm`、`logger`、`lossy_lines`、`platform`、`dgx_deploy`、`model_list`、`tensorfold`、`test_ui` 共 11 个 `#[cfg(test)]` 模块 |

施工前先跑一次并记录结果（§14.4）：`cargo test --workspace`、`pnpm typecheck`、`cargo run -p adm-cli -- serve --web-dir web --no-auth --port 7788`（手动确认首页可用，作为日后对照）。

---

## 2. 硬性不变量（契约，违反即返工）

### 2.1 前端与视图契约

- `web/**` 零改动；不引入前端框架/打包器/运行时 npm 包；`pnpm typecheck` 始终通过。
- 全局名不变：`window.__adm_invoke`、`window.__adm_listen`、`window.__adm_state`、`window.openUrl`、`window.ADM`；视图导出 `{ template, mount(root, params), unmount(), handleTauriEvent(type, payload) }`。
- 前端只访问相对路径 `/api/*`、`/test-ui/`、`/v1/*`（`location.hostname` 拼接模型 WebUI 地址）。

### 2.2 HTTP 路由表（对齐 `crates/adm-server/src/router.rs`）

| 方法 | 路径 | 鉴权 | 行为 |
|---|---|---|---|
| GET | `/api/health` | 否 | `{ok:true,data:{version,pid,uptimeSec,running:{modelId,port}}}`（字段照抄 `router.rs::health`） |
| POST | `/api/auth/login` | 否 | `{token}` → 成功 `{ok:true}` + `Set-Cookie: adm_session=<sid>; HttpOnly; SameSite=Strict; Path=/; Max-Age=604800`；失败 401/429 按 `auth.rs` |
| POST | `/api/auth/logout` | 是 | 清会话与 cookie（照抄 `auth.rs::logout`） |
| GET | `/api/session` | 是 | 照抄 `auth.rs::session_info` |
| POST | `/api/rpc/{cmd}` | 是 | 见 §2.3 / §2.4 |
| GET | `/api/events` | 是 | SSE，见 §2.5 |
| ANY | `/props`、`/v1`、`/v1/{rest}`、`/test-ui`、`/test-ui/`、`/test-ui/{rest}` | 否（是模型代理入口） | `test_ui::handle_any`，见 §2.8 |
| GET | 其他非 `/api/*` 路径 | 静态规则 | `static_files::serve`：未登录返回登录页或 401；登录后静态/SPA 回退，见 §2.7 |
| — | `/api/*` 未知路径（非 RPC） | — | 404 JSON `{"ok":false,"code":"not_found","error":"未知接口"}` |

- 受保护中间件范围 = `/api/rpc/{cmd}`、`/api/events`、`/api/session`、`/api/auth/logout`（对应 `router.rs` 的 `protected` group）；`--no-auth` 时全部放行。
- `/api/health`、`/api/auth/login`、静态首页/登录页不走中间件。

### 2.3 RPC 协议与错误映射

请求：`POST /api/rpc/<cmd>`，body 为 JSON，**顶层参数 camelCase**；空 body = `{}`；缺字段走默认；未知字段忽略；请求体上限 8 MiB。非法 JSON / 解析失败：

```json
HTTP 400
{"ok":false,"code":"invalid_input","error":"参数解析失败: <细节>"}
```

响应：成功 `HTTP 200 {"ok":true,"data":<任意>}`；失败：

| 异常类等价 | code | HTTP |
|---|---|---|
| `InvalidInput` | `invalid_input` | 400 |
| `NotFound` | `not_found` | 404 |
| `Conflict` | `conflict` | 409 |
| `Cancelled` | `cancelled` | 499 |
| 其他 / IO / 网络 | `internal` | 500 |

- 未知命令：404 `{"ok":false,"code":"not_found","error":"未知命令: <cmd>"}`。
- 迁移期占位（仅 P0–P3 允许）：HTTP 501 `{"ok":false,"code":"not_implemented","error":"命令尚未迁移: <cmd>"}`；**集中登记在 `adm/server/rpc.py` 一处**并带 `# P{n}-TODO`，P4 结束前必须清零。
- 响应禁止输出 `NaN/Infinity`（`json`/`JSONResponse` 需 `allow_nan=False` 或在序列化前校验）。
- 服务端不设请求超时；长任务（`download_model`、`start_model`、`dgx_deploy_run`、`tensorfold_prepare`）依赖内部锁与互斥，不依赖 HTTP 超时。
- RPC 留痕日志（对应 `rpc.rs::LOGGED_ACTIONS / should_log_rpc / log_rpc`）：写操作白名单或 `status>=400` 才写；`read_log`、`list_log_dates`、`write_app_log` 永不写；`level=INFO/WARN/ERROR`；`category="web.rpc"`、`tag="RPC"`、`source="web"`；消息 `web rpc {cmd} -> HTTP {status} ({ms}ms)`；`extra={cmd,status,ok,duration_ms,model_id,port,ip}`；字段原样照抄 `rpc.rs`。

### 2.4 40 个 RPC 命令与参数表（施工核对表）

> `?` = 可选（缺省走默认值：str=`""`、list=`None`/`[]`、bool 按源码默认、数字按源码 Default）；参数壳 camelCase，嵌套类型按 §2.6 规则。

| # | 命令 | 参数（camelCase） | 目标模块 |
|---|---|---|---|
| 1 | `get_system_info` | — | `pages/index.py` |
| 2 | `get_hardware_info` | — | `pages/hardware.py` |
| 3 | `scan_local_models` | — | `pages/model_list.py` |
| 4 | `scan_part_files` | — | `pages/model_list.py` |
| 5 | `fetch_model_list` | — | `pages/model_list.py` |
| 6 | `download_model` | `modelId`、`modelFiles?: list[str]`、`vllmImage?: str` | `pages/model_list.py` |
| 7 | `start_model` | `modelId`、`params: LaunchParams`、`device?`、`vllmImage?`、`vllmFlags?: list[str]`、`vllmEnv?: list[str]`、`extraMounts?: list[str]`、`engine?`、`engineImage?`、`engineCommand?: list[str]`、`engineReadyPatterns?: list[str]`、`engineReadyProbe?: bool`、`engineReadyPath?` | `pages/model_list.py` |
| 8 | `stop_model` | — | `pages/model_list.py` |
| 9 | `get_model_status` | — | `pages/model_list.py` |
| 10 | `delete_local_model` | `modelId` | `pages/model_list.py` |
| 11 | `get_downloading_models` | — | `pages/model_list.py` |
| 12 | `get_downloading_phases` | — | `pages/model_list.py` |
| 13 | `cancel_download` | `modelId` | `pages/model_list.py` |
| 14 | `save_settings` | `settings?: Settings`（**缺失 → 400 `invalid_input`，`error: "缺少 settings"`**） | `pages/settings.py` |
| 15 | `load_settings` | — | `pages/settings.py` |
| 16 | `get_app_version` | — | `pages/settings.py` |
| 17 | `read_log` | `date?: str`、`format?: "text"\|"jsonl"\|"raw"`（默认 text） | `pages/settings.py` |
| 18 | `list_log_dates` | — | `pages/settings.py` |
| 19 | `open_log_dir` | — | `pages/settings.py`（返回日志目录路径字符串） |
| 20 | `fix_docker_permission` | — | `pages/settings.py` |
| 21 | `write_app_log` | `level`、`tag`、`message` | `pages/settings.py` |
| 22 | `clear_all_logs` | — | `pages/settings.py` |
| 23 | `get_docker_mirror_config` | — | `pages/settings.py` |
| 24 | `save_docker_mirror_config` | `mirrors: list[str]` | `pages/settings.py` |
| 25 | `get_docker_proxy_config` | — | `pages/settings.py` |
| 26 | `save_docker_proxy_config` | `proxy: str` | `pages/settings.py` |
| 27 | `multi_node_probe` | `ip`、`user`、`port: int`、`key?`、`modelDir?`、`image?` | `pages/settings.py` |
| 28 | `ensure_ssh_key` | — | `pages/settings.py` |
| 29 | `push_image_to_remote` | `ip`、`user`、`port: int`、`key?` | `pages/settings.py` |
| 30 | `sync_model_to_remote` | `ip`、`user`、`port: int`、`key?`、`remoteModelDir` | `pages/settings.py` |
| 31 | `get_app_data_dir` | — | `pages/settings.py` |
| 32 | `get_local_username` | — | `pages/settings.py` |
| 33 | `logout_current_user` | — | `pages/settings.py`（恒 `Conflict` → 409） |
| 34 | `dgx_deploy_run` | `bAddr`、`bPort: int`、`bUser`、`bPass`、`aUser`、`aPass` | `pages/dgx_deploy.py` |
| 35 | `comfyui_setup_status` | `modelId`、`image`、`modelFiles?: list[str]` | `pages/comfyui.py` |
| 36 | `pull_comfyui_image` | `modelId`、`image` | `pages/comfyui.py` |
| 37 | `start_test_ui` | `port?: int`（缺省取 `ctx.running_port`；返回 `int` 端口） | `server/test_ui.py` |
| 38 | `stop_test_ui` | — | `server/test_ui.py` |
| 39 | `tensorfold_setup_status` | `modelId` | `pages/tensorfold.py` |
| 40 | `tensorfold_prepare` | `modelId` | `pages/tensorfold.py` |

> 每个命令的**真实参数模型**以 `crates/adm-server/src/rpc.rs` 的 `XxxArgs` 与前端调用点 `web/views/*.js` 为准；施工时逐字段核对（尤其 `params` 内层字段名）。发现本文表与源码不一致 → 以源码为准并更新 §14.2。

### 2.5 SSE 契约（对齐 `events.rs`）

- `GET /api/events?topics=a,b`：
  - `topics` 缺省 = 除 `model-log` 外全部事件；`all` 表示全订阅；`model-log` 必须显式列出才会收到。
  - 帧格式：`id: <全局递增整数>\n` `event: <topic>\n` `data: <JSON，单行>\n\n`（`tokio::broadcast` 镜像到 `EventHub`，`seq` 从 1 开始）。
  - 响应头：`content-type: text/event-stream`、`cache-control: no-cache`、`x-accel-buffering: no`；该路由禁用 gzip。
  - 心跳：每 15s 发 `: ping\n\n`。
  - 历史环形缓冲 512 条；携带 `Last-Event-ID` 重连时只补发 `id > last_id` 且 `is_state_topic(topic)` 的事件（当前 `events.rs::is_state_topic` 为 `model-started`/`model-stopped`/`sudo-permission-fixed`，逐行照抄，不自行扩展）。
  - 慢客户端：每连接队列满时**丢弃最旧帧、保留最新**，绝不阻塞生产者。
- 事件名（12 个，不可改名）：`download-progress`、`download-complete`、`download-cancelled`、`model-pull-progress`、`model-started`、`model-stopped`、`image-push-progress`、`model-sync-progress`、`dgx-zero-deploy`、`tensorfold-prepare`、`sudo-permission-fixed`、`model-log`。
- 字段：**以 Rust 对应 emit 点的 `json!({...})` 原文为准**（用 `grep -rn '\.emit(' crates/**` 全量列出逐处照搬）；`model-log` = `{model_id, line, source}`，且 `logger::model_log` 顺序固定为**先写 JSONL 文件、再 emit**。
- 禁止新增/删除事件；`download-error`/`model-error` 后端从不 emit（前端保留监听无害，不加）。

### 2.6 数据目录、JSON 字段大小写与文件契约

| 路径 | 契约 |
|---|---|
| 数据目录 | `ADM_DATA_DIR` 非空优先；Linux `~/.local/share/com.adm.be/`；Windows/兜底为可执行文件所在目录（`common/config.rs::data_dir` 原逻辑） |
| `<data>/config.json` | `Settings` JSON，**snake_case** 字段（`launch_params`、`vllm_args`、`multi_node_args`、`debug_logging`、`language`、`proxy_url`）；`save_settings` 写 pretty JSON 并刷盘；`load_settings` 解析后若 `launch_params.ctx_size` 缺失或 ≤0 则置 `524288` |
| 嵌套模型 | `LaunchParams` / `VllmArgs` / `MultiNodeArgs` / `NodeInfo`：字段名/默认值照抄 `common/types.rs`（含 `dual_rail` 默认 `true`、`rail2_ip_a=192.168.178.11`、`rail2_ip_b=192.168.178.12`、`dist_init_port` 默认/0 回落 `9090`）；**响应里的 `Hw*`/`SystemInfo`/`ModelStatus` 等输出结构保持 Rust 的 `rename_all="camelCase"` 结果** |
| 参数壳 | 仅 RPC `XxxArgs` 为 camelCase（serde `rename_all="camelCase"`）。**不要**把 `config.json`/嵌套 Settings 改成 camelCase |
| `<data>/token` | 32 位 hex（`secrets.token_hex(16)` 等价）；写入权限 `0600`（Unix）；优先级 `--token` > `ADM_TOKEN` > 文件已存在值 > 新生成 |
| `<data>/sessions.json` | 会话映射 `{sid: expiresAt}`（照抄 `auth.rs::load_sessions/persist_sessions`，过期清理）；文件权限 `0600` |
| `<data>/adm.pid` | JSON `{ "pid": <int>, "port": <int> }`；启动绑定成功后写、退出 finally 删除 |
| `<data>/models/` | 模型目录；`.done`/`.part` 语义照搬；`hfd.sh` 位置与内容照搬 `ensure_hfd_script` |
| 日志 | Linux `<data>/logs/`；Windows `%USERPROFILE%/.adm-be/logs/`；文件 `YYYY-MM-DD.jsonl`（只追加），旧 `YYYY-MM-DD.log` 只读转换；7 天清理（启动时） |
| 版本 | 迁移期 `pyproject.toml version` 与 `Cargo.toml` 同步（当前 1.0.9）；最终单一真源 = `pyproject.toml` |

### 2.7 静态资源与登录页（对齐 `static_files.rs`）

- 未登录（`not no_auth and not cookie 会话有效`——注意该路径**不认 Bearer**，`is_authed` 只查 cookie/`no_auth`，Bearer 仅用于 `/api/*` 中间件）：
  - `GET /`、`/index.html`、`/login` → 200 HTML 内嵌登录页（`LOGIN_HTML` 原字符串搬运）；
  - 其他静态路径 → 401 文本 `"未登录"`。
- 已登录：`normalize` 去前导 `/`、拒绝 `..`/`\\` 段；路径存在则读文件；找不到且路径不含 `.` → SPA 回退 `index.html`；找不到 → 404 `"Not Found"`；成功响应 `Cache-Control: no-cache` + 按扩展名 MIME 白名单（html/js/mjs/css/json/svg/png/ico/woff2/txt/md，其他 `application/octet-stream`；未知扩展名规则照抄 `mime_for`/读取逻辑）。
- 资源来源：`--web-dir <dir>` 时从磁盘读（canonicalize 后必须仍在根目录内，防穿越）；否则读打包内嵌 `web`（§3 资源加载器）。
- `/api` 或 `/api/*` 到达 static 处理 → 404 JSON `{"ok":false,"code":"not_found","error":"未知接口"}`。

### 2.8 内置测试页（对齐 `test_ui.rs`）

- 路径：`/test-ui` → 308 重定向 `/test-ui/`（保留 query）；`/test-ui/**` 去前缀；剥离后 `/v1` 或 `/v1/*`（以及根路径 `/v1`、`/v1/*`、`/props`）走同源反向代理；其余走内嵌静态（`assets/test-ui/{index.html,style.css,app.js}`，MIME 照抄 `mime_for`）。
- 代理目标：优先 `start_test_ui` 绑定的端口（`set_target`），否则回落 `ctx.running_port`；无目标 → `503` JSON（文案/结构照抄 `test_ui.rs::json_error` 调用点）。
- 代理客户端：`httpx.AsyncClient(trust_env=False, timeout=Timeout(None, connect=3.0))`；请求体上限 128 MiB；透传 method/path/query/headers（剔除 hop-by-hop）/body；响应流式透传不缓冲、不压缩。
- 聊天请求归一化 `normalize_chat_request`：JSON body 缺 `stream_options` 时补 `{"include_usage": true}`；已有 `stream_options` 合并 `include_usage=true`；保留显式 `max_tokens`/`max_completion_tokens` 等（实现前读完整函数 239–303 行）。
- timings 合成：`take_record` 按 SSE 记录切分 → `process_record` 解析 usage/首 token 时间 → `live_timings`/`build_timings_record` 生成 llama.cpp 形状 `timings`（`prompt_per_second`、`predicted_per_second` 等字段逐字照抄）→ `sse_timings_stream` 在 `[DONE]` 记录**之前**插入 timings 记录。单测与集成测试必须搬运并对齐。

### 2.9 运行日志契约（对齐 `doc/logging.md` 与 `logger.rs`）

- 每行一个 JSON（schema v1），字段：`ts`（本地时间 RFC3339 毫秒 + 时区偏移）、`level`（`DEBUG/INFO/WARN/ERROR`）、`source`（`core/web/cli/docker`；转换行 `legacy`）、`category`、`tag`、`message`、`schema: 1`、`app`、`pid`，可选 `host`、`model_id`、`container`、`stream`、`extra`。
- `tag → (source, category)` 默认映射照抄 `logger.rs::classify_tag`；`model_log` 固定 `source=docker`、按 tag 分类、`stream=source`、`model_id`，先落盘再 emit `model-log`。
- 写入：`os.open(path, O_WRONLY|O_CREAT|O_APPEND)` 后整行一次 `os.write`；失败静默；`host` 取 `HOSTNAME`/`COMPUTERNAME`；`app` 取版本；`extra` 可含嵌套对象。
- 读取：`read_log(date)` 人类可读文本、`read_log_raw(date)` 原始 JSONL（旧 `.log` 逐行转换并标 `"legacy": true`）、`list_log_dates`、`clear_all_logs`、`open_log_dir`（只返回路径）、启动 `init()` 清理 7 天前文件。性能规则照搬当前实现（如 `read_log` 只读尾部并限制行数，施工时读 `logger.rs:342-474`）。
- CLI `logs` / `version` 不写自身日志（避免自反馈）；Web 登录/退出/RPC 动作/前端上报/服务启停/错误按现有埋点位置搬运。

### 2.10 CLI 契约（对齐 `adm-cli/src/main.rs`、`client.rs`、`doctor.rs`）

| 命令 | 关键行为 |
|---|---|
| `adm`（无子命令） | 等价 `serve`（默认 `--host 0.0.0.0 --port 7788`） |
| `serve` | `--host`（默认 `0.0.0.0`）、`--port`（默认 7788）、`--web-dir <dir>`、`--token <t>`、`--no-auth`、`--open`、`--no-auto-permission`；绑定失败含 `PORT_IN_USE|...` → 退出码 3；启动横幅逐行照抄 `adm-server/src/lib.rs::print_banner`；写 `adm.pid`；SIGINT/SIGTERM 优雅关闭（10s 上限）→ `cleanup_processes` → 删 pid |
| `status [--json]` | 经发现的 HTTP 查状态；无服务退出 4 |
| `model list [--json]`、`model start <model_id> [--device]`、`model stop`、`model download <model_id>`、`model cancel <model_id>` | 经 HTTP RPC；输出与 `main.rs` 一致 |
| `config get [key]`、`config set <key> <value>` | 本地读写 `config.json`（不经服务）；不认识的 key/非法值文案照抄 |
| `logs [--date YYYY-MM-DD] [-f] [--json]` | 本地读日志；`-f` 轮询新增；`--json` 输出原始 JSONL |
| `doctor [--json]` | 采集项与 JSON 键照抄 `doctor.rs::collect`：`os/data/token/server/docker/gpu/leftoverContainers`；人类输出逐行照抄 |
| `token [--rotate]` | 显示/生成/轮换 `<data>/token`（0600），文案照抄 |
| `service install [--print] [--user]`、`service uninstall [--print]` | systemd 单元 `/etc/systemd/system/adm.service`，模板文本照抄 `unit_text`（`ExecStart=<当前二进制> serve --host 0.0.0.0 --port 7788`） |
| `version` | stdout `adm <version>` |

- 服务发现：读 `<data>/adm.pid` 取 `port` → `GET http://127.0.0.1:<port>/api/health`（2s 超时）→ 可达则 HTTP RPC（`Authorization: Bearer <token或 ADM_TOKEN>`，RPC 请求不设总超时）；不可达打印提示并退出 `4`（`status/model` 等）。
- 退出码：`0` 成功；`1` 业务失败（`report/fail` 路径）；`2` 用法错误（Click/Typer 默认）；`3` 端口占用；`4` 服务/资源/键未找到；`5` 未授权（HTTP 401）。
- 每条 CLI 命令（除 `logs`/`version`）写 `cli_event` 开始/结束日志（`source=cli`、`category=cli`、`extra.command/phase/exit/duration_ms/model_id` 照抄）。
- CLI 日志/状态等函数一旦有终端输出格式，用现有 Rust 输出做 golden 对比（去掉时间/路径后逐字对比）。

### 2.11 业务规则不可变清单（页面逻辑照搬）

- **引擎分发**：`start_model` 按清单 `engine` → vLLM（`start_vllm_docker`）/ SGLang（`start_sglang_docker`）/ ComfyUI（`start_comfyui_docker`）/ 多机（`start_multi_node`，双引擎）/ TensorFold（`start_tensorfold_dual_node`，双机 TP=2 + 视觉 sidecar，`tensorfold_prepare` 幂等准备）。容器名 `adm-<engine>-<model>[-rank-<R>]`（TensorFold：`adm-tensorfold-<model>-rank-{0,1}`、`-vision`）。
- **镜像**：仅清单 `engine_image`（优先）/`vllm_image`；拉取主要在下载阶段 `finish_model_download`，其它引擎启动只预检（TensorFold 例外：本机缺失时 prepare 步骤 1 / start 自动 `pull_docker_image`，见下条）。
- **参数权威源**：spark-arena/eugr 定制镜像 → `github.com/eugr/spark-vllm-docker`；官方 vLLM 镜像 → `docs.vllm.ai` + `vllm serve --help`；SGLang → 官方 + `sglang.launch_server --help`（迁移只照抄现有参数构造，不重新发明参数）。
- **多机硬规则**：no-Ray（`--distributed-executor-backend mp`）；`--nnodes/--node-rank/--master-addr/--master-port/--headless/--tensor-parallel-size` 由后端统一追加；worker 先起、head 后起。
- **防重/互斥**：`start_in_progress` + StartGuard、`pulling_images`（镜像与权重下载互斥）、`download_cancel`、`tensorfold_busy`、`stop_expected` 与 StopGuard、`model_running/model_generation`；`model-log` 的背压/消费线程语义。
- **DGX 直连部署**：`dgx_deploy_run` 7 步幂等 + 回滚；**绝不 `netplan apply`**；提权密码只走 stdin、不进 argv，事件 detail 统一 `redact()`；双轨 RoCEv2（`multi_node_args.dual_rail` 默认 true 等）见 `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` §4.7/§5.7。
- **TensorFold 双机**：镜像名由清单 `engine_image` 指定，本机缺失时 prepare 步骤 1 / start 自动调 `pull_docker_image` 从 registry 拉取（仍可用 `scripts/docker/dsv41-tensorfold/build-image.sh` 本地构建并 `--push`），worker 缺失/ident 不一致由 prepare `docker save | ssh docker load` 同步，`image.worker` 校 ident；参数只从清单 `vllm_env` 白名单解析；仅 Linux `dgx-spark-128G` 且需 2 节点；第二轨不可达自动 WARN 降级单轨；Engram 源文件优先 ModelScope 国内镜像直连，失败回退 hf-mirror/hfd；`tensorfold_busy` 与下载/启动互斥；日志走 `model_log`（tag `TENSORFOLD` → `docker/model.runtime`）；完整规格见 `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md`。
- **模型清单**：远端 `https://adm.tuduoduo.top/b/model.json`；字段 `model_download_files`（仓库条目 `org/name[/路径或通配]` 或完整 URL，两种不可混用）、`engine`、`engine_image`、`vllm_image`、`vllm_flags`、`vllm_env`、`vllm_extra_mounts`、`engine_command`、`engine_ready_patterns`、`engine_ready_probe`、`engine_ready_path`、`support_video`、`hidden_in_list`；`engine=tensorfold` 只用 `vllm_env`（白名单见专项规格 §4.2）与 `engine_image`，忽略 `vllm_flags`/`vllm_extra_mounts`。
- **Docker 权限**：`docker_perm` 按 socket 实际属组探测；pkexec 仅在存在图形会话（`DISPLAY` 或 `WAYLAND_DISPLAY`）时尝试，否则返回可复制终端命令；`fix_docker_permission` 文案逐字保留。
- **启动/停止**：`start_model` 失败写 `MODEL` 错误日志；停止保留 `stop_expected` 等退出监控消费；`delete_local_model` 与运行/下载互斥；下载取消保留 `.part`。

### 2.12 安全底线（必须落地，不能只写文档）

1. 任何密码/私钥/token 不落盘、不进日志、不进事件、不进子进程 argv；`redact(s, secrets)` 覆盖明文与引号包裹变体；`dgx_deploy` 所有事件 detail 外发前 `redact`。
2. `token`、`sessions.json` 写 `0600`（Unix）；日志消息不拼密码/token。
3. 401 响应体固定 `{"ok":false,"code":"unauthorized","error":"未登录或会话已过期"}`；不返回堆栈/内部路径；未知命令不泄露内部信息。
4. 登录限速：同 IP 连续 5 次失败后 10s 内一律 429（计数清零/窗口语义照抄 `auth.rs`）；常量时间比较（`hmac.compare_digest`）。
5. 不限制 `Host`（任意 IP/域名/反代均可）；`--no-auth` 启动横幅必须打印警告（文案照抄 `adm-server/src/lib.rs`）。
6. 静态路径防穿越；`--web-dir` 读盘 canonicalize 校验；`test_ui` 代理只允许同源路径，128 MiB 上限。
7. SSH 密码路径首次连接信任主机密钥但不持久化 known_hosts；`ssh`/`scp` 密钥路径保持原 OpenSSH 选项（BatchMode/ConnectTimeout=5/StrictHostKeyChecking=accept-new/ServerAliveInterval=15）；连接/认证 10s 超时、命令整体超时、退出前断开。
8. 禁止 `shell=True` 拼接不可信输入；所有 shell 字符串先用现有 `sh_quote` 等价实现转义。

---

## 3. 技术栈与工程配置

| 项 | 规格 |
|---|---|
| Python | `requires-python = ">=3.11"`（CI 3.12，开发机 3.13 已验证） |
| 包管理 | **uv**：`pyproject.toml` + `uv.lock`（提交锁文件）；命令一律 `uv run …` / `uv sync --frozen` |
| Web | **FastAPI** + **uvicorn[standard]**；SSE 用 `StreamingResponse` 手写（不用 `sse-starlette`，避免帧格式偏差）；不引入 GZip 中间件 |
| 模型 | **pydantic v2**：`model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")`（仅 RPC 参数壳）；嵌套 Settings 模型不加 camel 别名 |
| HTTP 客户端 | **httpx**（异步流式；显式 `trust_env=False` 或按配置 `proxy=`） |
| SSH | 密钥路径走系统 `ssh`/`scp` 子进程；密码路径用 **asyncssh** |
| 系统 | **psutil** + `nvidia-smi`/`docker` 子进程 |
| CLI | **typer**（Click）；入口 `adm = "adm.cli.main:main"`（另保留 `adm-dgxSpark` 兼容入口） |
| 测试 | **pytest** + **pytest-asyncio**（`asyncio_mode = "auto"`）；HTTP 测试用 `httpx.AsyncClient(transport=ASGITransport(app=...))` |
| 打包 | **hatchling** wheel；入口点 + 资源 `force-include`（见下） |

`pyproject.toml` 基线（依赖版本下限可升、不可降，最终以 `uv.lock` 为准）：

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "adm-dgxSpark"
version = "1.0.9"
description = "ADM-BE 大模型部署控制台（Python + FastAPI）"
requires-python = ">=3.11"
dependencies = [
  "fastapi>=0.115,<1",
  "uvicorn[standard]>=0.32,<1",
  "pydantic>=2.9,<3",
  "httpx>=0.27,<1",
  "asyncssh>=2.16,<3",
  "psutil>=6,<8",
  "typer>=0.12,<1",
]

[project.scripts]
adm = "adm.cli.main:main"
adm-dgxSpark = "adm.cli.main:main"

[dependency-groups]
dev = ["pytest>=8", "pytest-asyncio>=0.24"]

[tool.hatch.build.targets.wheel]
packages = ["src/adm"]

[tool.hatch.build.targets.wheel.force-include]
"web" = "adm/_assets/web"
"assets/test-ui" = "adm/_assets/test-ui"
"scripts/docker/dsv41-tensorfold/seccomp-io-uring.json" = "adm/_assets/dsv41-tensorfold/seccomp-io-uring.json"
"scripts/docker/dsv41-tensorfold/vision" = "adm/_assets/dsv41-tensorfold/vision"
"scripts/docker/dsv41-tensorfold/ref-bundle" = "adm/_assets/dsv41-tensorfold/ref-bundle"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**资源加载器（唯一入口，`adm/resources.py`）**：

```python
def read_asset(group: str, rel: str) -> bytes: ...
def list_assets(group: str, rel_dir: str) -> dict[str, bytes]: ...
```

- `group ∈ {"web", "test-ui", "dsv41-tensorfold"}`。
- 解析顺序：已安装 wheel 的 `importlib.resources.files("adm") / "_assets" / group` → 若不存在则回退源码树路径（`repo_root()/web`、`repo_root()/assets/test-ui`、`repo_root()/scripts/docker/dsv41-tensorfold`）。禁止依赖 cwd；`--web-dir` 走的磁盘读取独立于加载器。
- 所有内嵌读取点（`static_files`、`test_ui`、`tensorfold`、`tensorfold_ref_bundle`）只调用此模块。

---

## 4. 目标结构与接口约定

```
pyproject.toml / uv.lock
src/adm/
  __init__.py               # VERSION（从 importlib.metadata 或 _version.py）
  __main__.py               # python -m adm → cli.main
  errors.py                 # AppError 层级
  resources.py              # 内嵌资源加载器
  state.py                  # AppState（全部互斥状态/锁）
  ctx.py                    # Paths / EventBus / Ctx
  lifecycle.py              # cleanup_processes
  core/
    config.py types.py logger.py
    platform.py docker_perm.py proxy.py download.py
    ssh.py ssh_pw.py container_exit.py lossy_lines.py
  pages/
    index.py hardware.py settings.py model_list.py
    dgx_deploy.py comfyui.py tensorfold.py tensorfold_ref_bundle.py
  server/
    app.py router.py rpc.py auth.py events.py static_files.py test_ui.py
  cli/
    main.py client.py doctor.py
    commands.py             # serve/status/model/config/logs/token/service 实现
assets/test-ui/              # 由 crates/adm-server/ui/ 迁入（内容逐字节不变）
web/                         # 不动
scripts/docker/              # 不动
tests/
  conftest.py unit/ contract/ fixtures/
```

入口函数映射：`adm = adm.cli.main:main`（另保留 `adm-dgxSpark` 兼容入口）；`python -m adm` 等价。

### 4.1 `errors.py`

```python
class AppError(Exception):
    code: str = "internal"
    status: int = 500

class InvalidInput(AppError): code = "invalid_input"; status = 400
class NotFound(AppError): code = "not_found"; status = 404
class Conflict(AppError): code = "conflict"; status = 409
class Cancelled(AppError): code = "cancelled"; status = 499
```

- 文案保持 Rust `AppError` 的中文原文（前端会展示）。
- FastAPI 全局异常处理器：`AppError` → `JSONResponse({"ok": False, "code": e.code, "error": str(e)}, status_code=e.status)`；未捕获异常 → 500 `{"ok":false,"code":"internal","error":...}`（不泄露堆栈，写 ERROR 日志）。
- 迁移占位 `NotImplemented` 单独类：`code="not_implemented"`、`status=501`，仅出现在 `rpc.py` 的占位表。

### 4.2 `ctx.py` / `state.py` / `events.py`

```python
@dataclass(frozen=True)
class Paths:
    data: Path; models: Path; logs: Path; config: Path
    @classmethod
    def resolve(cls) -> "Paths": ...

class EventBus:
    def publish(self, topic: str, payload: dict) -> None: ...      # 同步、绝不阻塞
    def subscribe(self, maxsize: int = 512) -> asyncio.Queue: ...
    def replay_since(self, last_id: int) -> list[tuple[int, str, dict]]: ...

@dataclass
class Ctx:
    state: AppState
    paths: Paths
    version: str
    bus: EventBus
    def emit(self, topic: str, payload: dict) -> None: ...
    def subscribe(self) -> asyncio.Queue: ...
```

- `EventBus.publish`：分配全局递增 `id`（从 1 起）；追加 `(id, topic, payload)` 到 `deque(maxlen=512)`；对每个订阅队列 `put_nowait`，遇 `QueueFull` 先 `get_nowait()` 丢弃最旧再 `put_nowait`；队列关闭/异常吞掉；同步函数不得 `await`。
- `AppState` 字段与锁一一对应（用常规字段 + `asyncio.Lock`，见 §6.6）；`StartGuard`/`StopGuard` 用 `contextmanager`/`try-finally` 等价实现（`StartGuard` 无论正常/异常都 `end_start()`；`StopGuard` 异常才清 `stop_expected`，正常路径 `disarm()` 保留标记）。
- `lifecycle.cleanup_processes(ctx)`：停止运行容器/杀进程树/取消后台任务（逐行对照 `lifecycle.rs`）。

### 4.3 `server/app.py` 与 lifespan

- `create_app(ctx, auth, opts) -> FastAPI`：注册路由、异常处理器、无 GZip/无请求超时中间件（仅 auth 依赖）。
- 启动顺序（对齐 `adm-server/src/lib.rs::serve`）：`Paths.resolve()` → `logger.init()` → 构造 `ctx` → `test_ui.set_ctx(ctx)` → `Auth.load(data, opts)` → 静态源初始化（`--web-dir` 校验）→ 绑定端口 → `test_ui.set_main_port(port)` → 打印横幅 → 写 `adm.pid` → 启动 docker 权限自检任务（等价 `startup_ensure_docker_permission`，`--no-auto-permission` 语义照搬当前实现）→ 运行 uvicorn。
- 端口绑定失败：写 ERROR 日志（`SERVER`/`serve.bind_failed`）→ 返回 `PORT_IN_USE|...`（文案照抄 `lib.rs`）→ CLI 退出码 3。
- 关闭：收到 SIGINT/SIGTERM → 触发优雅退出，限时 10s 等待（SSE 长连接可被强断）→ **finally 无条件** `cleanup_processes(ctx)` → 删除 `adm.pid` → 写 `serve.stop` 日志。实现方式：`uvicorn.Server` 自己注册信号（`loop.add_signal_handler`，Windows 回退 `signal.signal`），用 `server.should_exit = True` 触发，外层 `wait_for(..., 10)`，超时 `server.force_exit = True`/取消任务；确保清理函数不在 lifespan 异常路径被跳过。

### 4.4 `server/rpc.py`

```python
COMMANDS: dict[str, Callable[[Ctx, BaseModel], Awaitable[Any]]] = { ... }  # 恰好 40 项
AUTH_LOGGED: frozenset[str] = ...  # 照抄 rpc.rs::LOGGED_ACTIONS
```

- 参数模型类名形如 `DownloadModelArgs`，继承公共基类（`alias_generator=to_camel, populate_by_name=True, extra="ignore"`，每个字段带默认值，行为对齐 Rust `#[serde(default)]`）。`save_settings` 的 `settings: Settings | None = None` 并在 handler 中按"缺失"返回 400。
- 解析流程：空 body → 默认模型；否则 `model_validate_json`（等价 serde 严格类型/忽略多余字段）；失败 → `InvalidInput(f"参数解析失败: {e}")`。布尔/整数字段类型不符要报 400（不得静默 `bool("false")`）。
- 分发：`cmd not in COMMANDS` → `NotFound(f"未知命令: {cmd}")`；否则调用 handler，统一包 `{"ok": True, "data": data}`，`allow_nan=False`。
- 日志：`should_log_rpc(cmd, status)` 与 `log_rpc` 逻辑、消息格式、`extra` 字段照抄 `rpc.rs`；IP 取请求对端地址（`request.client.host`；不信任任意 `X-Forwarded-For`，与现 `ConnectInfo` 行为一致）。
- 请求体大小限制：仅 `/api/rpc/*` 用中间件/读取检查限制 8 MiB；`/test-ui` 代理单独 128 MiB。

### 4.5 `server/auth.py`

- `Auth.load(data: Path, opts)`：优先级与生成/回写规则见 §2.6；`sessions` 内存字典 + `sessions.json` 持久化；`fails: dict[ip, tuple[count, last_fail_monotonic]]`。
- 函数：`session_valid(headers) -> bool`、`bearer_valid(headers) -> bool`、`is_authed(headers) -> bool`（=`no_auth or session_valid`，静态用）、`require` 依赖/中间件（`no_auth or session_valid or bearer_valid`，否则 401 JSON）。
- 登录 handler：body `{"token": ...}`；常量时间比较；失败计数/429 窗口与清空语义照抄 `auth.rs::login`；成功创建 `sid`、保存会话、写 `Set-Cookie`、写 AUTH 日志（**不记录 token**）。
- 退出 handler：移除会话/清 cookie（照抄 `auth.rs::logout`）。

### 4.6 `server/static_files.py`、`server/test_ui.py`

- `LOGIN_HTML` 字符串逐字节搬入（`static_files.rs` 常量），不重写样式。
- `serve_static` 逻辑按 §2.7；`test_ui.py` 按 §2.8，函数与 Rust 一一对应：
  - `handle_any(request) -> Response`
  - `strip_prefix(path, prefix) -> str`
  - `proxy_to_model(request) -> Response`
  - `normalize_chat_request(body: bytes) -> tuple[bytes, bool]`
  - `take_record(buf) / process_record(record, state) / live_timings(state) / build_timings_record(state) / sse_timings_stream(...)`
  - `start(port) -> int` / `stop()` / `set_target(port)` / `set_ctx(ctx)` / `set_main_port(port)`

### 4.7 `pages/model_list.py` 关键函数锚点（施工时逐函数读原文再移植）

| Rust 函数（行号） | 职责 |
|---|---|
| `scan_local_models` (54)、`scan_part_files` (105)、`expand_shard_urls` (158)、`parse_repo_entry` (225)、`fetch_model_list` (271) | 扫描与清单解析 |
| `download_model` (315)、`finish_model_download` (519)、`hfd_download_repos` (581)、`hfd_run_with_resume` (855)、`hfd_download_one` (937)、`ensure_aria2c` (1153)、`ensure_hfd_script` (1239)、`hfd_poll_progress` (1337)、`hfd_scan_dir` (1390)、`glob_match` (1417)、`matches_include_patterns` (1444) | 下载、断点续传、ModelScope/hf-mirror/hfd 回退、进度事件、取消 |
| `hfd_group_alive` (1482/1496)、`stop_hfd_process_group_gracefully` (1501)、`kill_hfd_process_group` (1459) | 进程组停止（Unix/Windows 两套实现都要搬） |
| `pull_image_if_configured` (1613)、`check_docker_env` (1657)、`pull_docker_image_inner` (1746)、`pull_image` (2280)、`ensure_image_tag` (2425)、`pump_pull_stream` (2076)、`strip_ansi` (1977)、`split_layer_line` (2012)、`progress_fraction` (2062) | 拉镜、PTY/非 PTY 解析、进度事件 |
| `load_multi_node_config` (2573)、`validate_multi_node` (2588)、`resolve_extra_mounts` (2653)、`probe_remote_extra_mounts` (2712)、`detect_local_iface` (2745)、`detect_remote_iface` (2763)、`build_container_env_args` (2785)、`build_common_docker_prefix` (2857)、`push_vllm_args` (3044)、`push_sglang_args` (3096)、`push_vllm_flags` (3123)、`build_multi_node_head_args` (3159)、`build_head_vllm_exec_args` (3203)、`build_multi_node_worker_args` (3383)、`multi_container_name` (3427) | 参数拼装（顺序即行为）+ 多机命令 |
| `stop_remote_containers` (3432)、`start_multi_node` (3478)、`start_comfyui_docker` (4359)、`start_vllm_docker` (4715)、`start_sglang_docker` (5095)、`start_model` (5462)、`start_model_inner` (5487)、`stop_model` (5607) | 引擎启停（五条路径） |
| `delete_local_model` (5714)、`get_model_status` (5745)、`get_downloading_models` (5781)、`get_downloading_phases` (5785)、`cancel_download` (5792)、`spawn_ready_probe` (1550)、`engine_api_alive` (4271)、`collect_exit_and_notify` (4295) | 状态、探测、退出监控 |

关键行号仅供定位；**以读到的函数完整体为准**。

---

## 5. 源文件 → 目标模块映射（逐文件职责）

| Rust 源（行数） | Python 目标 | 必读/照搬要点 |
|---|---|---|
| `adm-core/src/lib.rs`、`ctx.rs`(93)、`app_state.rs`(200)、`lifecycle.rs`(112) | `adm/ctx.py`、`state.py`、`lifecycle.py` | `Ctx`/`Paths`/`EventBus`；`AppState` 字段与守卫语义（含单测 `app_state.rs:182`）；`cleanup_processes` |
| `common/error.rs`(106) | `errors.py` | 异常层级/文案/状态码 |
| `common/config.rs`(39) | `core/config.py` | `ADM_DATA_DIR` 优先；Linux data_local_dir；Windows exe 目录 |
| `common/types.rs`(317) | `core/types.py` | 所有 `Serialize/Deserialize` 类型与默认值；`dual_rail`/`rail2_ip_*`/`dist_init_port` 默认；单测 `types.rs:277`（`multi_node_dist_init_port_normalized` 等） |
| `common/ssh.rs`(338)、`ssh_pw.rs`(166) | `core/ssh.py`、`ssh_pw.py` | 校验函数正则；`ssh_command_tokio`/`scp_command_tokio`/`ssh_run`/`ssh_run_blocking`/`probe_script`/`quote_remote_path`/`sh_quote`/`stop_container_script`/`start_container_script`/`start_worker_script` 字符串逐字照搬；`ssh_pw_run(_stdin)` 用 asyncssh（10s 连接/认证超时、`inactivity_timeout`、stdin 写完 EOF、超时断开、`redact`） |
| `utils/platform.rs`(612)、`docker_perm.rs`(429) | `core/platform.py`、`docker_perm.py` | `docker_cmd`/`docker_cmd_tokio`/`docker_shell_prefix`/`create_hidden_command`/`spawn_detached`/`kill_process_tree`/`kill_process_by_name`/`local_ipv4s`/`get_gpu_info`/`probe_local_docker_perm`/`pkexec_fix_docker_permission`/`startup_ensure_docker_permission`；`DockerPerm` 解析/分类/修复命令与单测（`platform.rs:589`、`docker_perm.rs:291`） |
| `utils/logger.rs`(684)、`lossy_lines.rs`(69)、`container_exit.rs`(186)、`utils/log.rs`(29) | `core/logger.py`、`lossy_lines.py`、`container_exit.py` | JSONL schema/读取尾部/转换/清理/单测（`logger.rs:535`、`lossy_lines.rs:47`、`container_exit.rs:156`）；容器退出诊断 |
| `utils/download.rs`(258)、`proxy.rs`(87) | `core/download.py`、`core/proxy.py` | 断点续传/`file_allocated_bytes`/取消；代理读取、脱敏、`build_download_http` 镜像策略 |
| `pages/index.rs`(35)、`hardware.rs`(119) | `pages/index.py`、`hardware.py` | `SystemInfo` 字段与 `HardwareInfo`（camelCase 输出） |
| `pages/settings.rs`(1147) | `pages/settings.py` | 20 命令；`save_settings` 写锁+写文件+fsync；`read_log` 尾部读取；`get/save_docker_mirror_config`、`get/save_docker_proxy_config`、`install_daemon_json_and_restart`；`multi_node_probe`、`ensure_ssh_key`、`push_image_to_remote`、`sync_model_to_remote` 流式进度（`SYNC` tag）；`open_log_dir` 返回路径；`fix_docker_permission`；`logout_current_user` 返回 409 |
| `pages/model_list.rs`(5886) | `pages/model_list.py` | 见 §4.7 锚点表；参数构造/事件字段/进度计算全部逐函数照搬 |
| `pages/dgx_deploy.rs`(1533) | `pages/dgx_deploy.py` | 入口 `dgx_deploy_run`(247)、`validate_input`(309)、`step1_ssh_key`(347)、`step2_iface`(560)、`netplan_yaml`(687)、`apply_netplan`(709)、`restore_one`(860)、`need_netplan`(895)、`step3_netplan`(932)、`step4_ping`(988)、`rollback_both`(1082)、`step5_docker`(1181)、`step6_group`(1232)、`step7_writeback`(1338)、`sudoize`/`base64_of`/`run_sudo`(190-246)、单测 `867` 起（`parses up ifaces`/`same up set`/`netplan`/`validate_rail2_ip` 等）；事件 `dgx-zero-deploy` 的 `step/phase/detail` 全量照抄 |
| `pages/comfyui.rs`(302) | `pages/comfyui.py` | `comfyui_setup_status`、`pull_comfyui_image`、`resolve_expected_files`、`inspect_expected_weights`、`inspect_dir_heuristic`、`scan_dir_counts`、`sidecar_path`、`image_exists_locally` |
| `pages/tensorfold.rs`(5765)、`tensorfold_ref_bundle.rs`(679) | `pages/tensorfold.py`、`tensorfold_ref_bundle.py` | 常量/基线 env、准备流水线（幂等 0..=5）、镜像标识校验、双机启停、日志转发/看门狗/存活监控任务、双轨探测降级、Engram 下载校验；`SECCOMP_JSON`/`VISION_FILES`/`REF_FILES`/`SHA256SUMS` 改经 `resources.read_asset` 读取（文件清单与字节内容必须全量覆盖；含单测 `tensorfold.rs:5215`） |
| `adm-server/src/lib.rs`(224)、`router.rs`(55) | `server/app.py`、`router.py` | 启动/横幅/pid/信号/`ServeOptions`；路由顺序 |
| `adm-server/src/rpc.rs`(526) | `server/rpc.py` | 40 命令注册表/参数模型/错误/留痕日志（`LOGGED_ACTIONS`、`should_log_rpc`、`log_rpc`） |
| `adm-server/src/auth.rs`(329) | `server/auth.py` | token/session/cookie/Bearer/限速（逐行照搬，含 `session_info`/`logout` JSON 形状） |
| `adm-server/src/events.rs`(158) | `server/events.py` | 环形缓冲/订阅/重放/心跳/SSE 头 |
| `adm-server/src/static_files.rs`(167) | `server/static_files.py` | 登录页 `LOGIN_HTML`、静态读取、SPA 回退、MIME |
| `adm-server/src/test_ui.rs`(887) + `ui/*` | `server/test_ui.py` + `assets/test-ui/` | 见 §2.8/§4.6；单测 `test_ui.rs:587` 起（`normalizes_legacy_llama_ui_chat_request`、`respects_explicit_chat_token_limit`、`static_assets_and_proxy_work`、`falls_back_to_running_state_when_not_bound`、`proxy_without_model_returns_503`） |
| `adm-cli/src/main.rs`(683)、`client.rs`(111)、`doctor.rs`(139) | `cli/main.py`、`client.py`、`doctor.py`、`commands.py` | 全部子命令/参数/输出/退出码/发现/日志；`doctor` 采集项 |

---

## 6. 关键机制实现规范（必须按此写，不自行设计）

### 6.1 事件总线与 SSE

```python
# 帧编码（逐字节）
f"id: {seq}\nevent: {topic}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False)}\n\n".encode("utf-8")

# SSE 响应头
headers = {
    "content-type": "text/event-stream",
    "cache-control": "no-cache",
    "x-accel-buffering": "no",
}
```

- 生成器每轮 `await asyncio.wait_for(queue.get(), timeout=15.0)`：超时发 `b": ping\n\n"`；收到 `None` 退出；客户端断开（`await request.is_disconnected()` 或 `CancelledError`）→ `finally` 把该队列从 bus 订阅集合移除。
- 重放：连接建立时读取 `Last-Event-ID` header（整数），先输出满足 `replay_since` 的帧（同样经过 `topics` 过滤与 `included(topics, topic)`），再进入实时循环。
- `topics` 解析：`None` 表示缺省（排除 `model-log`）；否则集合；`included = ("all" in set) or topic in set`。
- `events.rs` 的 `publish` 调用点为 `Ctx.emit` 一处；`model_log` 写盘后调用 `ctx.emit("model-log", {...})`。**禁止在事件回调/发布里做 I/O 阻塞**。

### 6.2 RPC 参数模型与响应

```python
class _RpcArgs(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

class DownloadModelArgs(_RpcArgs):
    model_id: str = ""
    model_files: list[str] | None = None
    vllm_image: str | None = None
```

- 每个模型字段默认值必须与 Rust `Default::default()` 等价；嵌套 `Settings`/`LaunchParams` 使用 `extra="ignore"` + 各自默认值（`LaunchParams` 默认见 `types.rs`）。
- `save_settings` 缺失 `settings`（含显式 `null`）→ 400 `{"ok":false,"code":"invalid_input","error":"缺少 settings"}`，不得走模型默认值蒙混通过。
- 响应序列化：先用 pydantic 模型转 dict（`by_alias` 按 Rust 输出结构：RPC 返回结构如 `SystemInfo`/`Hw*`/`ModelStatus` 用 camelCase；`Settings` 返回 snake_case，与 Rust serde 序列化一致），再 `JSONResponse(content, status_code=...)`，禁止 NaN。
- 参数解析错误信息尽量保持 `参数解析失败: ...` 前缀（前端展示通用水合；测试允许细节文本不同但 code/status 必须一致）。

### 6.3 并发、锁与守卫

| Rust 状态 | Python 实现（规则） |
|---|---|
| `Mutex<T>` 短临界区 | 常规属性 + 对应 `asyncio.Lock`；**只包读写，绝不在持锁期间 `await` 长操作**（启动/下载/拉镜/SSH 在锁外执行）；复制值出锁（如 `model_id = state.running_model_id`） |
| `config_write_lock` | `asyncio.Lock`；`save_settings` 持锁完成 read-modify-write + fsync |
| `start_in_progress` + `StartGuard` | `async with` 守卫；进入前 `try_begin_start()` 失败 → `Conflict("模型正在启动中...")`（文案照抄现实现）；退出无条件 `end_start()` |
| `stop_expected` + `StopGuard` | 进入停止前设 `stop_expected=model_id`；异常路径清除；正常路径保留给退出监控消费（`take_stop_expected` 精确到 model_id） |
| `pulling_images`/`download_cancel` | `set[str]`/`dict[str, asyncio.Event 或 bool]` 均加锁；镜像与权重互斥条件与原代码一致 |
| `tensorfold_busy`/watchdog/tasks/liveness | 字段保留；后台任务用 `asyncio.Task` 引用；shutdown 统一 cancel + await（吞 `CancelledError`）；看门狗等保存 task 句柄并支持取消 |
| `sys: Mutex<System>`（sysinfo） | 每请求 `psutil` 采样（CPU 使用率用 `psutil.cpu_percent(interval=None)` 或对照原语义，缓存一次），结果与 Rust 字段一致 |
| 退出监控/探测任务 | `asyncio.create_task` 登记；`finally` 取消；不留下未消费的异常；与现 `collect_exit_and_notify`/`spawn_ready_probe` 语义一致 |

### 6.4 子进程 helper（`core/platform.py` 或 `core/proc.py`）

```python
async def run_exec(
    argv: list[str], *, timeout: float | None = None, timeout_msg: str = "",
    env: dict[str, str] | None = None, cwd: Path | None = None,
    stdin: bytes | None = None,
) -> tuple[bool, str, str]: ...
```

- 一律 `asyncio.create_subprocess_exec`（列表参数，**禁止 `shell=True`**；需要 shell 的现成脚本串按原样作为 `sh -c` 的单个参数或直接 `exec` 原脚本的等价 argv，逐函数核对）；`start_new_session=True`（Unix）以便整组终止。
- 超时：Unix `os.killpg` SIGTERM → 短等待 → SIGKILL；Windows `taskkill /T /F /PID`；超时返回/抛出文案与 Rust 一致（`"SSH 连接 {} 超时（{}s）"` 等）。
- 流式输出（拉镜/推镜像同步/日志行）：按行读取，`errors="replace"` 等价 lossy；保留 ANSI 清洗（`strip_ansi`）、进度解析与节流事件逻辑。
- 环境变量注入：按 Rust 现逻辑（代理、`docker_cmd` 的免密 sudo/sg shim 前缀等）逐处核对；不要继承额外环境导致行为偏差。

### 6.5 下载、拉镜与取消

- `download_model`：全局/模型锁（`pulling_images` 互斥）→ 解析 `model_download_files`（两种条目不可混用，规则同 `parse_repo_entry`/`expand_shard_urls`/`glob_match`）→ 代理与镜像策略（`proxy.py::build_download_http`：有代理 → Direct，否则 HfMirrorFirst）→ hfd/aria2c 流程（`ensure_aria2c`/`ensure_hfd_script`/`hfd_run_with_resume`/`hfd_download_one`，ModelScope 直连优先回退 hf-mirror/hfd，分片大小校验）→ 进度轮询与事件（字段照抄 `model_list.rs` emit 点）→ 取消（`asyncio.Event`/flag + 杀进程组 + 保留 `.part` + `cancelled` 499 与事件）→ `finish_model_download` 拉镜像（`engine_image` 优先 / `vllm_image`，`pulling_images`）。
- `pull_image`：`docker pull` 的 PTY（`script` 可用时）与非 PTY 双路径、`pump_pull_stream` 进度解析、`ensure_image_tag`、`model-pull-progress` 事件。PTY 探测函数（`script_pty_available`/`pull_tty_mode`）Unix/Windows 分支照搬。
- 其它引擎启动**只预检镜像存在**（`docker_image_exists` 等价）；TensorFold 例外：prepare 步骤 1 / start 在本机缺失时按 `engine_image` 调 `pull_docker_image`。
- `stop_model`：`docker stop`/`kill` 容器或杀运行进程树，设置 `stop_expected`，事件与日志照抄；`delete_local_model` 检查运行/下载状态并互斥。

### 6.6 日志实现细则

- 路径：`get_log_dir` 规则见 §2.6；文件名 `today_str()`（本地日期）；写 `os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)` → `os.write(fd, (json_line + "\n").encode("utf-8"))` → `os.close`；任何异常吞掉（不打印到主流程）。
- `ts`：`datetime.now().astimezone().isoformat(timespec="milliseconds")`（含毫秒与时区偏移，如 `2026-12-18T10:20:30.123+08:00`）；`ensure_ascii=False`、`separators=(",", ":")`（紧凑单行）。
- `classify_tag`：逐分支照搬（VLLM/SGLANG/COMFYUI/TENSORFOLD、DOCKER、MODEL、DOWNLOAD、SYNC、DGX、PROXY、PERMISSION、SERVER、RPC、AUTH、WEB、CLI、APP、其余 general/core）。
- API 与写点映射：
  - `web_event(level, category, tag, message, extra)`：RPC 留痕/服务启动退出/登录退出/权限修复通知（`source=web`，`tag` 传 `"RPC"`/`"AUTH"`/`"SERVER"` 等）。
  - `cli_event(level, message, extra)`：`source=cli`、`category=cli`、`tag=cli` 或照抄现实现。
  - `write_log(level, tag, message)`：按 `classify_tag` 得 source/category（`source=core` 等，照抄现实现）。
  - `web_log(level, tag, message)`：`source=web`（前端上报），`tag` 保留，category 按 `classify_tag` 或现实现。
  - `model_log(ctx, model_id, level, tag, line, source)`：`source=docker`、`category=classify_tag(tag).category`、`stream=source`、`model_id`；写盘后 `ctx.emit("model-log", {"model_id": model_id, "line": line, "source": source})`。
- 读取：`read_log`（格式化文本/尾部 2MB/5000 行等现实现）、`read_log_raw`（原样 JSONL + legacy 转换）、`list_log_dates`（新旧文件并集规则照抄）、`clear_all_logs`（规则照抄）、`cleanup_old_logs`（7 天）、`open_log_dir` 只返回路径字符串。
- 测试：`tests/unit/test_logger.py` 搬运 `logger.rs:535` 起用例（jsonl 行解析、tag 分类、legacy 转换、日期列表、清理、读写）；`test_lossy_lines.py`、`test_types.py`、`test_platform.py`、`test_docker_perm.py`、`test_app_state.py`、`test_container_exit.py` 同步搬运。

### 6.7 test_ui 状态机（移植验收重点）

按 `test_ui.rs:236-506` 逐函数翻译，不重新推导公式：

- `normalize_chat_request(body: bytes) -> tuple[bytes, bool]`：解析 JSON；仅当 body 是对象且路径为 chat 请求时处理；`stream_options.include_usage = true`（缺省建对象，已有则只改 `include_usage`）；不改动其他字段（保留 `max_tokens`/`max_completion_tokens` 及显式限制）；保持原 JSON 若无需修改（返回 `changed=False` 原样透传）。返回 `allow_nan=False` 序列化。
- `take_record`：按 SSE 记录边界（空行）切分，保留不完整尾部到下次；识别 `data:` 行。
- `process_record(record, state: SseTimingsState)`：解析 JSON data；记录首 token 时间、usage（`prompt_tokens`、`completion_tokens`、`prompt_tokens_details`、`completion_tokens_details`、`total_tokens` 等，照抄字段）；判定 `[DONE]`；返回动作（原样/替换/追加）。
- `live_timings`/`build_timings_record`：按 Rust 公式与键名生成 `timings` 对象；在原始 `[DONE]` 记录**前**输出；首 token 计时用单调时钟。
- `sse_timings_stream`：包装上游响应字节流，原样透传非聊天请求；仅在 chat 流式响应中懒初始化状态。
- 代理 requests/responses：剔除 hop-by-hop 头（`connection`、`keep-alive`、`proxy-*`、`transfer-encoding`、`upgrade`、`te`、`trailer` 等，按 `proxy_to_model` 现实现）；保留状态码/关键响应头（`content-type`、`cache-control` 等，照抄）；上游连接错误 → 502/503 按现实现（读 `proxy_to_model` 的 `map_err` 与 `json_error` 调用点）。

### 6.8 CLI 与服务生命周期

- Typer 应用：`no_args_is_help=False` 且无子命令时执行 `serve` 默认（对齐 `Cli.cmd.unwrap_or(Serve(Cmd::serve 默认))`）。`app.command(name=...)` 名称与现 CLI 完全一致；`model`/`config`/`service` 为子 Typer（`model list/start/stop/download/cancel` 等参数/短选项 `-f` 照抄）。
- 启动日志：`main` 进入即按 `cmd_meta` 写 `cli_event("INFO", f"adm {label} 开始", extra={command, phase:"start", model_id})`；结束写 `退出 code=…（…ms）`；`logs`/`version` 跳过；退出码由各命令返回并 `sys.exit(code)`。
- `serve`：先写开始日志；`--open` 延迟 ~400ms 用 `webbrowser.open`/等价方式打开 `http://127.0.0.1:<port>/`（尽力而为）；启动失败 `PORT_IN_USE` → 3，其他 → 1，横幅/错误文案照抄 `main.rs` 与 `lib.rs`。
- `status/model/...`：`client.detect()` 读 `adm.pid` + `/api/health`（2s）→ 有则 `httpx` POST RPC（Bearer，无总超时）；无则退出 4（日志记录 `service_unavailable`）；`--json` 输出 `data` 单行 JSON；RPC 失败输出 `error` 并退出 1（HTTP 401 → 5）。具体映射逐行读 `main.rs::report/fail/model/status`。
- `config get/set`、`logs`、`token`、`doctor`、`service` 直接本地实现（不依赖服务）；`service install/uninstall` 需 root 检查行为照抄 `main.rs::service/is_root/users_is_root`。
- `doctor` JSON/文本输出字段逐字搬运 `doctor.rs`；`run` 失败条件用 docker 命令行与解析。

### 6.9 资源与打包校验

- `assets/test-ui/` 由 `crates/adm-server/ui/` 迁入（`index.html`、`style.css`、`app.js`，**内容逐字节不变**；P5 删 Rust 前保留原路径或删除需确认无其它引用）。
- `tensorfold_ref_bundle.py` 的 `REF_FILES`（路径 → 文件）按 `tensorfold_ref_bundle.rs` 的 `include_bytes!` 清单生成静态列表（运行期经 `resources.read_asset("dsv41-tensorfold", "ref-bundle/...")` 读取；`SHA256SUMS` 同步）；`tensorfold.py` 的 `SECCOMP_JSON`/`VISION_FILES` 同样经 `read_asset` 读取。
- `tests/unit/test_resources.py`：源码模式（可编辑安装）与 `uv build` 后安装 wheel 两种环境都要能读到全部资源，且校验关键文件哈希与仓库源文件一致（如 `seccomp-io-uring.json`、`SHA256SUMS`、`web/index.html`、`assets/test-ui/app.js`）。

---

## 7. 测试规格

### 7.1 单元测试搬运对照

| Rust 测试位置 | Python 测试文件 | 必备用例（不限于） |
|---|---|---|
| `crates/adm-core/src/app_state.rs:182` | `tests/unit/test_app_state.py` | 启停守卫、互斥集合、`stop_expected` 消费 |
| `common/types.rs:277` | `tests/unit/test_types.py` | `multi_node` 默认值/`dist_init_port` 归一化/配置序列化往返 |
| `utils/container_exit.rs:156` | `tests/unit/test_container_exit.py` | 退出原因分类/诊断文案 |
| `utils/docker_perm.rs:291` | `tests/unit/test_docker_perm.py` | `parse_probe`/`classify`/`needs_fix`/`can_apply_without_logout`/`fix_script`/`verify_script`/`valid_user`/`describe` |
| `utils/logger.rs:535` | `tests/unit/test_logger.py` | jsonl 写入/读取、legacy 转换、tag 分类、日期列表、清理、`format_jsonl_line` |
| `utils/lossy_lines.rs:47` | `tests/unit/test_lossy_lines.py` | 非法 UTF-8 行读取 |
| `utils/platform.rs:589` | `tests/unit/test_platform.py` | 脚本/命令构造、GPU/内存解析、进程树相关 |
| `pages/dgx_deploy.rs:1364` | `tests/unit/test_dgx_deploy.py` | up 网口解析、集合相等、`netplan_yaml`、`validate_rail2_ip`、`sudoize/base64`、`redact` |
| `pages/model_list.rs:5809` | `tests/unit/test_model_list.py` | 清单解析/分片展开/glob、参数拼装（`push_vllm_args`/`push_vllm_flags`/`build_multi_node_*`/`build_container_env_args` 等）、进进度解析、镜像 tag 拆分、多机校验 |
| `pages/tensorfold.rs:5215` | `tests/unit/test_tensorfold.py` | 白名单 env、基线 env、双轨/校验、镜像标识、资源加载 |
| `adm-server/src/test_ui.rs:587` | `tests/contract/test_test_ui.py`（+ unit 状态机） | 请求归一化、`max_tokens` 保留、静态+代理集成、无绑定回退 `running_port`、无模型 503、timings 插入位置/字段 |
| 新增 | `tests/unit/test_ssh.py`、`test_proxy.py`、`test_download.py`、`test_resources.py` | 校验函数/脚本文本、代理脱敏与策略、续传/取消、资源打包 |

- 单测不允许依赖真实 Docker/GPU/SSH 网络；外部命令用临时 PATH shim 或 monkeypatch `create_subprocess_exec` 捕获 argv 断言。

### 7.2 契约测试（`tests/contract/`）

- 路由/鉴权：未登录 RPC 401 JSON；登录页/首页/静态 401；登录成功 cookie 属性；5 次失败 429；`--no-auth` 放行；未知 RPC 404；非法 JSON 400；`save_settings` 缺 settings 400；`logout_current_user` 409；`/api/unknown` 404 JSON。
- 40 命令参数矩阵：每命令至少 1 个合法请求可到达 handler（用 mock 核心依赖）、缺参默认值、多余字段忽略、类型错误 400。
- SSE：默认 topics 不含 `model-log`；显式 `topics=model-log` 才收到；`Last-Event-ID` 重放仅状态类；512 历史容量；`id` 单调；15s 心跳（monkeypatch 时钟/缩短间隔测试，不改生产 15s）；慢客户端队列满丢旧帧。
- 响应 JSON 单项校验：`get_hardware_info`/`get_system_info`/`load_settings` 字段名与类型（camelCase vs snake_case）。

### 7.3 差分测试（以 Rust 版为参考实现，P0 起搭架子，P1–P4 每阶段扩充）

- 隔离：两版各自独立 `ADM_DATA_DIR`（`tmp/rust-data`、`tmp/py-data`），端口不同（如 7788/7789）；`--no-auth`；相同 shim PATH（dummy `docker`/`ssh`/`scp`/`nvidia-smi`/`aria2c`/`script` 记录调用并输出固定结果）。
- 归一化：比较前剔除时间戳、pid、耗时、绝对路径前缀、随机 token/session；其余 JSON 按类型严格比较。命令 argv 用例比较**参数数组/脚本文本原文**。
- 用例至少覆盖：40 RPC 各自成功 + 典型失败路径；`start_model` 各 engine 分支（shim 记录 docker/ssh 命令）；`download_model` 假本地 HTTP 源（续传/取消/进度事件序列）；`save_settings` 后 `config.json` 解析值；日志 JSONL 行字段与含义；`dgx_deploy_run` 的脚本/事件序列（shim ssh 在两个假节点上记录）；`tensorfold_prepare` 幂等步骤；CLI 子命令 stdout（规范化后）/stderr/退出码。
- fixture 存放 `tests/fixtures/`，Rust 代码删除后仍作为回归基线保留。

### 7.4 真机/浏览器验收（P5 必做）

见 §10 验收清单；另在目标机（Ubuntu arm64）跑：`uv sync --frozen && uv run pytest -q && pnpm typecheck`。

---

## 8. 安全落地清单（逐项打勾，缺一返工）

- [ ] 密码/私钥/token 不出现在任何日志、事件、argv、异常文本中；`redact()` 覆盖引号变体；`dgx_deploy` 事件 detail 统一 `redact`。
- [ ] `token`、`sessions.json` 权限 `0600`；不存在安全目录穿越（静态、`test_ui`）。
- [ ] 登录常量时间比较；5 次失败 10s 限速 429；`--no-auth` 横幅警告。
- [ ] 错误响应不泄露堆栈/内部命令原文（按现有 UX 需展示的提示保留）。
- [ ] SSH 主机密钥 accept-new 不持久化；连接/认证/命令超时与断开清理。
- [ ] `test_ui` 代理 128 MiB 上限与 hop-by-hop 头过滤；不暴露运行端口直连要求。
- [ ] 子进程无 `shell=True` + 未转义不可信输入。

---

## 9. 任务分解（施工顺序；每项独立可验证）

> 约定：每项结束必须跑「验证」命令与「判据」；不允许跳项。通用门禁 = `uv sync --frozen && uv run pytest -q && pnpm typecheck`（P0-1 锁文件生成后适用）。P0–P3 期间允许其余命令以 501 占位，但占位必须只在 `adm/server/rpc.py` 一处并带 `# P{n}-TODO`。

### P0 骨架与契约骨架（1.5–2 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P0-1 | 建 `pyproject.toml`、`uv sync` 生成 `uv.lock`、`src/adm` 包骨架、`adm/errors.py`、`adm/resources.py`、`__init__.py`（版本 1.0.9）、`__main__.py`、`adm version` | `pyproject.toml`、`uv.lock`、`src/adm/**` | `uv sync` 成功；`uv run adm version` 输出 `adm 1.0.9`；`uv run python -m adm version` 同 |
| P0-2 | 迁移 `types.py`、`config.py`（Paths 与 `data_dir`）与单测 | `core/types.py`、`core/config.py`、`tests/unit/test_types.py` | `uv run pytest -q tests/unit/test_types.py`；`multi_node_dist_init_port_normalized` 等等价用例通过；`ADM_DATA_DIR` 覆盖测试通过 |
| P0-3 | 迁移 `logger.py`、`lossy_lines.py`、`container_exit.py` 与单测 | `core/logger.py`、`core/lossy_lines.py`、`core/container_exit.py`、`tests/unit/test_logger.py` 等 | `uv run pytest -q tests/unit/test_logger.py tests/unit/test_lossy_lines.py tests/unit/test_container_exit.py`；JSONL 行字段/schema/legacy 转换用例通过 |
| P0-4 | `ctx.py`/`state.py`/`events.py` 骨架 + `app.py`/`router.py`/`rpc.py` 骨架（40 命令注册表全 501 占位、未知 404、非法 JSON 400、空 body 默认）+ `/api/health` + `static_files.py`（内嵌/`--web-dir`、登录页、SPA 回退）+ `auth.py` 基础（token 加载、cookie 登录、Bearer、限速按 §4.5） | `ctx.py`、`state.py`、`server/{app,router,rpc,events,static_files,auth}.py`、`errors.py` | `uv run pytest -q tests/contract/test_routes.py tests/contract/test_auth.py`；`uv run adm serve --web-dir web --no-auth --port 7788` 浏览器可打开登录/首页；`curl /api/health` 200；未登录 `GET /` 返回登录页、RPC 401 |
| P0-5 | `lifecycle.py` 骨架、CLI `serve`（参数/横幅/`adm.pid`/信号退出/清理挂钩）、启动失败退出码 3；`test_ui` 占位返回 501 | `lifecycle.py`、`cli/{main,commands}.py`、`server/app.py` | 启动后 `<data>/adm.pid` 存在；SIGTERM 后 pid 删除、退出码 0；端口被占用再启动退出码 3；`restart` 后旧会话 cookie 仍有效 |
| P0-6 | 资源打包落地：`assets/test-ui/` 迁入（文件复制，原文不动）；`resources.py` 完成；`uv build` 生成 wheel 并验证 wheel 内资源；`tests/unit/test_resources.py` | `assets/test-ui/**`、`resources.py`、`tests/unit/test_resources.py` | `uv build` 成功；在临时 venv 安装 wheel 后 `read_asset` 可读 `web/index.html`、`test-ui/app.js`、`dsv41-tensorfold/seccomp-io-uring.json`；哈希与源文件一致 |
| P0-7 | 建立差分测试骨架与 fixture 目录（参考 Rust 版抓取脚本 + 归一化工具 + `tests/conftest.py`） | `tests/conftest.py`、`tests/fixtures/**`、`scripts/dev/capture_fixtures.py`（或 `tests/tools/`） | `uv run pytest -q tests/contract` 通过；Rust 版基线抓取命令可重复运行并产出 fixture |

### P1 基础设施（3–4 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P1-1 | `platform.py`、`docker_perm.py`（含单测搬运） | `core/platform.py`、`core/docker_perm.py`、`tests/unit/test_platform.py`、`test_docker_perm.py` | 单测全绿；`docker_perm` 分类/修复脚本与 Rust golden 文本一致；Linux/Windows 分支代码路径齐全 |
| P1-2 | `ssh.py`、`ssh_pw.py`（含子进程 helper 与 sh 引号函数）；`tests/unit/test_ssh.py` | `core/ssh.py`、`core/ssh_pw.py`、`core/proc.py`（可选） | 校验函数、`probe_script`/`stop_container_script`/`start_worker_script` 与 Rust 输出逐字一致（golden）；asyncssh 超时/认证失败/exit status/stdin EOF 单测 |
| P1-3 | `download.py`、`proxy.py`（含脱敏与镜像策略）+ 单测 | `core/download.py`、`core/proxy.py`、`tests/unit/test_download.py` | 断点续传（本地 HTTP 测试服务器：Range、取消保留 `.part`、速度/进度回调）通过；代理脱敏/策略单测通过 |
| P1-4 | `pages/index.py`、`pages/hardware.py` + 接 2 个 RPC；字段校验测试 | `pages/index.py`、`pages/hardware.py`、`server/rpc.py`、`tests/contract/test_rpc_schema.py` | RPC `get_system_info`/`get_hardware_info` 200 且字段类型/名称与 Rust 输出一致；无 GPU 不报错 |
| P1-5 | `lifecycle.cleanup_processes` 完整移植 + 后台任务登记/取消机制 | `lifecycle.py` | 构造假进程/容器状态单测：退出时清理调用顺序与 Rust 一致；正常退出路径也执行 |
| P1-6 | 鉴权/会话/限速完整对齐审计（对照 `auth.rs` 全文件）；补齐契约测试 | `server/auth.py`、`tests/contract/test_auth.py` | 登录/退出/会话持久化/401/_429/`--no-auth`/Bearer 全矩阵测试通过；与 Rust 差分用例对齐 |

### P2 设置/系统/清单与下载（4–6 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P2-1 | `pages/settings.py` 前半（配置/日志/版本/权限/用户/目录：`save_settings`、`load_settings`、`get_app_version`、`read_log`、`list_log_dates`、`open_log_dir`、`fix_docker_permission`、`write_app_log`、`clear_all_logs`、`get_app_data_dir`、`get_local_username`、`logout_current_user`）接入 RPC | `pages/settings.py`、`server/rpc.py` | 对应 RPC 契约测试通过；`save_settings` 落盘 `config.json` 字段与 Rust 解析值一致；缺失 settings 400；`read_log`/`clear_all_logs` 权限与行为一致；`fix_docker_permission` 文案 golden |
| P2-2 | `pages/settings.py` 后半（docker mirror/proxy 配置 + `install_daemon_json_and_restart`；`multi_node_probe`、`ensure_ssh_key`、`push_image_to_remote`、`sync_model_to_remote` 及 `image-push-progress`/`model-sync-progress` 事件）接入 RPC | `pages/settings.py`、`server/rpc.py`、`server/events.py` | shim docker/ssh 差分：daemon.json 生成与重启调用 argv 一致；推镜像/同步流式事件字段与到达顺序一致；探活脚本/输出解析一致 |
| P2-3 | `pages/model_list.py` 清单/扫描/状态/删除/进度/取消（`scan_local_models`、`scan_part_files`、`fetch_model_list`、`get_model_status`、`delete_local_model`、`get_downloading_models`、`get_downloading_phases`、`cancel_download`）+ 单测 | `pages/model_list.py`、`tests/unit/test_model_list.py` | 单测（解析/glob/分片/ico 等）绿；本地 fake `models/` 目录扫描结果与 Rust 一致；`.part` 进度一致 |
| P2-4 | 下载主链路 `download_model`（含 `finish_model_download`、hfd/aria2c/ModelScope 回退、取消、进度事件） | `pages/model_list.py` | 对本地假源/假 hfd 的差分测试：下载产物、`.done`、进度/完成/取消事件字段与 Rust 一致；取消保留 `.part`；`pulling_images` 互斥生效 |
| P2-5 | 拉镜 `pull_image_if_configured`/`pull_image`/`ensure_image_tag`/`_inner`（PTY 与非 PTY、进度解析、`model-pull-progress`） | `pages/model_list.py` | shim `docker pull` 固定输出：进度事件序列/百分比与 Rust 一致；镜像不存在/预检错误文案一致；`ensure_image_tag` 行为一致 |
| P2-6 | 差分补齐：settings+model_list 非启动命令全部 fixture 对比，清理对应 501 | `server/rpc.py`、`tests/fixtures/rpc/**` | 31 个命令（其中 model_list 9 + settings 20 + index 2）差分全绿；RPC 表对应 501 标记消除 |

### P3 引擎启动与专项页面（6–8 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P3-1 | 启动单机引擎：参数构造函数全量移植（`build_container_env_args`、`build_common_docker_prefix`、`push_vllm_args`、`push_sglang_args`、`resolve_extra_mounts` 等）+ `start_vllm_docker`/`start_sglang_docker`/`start_comfyui_docker` | `pages/model_list.py` | 参数拼装 golden 对比（清单含 `vllm_flags`/`vllm_env`/extra mounts/多机等字段）；shim docker 记录 `docker run` argv 与 Rust 版一致（规范化后）；事件/日志与 Rust 同序 |
| P3-2 | 多机启动 `load_multi_node_config`、`validate_multi_node`、`build_multi_node_head_args`/`worker_*`、`stop_remote_containers`、`start_multi_node`、`spawn_ready_probe`、`collect_exit_and_notify`、`engine_api_alive` | `pages/model_list.py` | 多机 argv/脚本 golden 与 Rust 完全一致（含 `mp` 后端、worker 先起 head 后起顺序、`--nnodes/--node-rank/--master-*` 统一追加）；事件 `model-started/model-stopped/model-log` 字段一致 |
| P3-3 | `start_model` 分发、`start_model_inner`、`stop_model`（守卫/互斥/`StopGuard` 保留标记）+ 下载/启动互斥测试 | `pages/model_list.py`、`state.py` | 重复点击启动返回冲突（文案一致）；停止后退出监控消费 `stop_expected`；状态字段（running model/port/container/engine）与 Rust 一致；`start_model`/`stop_model` RPC 契约测试过 |
| P3-4 | `pages/comfyui.py`（状态检查、权重校验/缺失清单、`pull_comfyui_image`）+ 接入 RPC | `pages/comfyui.py`、`server/rpc.py` | 本地伪造 ComfyUI 权重目录：`comfyui_setup_status` 返回结构与 Rust 一致；镜像存在性/拉取事件一致 |
| P3-5 | `pages/dgx_deploy.py` 全量移植 + 单测 | `pages/dgx_deploy.py`、`tests/unit/test_dgx_deploy.py` | 单测全绿；shim ssh 脚本步骤/回滚/事件 detail 与 Rust 一致；所有事件 detail 已 `redact`；含双轨逻辑（`dual_rail=false` 旧行为不变） |
| P3-6 | `tensorfold_ref_bundle.py` + `pages/tensorfold.py`（准备流水线、启停、双轨降级、看门狗/存活/日志转发、Engram 下载、资源经 `read_asset`） | `pages/tensorfold.py`、`tensorfold_ref_bundle.py` | 资源 manifest 与源文件全量一致（数量/路径/哈希）；单测（`tensorfold.rs:5215` 起）全绿；shim docker/ssh 下准备步骤幂等（0..=5）与事件字段一致；`tensorfold_busy` 与下载/启动互斥 |
| P3-7 | 差分补齐：`start_model`/`stop_model`/`comfyui_*`/`dgx_deploy_run`/`tensorfold_*` 全部 fixture 对比；清理对应 501 | `server/rpc.py`、`tests/fixtures/**` | 40 命令中 38 个已有实现且差分绿（仅 `start_test_ui`/`stop_test_ui` 留 501 至 P4） |

### P4 服务端收口：鉴权、SSE、test_ui、日志（3–4 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P4-1 | SSE 完整化（环形 512/订阅队列丢旧/心跳 15s/`Last-Event-ID` 重放/topics 默认与 `model-log`/断连清理/禁用压缩） | `server/events.py`、`ctx.py`、`tests/contract/test_sse.py` | SSE 契约测试全绿；人工：下载/拉镜/启停事件实时可见，未订阅收不到 `model-log`，重连不丢状态事件、进度不补发 |
| P4-2 | `test_ui.py` 全量移植（含 `assets/test-ui` 静态、`/props`、重定向、代理头过滤、128MB 限制、归一化、timings 合成、`start/stop` 回退 `running_port`、503） | `server/test_ui.py`、`assets/test-ui/**`、`tests/contract/test_test_ui.py`、`tests/unit/test_test_ui_state.py` | `test_ui.rs` 全部单测/集成用例在 Python 通过；与 Rust 对同一上游 mock 的响应字节/插入位置一致；`start_test_ui`/`stop_test_ui` 接入 RPC，501 清零 |
| P4-3 | RPC 留痕日志/静态边界/登录页细节全量审计（对照 `rpc.rs`、`static_files.rs`、`router.rs`） | `server/{rpc,static_files,app}.py` | 留痕白名单用例（读日志不写日志、写操作/错误写日志、extra 字段）通过；静态穿越/MIME/SPA/`/api` 404 测试通过；登录页 HTML 与 Rust 版一致 |
| P4-4 | 服务生命周期完整对齐（启动横幅、自动 docker 权限自检任务、`--open`、`--no-auto-permission`、10s 优雅关闭上限、SSE 长连接强制断开、清理必执行、`serve.start/stop` 日志） | `server/app.py`、`lifecycle.py`、`cli/commands.py` | 启停/信号/端口占用测试过；`adm.pid`、日志埋点、退出码与 Rust 一致；有 SSE 连接时 SIGTERM 仍在 ~10s 内退出且清理执行 |
| P4-5 | 慢客户端/长任务/并发回归：SSE 队列满不阻塞、下载/启动长任务期间其他 RPC/静态可用、事件顺序（写盘→emit） | `server/**`、`pages/**` | 压力脚本/测试通过；无 `await` 持锁死锁；无未消费任务警告 |
| P4-6 | 差分补齐：服务端契约（路由/鉴权/SSE/static/test_ui）全量对比；记录差异到 §14.2 | `tests/fixtures/**` | 契约差分全绿；无 501 占位残留（`grep -rn "not_implemented" src/adm` 只在异常定义处） |

### P5 CLI、打包、CI、文档与最终验收（2–3 天）

| ID | 任务 | 涉及文件 | 验证 / 判据 |
|---|---|---|---|
| P5-1 | CLI 全量（`status`/`model *`/`config get\|set`/`logs [-f] [--json]`/`doctor [--json]`/`token [--rotate]`/`service install\|uninstall [--print] [--user]`）+ 退出码 0–5 + 发现逻辑 + CLI 日志 | `cli/**`、`tests/contract/test_cli.py` | 有/无服务两种路径；golden 对比 stdout（去路径/时间）、退出码；`-f` 跟随新增日志；`doctor` JSON/人类输出对齐 |
| P5-2 | 打包与发布物改造：`uv build` wheel + 独立 venv 打包 tar.gz（保留资源文件名约定与安装路径）+ `build.sh`/`install.sh`/systemd 单元更新（`ExecStart` 指向 venv 内 `adm serve --host 0.0.0.0 --port 7788`，保留 `adm-dgxSpark` 兼容入口） | `pyproject.toml`、`build.sh`、`install.sh`、CI 相关 | 干净 Linux 机器 `install.sh` 新装/升级/回滚通过；systemd 启动后 `systemctl status` 正常；旧版本升级到新包后 token/会话仍有效 |
| P5-3 | CI 改造 `.github/workflows/build.yml`：`uv sync --frozen` → `uv run pytest` → `pnpm typecheck` → 打包/发布（`ubuntu-24.04-arm`，同资产名 `adm-dgxSpark-aarch64-linux.tar.gz`；`v*` tag 上传发布） | `.github/workflows/build.yml` | CI 在 arm64 全绿；tag 构建产出可安装包 |
| P5-4 | 文档同步（AGENTS.md 强制）：更新 `AGENTS.md`（开发命令 uv/pytest/pnpm、结构、业务规则映射到 Python 路径、移除 Rust 工具链描述）、`doc/web-cli.md`（安装/systemd/CLI/排障）、`doc/web-cli-implementation-spec.md`（实施记录/偏差注记）、必要时 `doc/logging.md`/`README.md` | 上述文档 | 文档内命令逐条可执行；无残留过时 Rust 构建说明（历史方案文档/`doc/model.json`/`scripts/docker/**` 保留） |
| P5-5 | 全量验收（§10）+ 安全清单（§8）+ 真机/浏览器冒烟 | — | §10 全勾、§8 全勾、差分套件全绿 |
| P5-6 | 移除 Rust 代码与构建残留：`crates/`、`Cargo.toml`、`Cargo.lock`、`build.sh` 中旧逻辑；确认 `web/`、`scripts/docker/`、`doc/model.json` 完好；`package.json` 脚本指向 Python 流程（保留 `pnpm typecheck` 与 `dev/test` 替代命令） | 仓库根、`package.json`、`pyproject.toml` | `rg -n "cargo|clap|axum|rkyv|russh" --glob '!doc/**' --glob '!scripts/**'` 无残留（历史文档除外）；`uv run pytest`、`pnpm typecheck` 绿；产物运行正常 |

---

## 10. 验收清单（P5 必过）

**启动 / 运维**
- [ ] `adm serve` 横幅含本机与局域网 URL、token 路径、数据目录（与 Rust 版一致）；`Ctrl+C`/SIGTERM 后容器清理、任务取消、`adm.pid` 删除、退出 0
- [ ] 端口占用 → 退出码 3；`adm status --json`、`logs`、`doctor`、`token` 正常；无服务时提示并退出 4
- [ ] 默认 `0.0.0.0:7788`；`--host 127.0.0.1` 外部不可达；`--no-auth` 有警告；`ADM_DATA_DIR` 生效；`--web-dir web` 热更新可用
- [ ] 未登录 `GET /` 返回登录页；token 登录下 cookie 会话 7 天且重启有效；错 token 5 次 → 429（10s）；CLI Bearer 可用

**首页 / 硬件 / 模型列表**
- [ ] 硬件栏（内存/显存/CPU/GPU/OS）正确；机型过滤 + localStorage 记忆
- [ ] 远端清单 / 本地扫描（`.done`/`.part`）/机型过滤；`fetch_model_list` 失败提示与现状一致
- [ ] 下载：进度、速度、断点续传、取消（杀进程组、保留 `.part`）、完成后自动拉镜像；镜像与权重互斥；SSE 实时进度
- [ ] 启动：vLLM / SGLang / ComfyUI / 多机（vLLM+SGLang）/ TensorFold 全路径；重复点击被挡（409 文案一致）
- [ ] 停止、删除、打开模型 WebUI（`location.hostname` 拼接）、内置测试页可对话、每轮 prefill/decode 速度（timings）正确；模型停止后 `/v1/*` 503

**视频生成（ComfyUI）**
- [ ] 状态卡、镜像逐层进度、权重逐文件校验与缺失清单、启动/停止/重启、互斥横幅与 `build-image` 相关日志

**设置**
- [ ] 模型启动参数全字段（snake_case 配置持久化）；多机互联（探活/推镜像/同步模型/SSH key）进度事件正确
- [ ] DGX 直连 7 步（含回滚、双轨 RoCEv2、`dual_rail=false` 旧行为、密码不进 argv/日志/事件）
- [ ] Docker 权限修复（有/无 pkexec 两分支）、镜像加速、代理保存并重启 Docker（shim 验证命令）
- [ ] 运行日志按日查看/实时刷新/导出 JSONL/清除、语言切换、保存落盘、`config.json` 格式一致

**TensorFold**
- [ ] `tensorfold_setup_status`、`tensorfold_prepare` 幂等步骤 0..=5 与事件字段正确；双机启停与视觉 sidecar；第二轨不可达 WARN 降级；Engram 下载校验与回退顺序；准备中与下载/启动互斥
- [ ] 内嵌资源（`seccomp-io-uring.json`、`vision/**`、`ref-bundle/**`）在 wheel 安装后读取无误、SHA256SUMS 校验通过

**CLI / 打包 / 文档**
- [ ] `config get/set`、`logs [-f] [--json]`、`doctor`、`token [--rotate]`、`service install/uninstall` 与 Rust 版输出/退出码一致
- [ ] `uv sync --frozen`、`uv run pytest`、`pnpm typecheck`、`uv build`、CI arm64 全绿；`install.sh` 新装/升级/回滚通过
- [ ] `web/**` 无改动（diff 核对）；`AGENTS.md`、`doc/web-cli.md`、`doc/web-cli-implementation-spec.md` 已同步；Rust 残留清理完成
- [ ] §7.3 差分套件全绿；§8 安全清单全勾

---

## 11. 执行纪律（AI 专用）

1. **先读后改**：改任何文件前读该文件/函数完整原文；函数行为以 Rust 现行代码为唯一真值，不从注释或旧文档猜。
2. **只迁移不扩写**：禁止顺手重构、改名、加功能、改文案；发现 bug/契约出入记入 §14.2 再另行处理。
3. **契约优先**：命令名/事件名/字段名/退出码/状态码/文件格式以本文档 + §2 为准；文档没写的，先在 §14.2 记录并补文档，再写代码。
4. **每任务一验证**：不止跑测试，还要执行任务「判据」列的运行时检查；失败就地修复，不带病进入下一任务。
5. **临时桩要显式**：P0–P3 的 501 占位只在 `adm/server/rpc.py`，带 `# P{n}-TODO`，P4-6 前清零。
6. **不删无关文件**：`doc/model.json`、`scripts/docker/**`、`doc/*.md` 历史方案、`web/**` 一律保留；Rust 代码仅在 P5-6 删除。
7. **禁止 `shell=True`、禁止把密码/token 写入日志/argv/事件**；所有并发状态读写遵守 §6.3 的锁规则（不在持锁期间 `await` 长操作）。
8. **失败即停**：同一问题连续两次修复失败，写清现象、已尝试项、已排除项再求助；不要盲目重试。
9. **不提交 / 不推送**：除非用户明确要求；不执行任何联网发布动作。
10. **进度可见**：每个任务完成后立即更新 §14（不要批量补记）；偏差写 §14.2，文件变更写 §14.3，差分结果写 §14.4。

---

## 12. 风险与处置

| 风险 | 触发信号 | 处置 |
|---|---|---|
| `model_list.rs`/`tensorfold.rs`/`dgx_deploy.rs` 细节遗漏（PTY 拉镜、hfd 进程组、参数数组顺序） | 差分 argv/脚本文本不一致，或真机启动失败 | 逐函数移植 + shim 对比 + 真机回归；Rust 版在 P5-6 前保持可运行作参考 |
| asyncio 锁/取消与 Rust `Mutex`+`Drop` 守卫语义不同 | 竞态、死锁、退出未清理 | 遵守 §6.3；长操作移出锁；守卫 `try/finally`；并发/信号专项测试 |
| Pydantic/JSON 行为差异（NaN、bool 强转、默认值） | 响应/配置与 Rust 不同 | 严格类型（`StrictInt`/`StrictBool` 或等价校验）+ `extra="ignore"` + `allow_nan=False`；对 40 命令做缺参/错型矩阵测试 |
| snake_case（config/Settings）与 camelCase（RPC 壳/输出结构）混淆 | 设置读写出错或前端字段取不到 | 两套模型分离；`tests/contract/test_rpc_schema.py` 逐字段断言；实际抓包前端 payload 核对 |
| 内嵌资源遗漏或路径依赖 cwd | wheel 运行后 `/test-ui/` 或 TensorFold 资源读取失败 | 统一 `adm/resources.py`；`test_resources.py` 双模式（源码 + wheel 安装）校验；哈希对比源文件 |
| asyncssh 与 russh 行为差异 | 首次部署 SSH 超时/认证/exit status 不一致 | 连接/认证 10s、整体超时、stdin EOF、断开清理按 §5 实现；本机 sshd 对照测试（密码错/超时/长命令） |
| 依赖 wheel 在 arm64 不可用 | CI 或安装失败 | `uv.lock` 固定；`ubuntu-24.04-arm` 上 `uv sync --frozen` 门禁；必要时锁定已验证版本 |
| 发布物形态变化破坏升级链路 | `install.sh` 解析失败或 systemd 起不来 | P5-2 保留资产名/目录兼容约定，做新装+升级+回滚实测；`install.sh` 与 CI 同 PR 改动 |
| 长任务/SSE 被代理或 uvicorn 默认参数干扰 | 长时间下载/流式对话断开或缓冲 | 关闭 GZip/不设 RPC 超时；SSE 头 `x-accel-buffering: no`；文档给 nginx 反代配置；实测长连接 |
| Rust 删除过早导致无可对照 | 偏差无法定位 | 严格执行 P5-6 删除门禁（§10 全勾 + 差分全绿） |

**回滚/切换策略**：施工期间 Rust 工程与构建链保持完整可用（不被 `uv` 改动破坏）；新实现放在 `src/adm/` 增量开发，通过差分与真机验收前不删除 `crates/`、`Cargo.toml`。若 Python 版验收失败且无法短期修复，可继续发布旧 Rust 产物，按 §7.3 差异清单定位后再切换。

---

## 13. 工作量

| 阶段 | P0 | P1 | P2 | P3 | P4 | P5 | 合计 |
|---|---|---|---|---|---|---|---|
| 人日 | 1.5–2 | 3–4 | 4–6 | 6–8 | 3–4 | 2–3 | **20–27** |

> 起点：P0-1。开始执行前确认本文档为最新版本；每阶段结束在 §14.1 登记证据再进入下一阶段。

---

## 14. 实施记录（施工中持续更新）

### 14.1 进度

| 阶段 | 状态 | 备注 / 验证证据 |
|---|---|---|
| P0 | ⬜ 未开始 | |
| P1 | ⬜ 未开始 | |
| P2 | ⬜ 未开始 | |
| P3 | ⬜ 未开始 | |
| P4 | ⬜ 未开始 | |
| P5 | ⬜ 未开始 | |

### 14.2 与正文的偏差（施工中发现/决定，后续以此为准）

| 编号 | 日期 | 位置 | 偏差/原因 | 处理 |
|---|---|---|---|---|
| — | — | — | （初始为空；例：命令字段与本文表不一致、Rust 实现在某处与 spec 有出入等） | — |

### 14.3 落地文件清单（按阶段追加）

- 待填（新增 / 迁移 / 删除 / 改造 分类记录）。

### 14.4 基线核对与差分验收结果

| 项 | 命令 / 方法 | 结果（日期） |
|---|---|---|
| Rust 基线单测 | `cargo test --workspace` | 待填 |
| 前端类型检查 | `pnpm typecheck` | 待填 |
| Rust 页面冒烟 | `cargo run -p adm-cli -- serve --web-dir web --no-auth --port 7788` | 待填 |
| Python 门禁 | `uv sync --frozen && uv run pytest -q && pnpm typecheck` | 待填 |
| 40 命令差分 | `tests/fixtures/rpc/**` 对比脚本 | 待填 |
| SSE/静态/鉴权/test_ui 差分 | `tests/contract/**` + 手工 | 待填 |
| CLI 差分 | `tests/contract/test_cli.py` + golden | 待填 |
| 真机 / 浏览器验收 | §10 清单 | 待填 |

---

## 附录 A：关键外部契约文档（施工必读，与本文互补）

| 文档 | 用途 |
|---|---|
| `doc/web-cli-implementation-spec.md` §4/§5 | HTTP/SSE/鉴权/CLI 的原始契约与偏差记录（路线/字段/退出码） |
| `doc/logging.md` | 日志 JSONL schema、source/category/tag 映射与查询示例 |
| `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` | TensorFold 双机全量行为规格（§4.2 参数白名单、§4.4.1 状态结构、§4.7/§5.7 双轨） |
| `doc/dgx-direct-zero-deploy-plan.md` | DGX 双机直连部署 7 步语义 |
| `doc/minimax-h3-single-node-deploy-plan.md` | ComfyUI / MiniMax-H3 行为规格 |
| `doc/web-cli.md`、`doc/model.json` | 运维说明与模型清单示例 |

## 附录 B：40 命令覆盖对照（用于 P2/P3/P4 收口勾选）

| 实现阶段 | 命令（数量） |
|---|---|
| P1-4 | `get_system_info`、`get_hardware_info`（2） |
| P2-1 | `save_settings`、`load_settings`、`get_app_version`、`read_log`、`list_log_dates`、`open_log_dir`、`fix_docker_permission`、`write_app_log`、`clear_all_logs`、`get_app_data_dir`、`get_local_username`、`logout_current_user`（12） |
| P2-2 | `get_docker_mirror_config`、`save_docker_mirror_config`、`get_docker_proxy_config`、`save_docker_proxy_config`、`multi_node_probe`、`ensure_ssh_key`、`push_image_to_remote`、`sync_model_to_remote`（8） |
| P2-3 | `scan_local_models`、`scan_part_files`、`fetch_model_list`、`get_model_status`、`delete_local_model`、`get_downloading_models`、`get_downloading_phases`、`cancel_download`（8） |
| P2-4 | `download_model`（1） |
| P2-5 | （拉镜为下载/启动内部依赖，无新增命令） |
| P3-1..3 | `start_model`、`stop_model`（2） |
| P3-4 | `comfyui_setup_status`、`pull_comfyui_image`（2） |
| P3-5 | `dgx_deploy_run`（1） |
| P3-6 | `tensorfold_setup_status`、`tensorfold_prepare`（2） |
| P4-2 | `start_test_ui`、`stop_test_ui`（2） |
| 合计 | **40** |
