# 重构方案：Rust → Python + uv + FastAPI

> 状态：方案定稿，尚未施工。对照基线：v1.0.9（3 crate ≈ 22.5k 行 Rust + 未改动的原生前端 `web/` ≈ 4.7k 行 JS，40 个 RPC 命令 / 12 个 SSE 事件）。
> 目标：用 **Python + uv + FastAPI** 重写 `adm-core` / `adm-server` / `adm-cli`，**外部契约、数据目录、日志格式、前端页面与业务逻辑 1:1 照搬**，不做功能增删与交互改版。

---

## 0. 一句话目标

浏览器访问 `http://<host>:7788` 得到的页面与行为不变；`POST /api/rpc/<cmd>`、`GET /api/events`、鉴权、静态资源、`/test-ui/*` 代理、CLI 子命令与退出码全部不变；实现从 Rust 换为 Python（由 `uv` 管理依赖与运行环境，HTTP 用 FastAPI + uvicorn）。

---

## 1. 范围与硬约束（违反即返工）

### 1.1 零改动 / 逐字保持

1. **前端 `web/` 不重写**：`index.html`、`api.js`、`i18n.js`、`types.d.ts`、`model_types.json`、`views/{model_list,settings,test,video}.js` 原样保留（含 `window.__adm_invoke / __adm_listen / __adm_state / openUrl / ADM` 与视图四段契约 `template / mount / unmount / handleTauriEvent`）。不引入前端框架、打包器；`pnpm typecheck` 必须继续通过。
2. **HTTP 契约**（权威源 `doc/web-cli-implementation-spec.md` §4）：
   - `POST /api/rpc/<cmd>` 40 个命令，请求参数 **camelCase**（缺字段走默认，空 body 等价 `{}`），响应 `{ok:true,data}` / `{ok:false,code,error}`；错误码映射 `invalid_input=400 / unauthorized=401 / not_found=404 / conflict=409 / cancelled=499 / internal=500`；未知命令 404。
   - `GET /api/events?topics=a,b`：SSE，`id` 全局递增，512 条环形缓冲，`Last-Event-ID` 只补状态类事件，15s 心跳 `: ping`，缺省不含 `model-log`，禁用压缩。
   - 鉴权：`<data>/token`（32 位 hex、0600，首启生成，`ADM_TOKEN` / `--token` 可覆盖）、`POST /api/auth/login` 换 HttpOnly + SameSite=Strict cookie（7 天，`<data>/sessions.json` 持久化）、CLI 用 Bearer；同 IP 连续 5 次失败 → 429 限速 10s；`--no-auth`。
   - `GET /api/health`、`GET /api/session`、`POST /api/auth/logout`、`GET /api/rpc/*` 日志留痕规则（读写命令白名单、日志读取类不记）不变。
   - 静态资源：内嵌与 `--web-dir` 磁盘两种来源；未登录仅放行登录页 HTML，其余 401；路径规范化、MIME 白名单、`Cache-Control: no-cache`、SPA 回退；`/api/*` 未知路径返回 JSON 404。
   - 内置测试页 `/test-ui/*` 与 `/v1/*` 同源代理：流式透传、聊天请求注入 `stream_options.include_usage`、`[DONE]` 前合成 llama.cpp 形状 `timings`。
3. **SSE 事件名与字段不可改**（12 个）：`download-progress` / `download-complete` / `download-cancelled` / `model-pull-progress` / `model-started` / `model-stopped` / `image-push-progress` / `model-sync-progress` / `dgx-zero-deploy` / `tensorfold-prepare` / `sudo-permission-fixed` / `model-log`。字段命名（`progress` vs `percent`）逐字段对照 spec §4.4。
4. **数据目录与文件格式不变**：Linux `~/.local/share/com.adm.be/`、Windows 可执行文件目录（或优先 `ADM_DATA_DIR`）；`config.json`、`models/`、`token`、`sessions.json`、`adm.pid`、`hfd.sh`；日志位置与 `YYYY-MM-DD.jsonl` schema v1（`doc/logging.md`），兼容旧 `YYYY-MM-DD.log` 只读转换；7 天清理。
   - **注意**：`config.json` 与 `Settings` JSON 字段是 **snake_case**（`launch_params` / `vllm_args` / `multi_node_args` / `proxy_url` …）；只有 RPC 请求参数壳是 camelCase。两种命名不可混用。
5. **CLI 契约**：`adm-dgxSpark`（默认 `serve`）命令集、参数、`--json` 单行输出、退出码（`0/1/2/3/4/5`）、服务发现（`adm.pid` + `/api/health` → Bearer HTTP）、无服务时提示与退出码 4、`serve` 启动横幅与信号清理时序不变。
6. **业务规则照搬**：
   - 引擎分发 `start_model`：vLLM / SGLang / ComfyUI / 多机（vLLM、SGLang）/ TensorFold 双机 TP=2 + 视觉 sidecar；容器名 `adm-<engine>-<model>[-rank-<R>]`。
   - 镜像只由清单 `engine_image`（优先）/ `vllm_image` 指定，拉取只在下载阶段，启动只预检。
   - 多机 no-Ray、`--distributed-executor-backend mp`、worker 先起 head 后起、启动参数由后端统一追加。
   - TensorFold：参数只读清单 `vllm_env`（白名单）、镜像必须本地已构建、Linux `dgx-spark-128G` 且 2 节点、第二轨不可达自动 WARN 降级单轨、Engram 源文件优先 ModelScope 直连再回退 hf-mirror/hfd。
   - DGX 直连部署 7 步幂等 + 回滚、绝不 `netplan apply`、提权密码只走 stdin 且统一 `redact()`。
   - 启动防重（`start_in_progress`、`pulling_images`、`tensorfold_busy`、下载取消、`StartGuard/StopGuard` 语义）、`model_log` 先落盘再 emit。
7. **安全**：任何密码/密钥/token 不进日志、不进子进程 argv、不进事件 detail；事件 detail 统一脱敏；token/会话文件 0600；不新增未鉴权接口。
8. **内嵌资源逐字节一致**：`scripts/docker/dsv41-tensorfold/{seccomp-io-uring.json, vision/**, ref-bundle/**}`（`include_str!/include_bytes!` + `SHA256SUMS` 校验）、`web/**`、测试页 UI（`crates/adm-server/ui/*` → 迁移为 `assets/test-ui/*`）。

### 1.2 非目标

- 不新增页面/命令/事件；不改前端交互与文案；不引入数据库、ORM、前端框架、打包器；不改变 Docker 镜像构建脚本与模型清单格式。
- 不要求兼容旧 Rust 二进制并行运行；迁移期 Rust 代码保留作对照，验收通过后整体移除。

---

## 2. 技术栈与依赖（uv 管理）

| 层 | 选型 | 说明 |
|---|---|---|
| 包/环境 | **uv**（`pyproject.toml` + `uv.lock`） | Python ≥ 3.11（CI 用 3.12，开发机 3.13 已验证可用） |
| HTTP | **FastAPI** + **uvicorn[standard]** | 路由/中间件/SSE（`StreamingResponse` 手写，精确控制 `id/event/data` 与心跳），不引入 `sse-starlette` 以免帧格式偏差 |
| 参数模型 | **pydantic v2** | RPC 参数模型用 `alias_generator=to_camel` + `populate_by_name`、`extra="ignore"`（等价 serde 忽略未知字段）；`Settings` 模型保持 snake_case |
| HTTP 客户端 | **httpx** | 异步流式下载（Range 续传、代理、无总超时）、RPC 转发、test-ui 代理（`trust_env=False` 显式控制代理，对齐 reqwest 行为） |
| SSH | 系统 `ssh`/`scp` 子进程（密钥） + **asyncssh**（密码） | 密钥路径完全保留原 OpenSSH 参数；密码路径替换 `russh`，保持 stdin 送密码、不持久化 host key、超时/disconnect 语义 |
| 系统信息 | **psutil** + `nvidia-smi`/`docker` 子进程 | 替换 `sysinfo`；GPU 探测沿用现命令与解析 |
| CLI | **typer**（Click） | 对应 clap；入口名 `adm-dgxSpark`，`python -m adm` 等价 |
| 测试 | **pytest** + **pytest-asyncio** + **httpx.ASGITransport** | 逐项搬运 Rust 单测（11 个文件含 tests）+ 契约/差分测试 |
| 不需要 | 无 ORM、无 aiofiles（小文件同步读写/`asyncio.to_thread` 足够）、无 multipart、无模板引擎 | |

`pyproject.toml` 为唯一版本源（`[project] version`，替代 `Cargo.toml [workspace.package]`；当前 Cargo 1.0.9 与 `package.json` 1.0.8 不一致的问题顺带收敛）。`adm.VERSION` 从 `importlib.metadata` 或构建期生成 `_version.py` 读取。

---

## 3. 目标工程结构

```
pyproject.toml / uv.lock
src/adm/
  __init__.py            # VERSION
  __main__.py            # python -m adm
  state.py               # AppState（并发状态/互斥集合）
  ctx.py                 # AppContext / Paths / EventBus
  errors.py              # AppError 等价异常层级 + code/status 映射
  core/
    config.py            # 数据目录、config.json 读写（锁）
    types.py             # Settings/LaunchParams/VllmArgs/MultiNodeArgs/NodeInfo/...
    platform.py          # 平台命令、GPU、进程树、docker 权限探测/修复
    docker_perm.py       # socket 属组判定、pkexec 逻辑
    proxy.py             # 代理配置读取、脱敏、下载客户端（镜像策略）
    download.py          # Range 断点续传、速度/取消
    ssh.py               # validate_host/user、ssh/scp 命令构造、ssh_run、远端探活脚本
    ssh_pw.py            # asyncssh 密码执行、stdin 送密码、redact
    logger.py            # JSONL schema v1、tag 分类、model_log/web_log/cli_event、旧日志转换
    container_exit.py    # 容器退出诊断
    lossy_lines.py       # 非法 UTF-8 容错按行读
  pages/
    index.py hardware.py settings.py model_list.py
    dgx_deploy.py comfyui.py tensorfold.py
    tensorfold_ref_bundle.py   # 替代 include_bytes! 巨表：从包内资源读取
  server/
    app.py               # FastAPI 工厂 + lifespan + 异常处理 + 中间件
    rpc.py               # 40 命令注册表 + 参数模型 + RPC 日志
    auth.py              # token/session/cookie/Bearer/限速/登录页
    events.py            # EventHub：seq/环形 512/订阅队列/SSE 端
    static_files.py      # 内嵌/磁盘静态、SPA 回退、登录页 HTML
    test_ui.py           # /test-ui/* + /v1/* 代理 + timings 合成
  cli/
    main.py client.py doctor.py
    commands/            # serve/status/model/config/logs/doctor/token/service
  _assets/               # wheel 内资源（构建时 force-include）：web/、test-ui/、dsv41 资源
assets/test-ui/          # 原 crates/adm-server/ui/{index.html,style.css,app.js}
web/                     # 原样不动
scripts/docker/          # 原样不动
tests/
```

打包：`hatchling` 构建 wheel；`[tool.hatch.build.targets.wheel.force-include]` 把 `web/`、`assets/test-ui/`、`scripts/docker/dsv41-tensorfold/{seccomp-io-uring.json,vision,ref-bundle}` 打进 `adm/_assets/**`。运行期用 `importlib.resources.files("adm")` 读取；开发模式 `--web-dir web` 仍从磁盘读（热更新）。禁止依赖当前工作目录或 `__file__` 相对仓库路径。

入口点：`adm-dgxSpark = "adm.cli.main:main"`。`uv run adm-dgxSpark serve --web-dir web` 等价旧开发命令。

---

## 4. Rust → Python 模块映射

| Rust 源（行数） | Python 目标 | 迁移要点 |
|---|---|---|
| `crates/adm-core/src/lib.rs` / `ctx.rs` (93) / `app_state.rs` (200) / `lifecycle.rs` (112) | `adm/ctx.py` `adm/state.py` `adm/lifecycle.py` | `Arc<Ctx>` → 进程内单例 `AppContext`；`broadcast` → 事件总线；`Drop` 守卫 → `async with`/`try/finally`；退出清理 `cleanup_processes` 保留调用顺序 |
| `common/error.rs` (106) | `adm/errors.py` | 异常类：`InvalidInput/NotFound/Conflict/Cancelled/Other`，保留原始中文错误文案（前端与测试按文案断言） |
| `common/config.rs` (39) | `adm/core/config.py` | `ADM_DATA_DIR` 优先；Linux `~/.local/share/com.adm.be`；Windows 可执行文件目录（兼容源码运行时退回脚本目录规则需写成可测函数） |
| `common/types.rs` (317) | `adm/core/types.py` | pydantic 模型（Settings 等 snake_case + 默认值）；`multi_node_args.dual_rail` 默认 `true`、`rail2_ip_a/b` 默认 `192.168.178.11/12`、`dist_init_port` 缺省/0 回落 9090——用 pydantic validator 对齐 |
| `common/ssh.rs` (338) / `ssh_pw.rs` (166) | `adm/core/ssh.py` `ssh_pw.py` | 校验函数逐条正则/字符集搬运；`ssh_run` 用 `asyncio.create_subprocess_exec("ssh", ...)` 并在超时 kill；密码路径用 asyncssh `connect`（密码、10s 连接/认证超时、`inactivity_timeout=timeout`、accept-new 不落 known_hosts）+ `exec` + stdin 写入后 EOF |
| `utils/platform.rs` (612) / `docker_perm.rs` (429) | `adm/core/platform.py` `docker_perm.py` | docker 命令前缀/Windows 兼容、`nvidia-smi`、`local_ipv4s`、kill 进程树（Linux `setsid`+`killpg`，Windows `taskkill /T /F`）；socket 属组探测用 `os.stat` + `grp`/`pwd`，pkexec 仅图形会话尝试，逻辑与文案逐字对齐 |
| `utils/logger.rs` (684) / `lossy_lines.rs` (69) / `container_exit.rs` (186) | `adm/core/logger.py` `container_exit.py` | JSONL schema v1；`ts` 本地时间带毫秒与时区偏移（`datetime.now().astimezone().isoformat(timespec="milliseconds")`）；日志目录 Linux `<data>/logs`、Windows `~/.adm-be/logs`；每行一次 `os.write` 到 `O_APPEND` fd（多进程安全）；保持 `tag → (source, category)` 映射、`model_log` 先写盘后 emit；`read_log` 文本视图 / `read_log_raw` JSONL 转换兼容旧 `.log`；清理 7 天前文件 |
| `utils/download.rs` (258) | `adm/core/download.py` | httpx 流式 + Range 续传 + `.part` + 预分配（`posix_fallocate` 可用时）；取消 → `Cancelled`（HTTP 499） |
| `utils/proxy.rs` (87) | `adm/core/proxy.py` | `proxy_url` 读设置；`redact_proxy`；`DownloadHttp`（客户端 + `MirrorPolicy`：有代理走 Direct，否则 HfMirrorFirst） |
| `pages/index.rs` (35) / `hardware.rs` (119) | `adm/pages/index.py` `hardware.py` | `get_system_info`（psutil + 运行态）、`get_hardware_info`（GPU/内存/CPU） |
| `pages/model_list.rs` (5886) | `adm/pages/model_list.py` | 见 §5 专题：解析清单/展开分片/glob、下载（hfd.sh + aria2c + ModelScope 回退 + 进度轮询）、拉镜（PTY/流解析/进度）、`start_model` 五条引擎路径、启停/状态/删除/取消 |
| `pages/settings.rs` (1147) | `adm/pages/settings.py` | 20 个 settings 命令：配置读写、日志读取/清空、镜像加速/代理写 daemon.json 并重启 docker、多机探活、ensure_ssh_key、推镜像/同步模型流式进度、docker 权限修复、用户名/数据目录/版本 |
| `pages/dgx_deploy.rs` (1533) | `adm/pages/dgx_deploy.py` | 7 步幂等 + 回滚；密码仅 stdin；事件 detail 全部 `redact()`；双轨 RoCEv2 配置、`.adm-bak` 备份、绝不 `netplan apply` |
| `pages/comfyui.rs` (302) | `adm/pages/comfyui.py` | 权重清单检查（sha256/大小/启发式）、`pull_comfyui_image` |
| `pages/tensorfold.rs` (5765) + `tensorfold_ref_bundle.rs` (679) | `adm/pages/tensorfold.py` | 准备流水线（幂等 0..=5）、双机 rank/视觉 sidecar、看门狗/存活监控/日志转发任务（登记到 shutdown 取消）、双轨探测降级、Engram 下载校验；资源文件改从 `adm/_assets/dsv41-tensorfold/**` 读（保持 `SHA256SUMS` 校验与字节一致） |
| `crates/adm-server/src/lib.rs` (224) / `router.rs` (55) | `adm/server/app.py` | FastAPI 工厂、lifespan（初始化 logger/ctx/auth/event mirror；shutdown：10s 限时停 uvicorn → `cleanup_processes` → 删 `adm.pid`）；信号只响应 SIGINT/SIGTERM；端口占用返回 `PORT_IN_USE|...` → CLI 退出码 3 |
| `rpc.rs` (526) | `adm/server/rpc.py` | 显式注册表 40 项；Pydantic 参数模型（camelCase 别名、默认值、忽略未知键）；空 body 用默认；非法 JSON → 400 `invalid_input`；未知命令 → 404；`log_rpc` 留痕规则与 `category=web.rpc` 字段（`cmd/status/ok/duration_ms/model_id/port/ip`）一致 |
| `auth.rs` (329) | `adm/server/auth.py` | 见 §5.4 |
| `events.rs` (158) | `adm/server/events.py` | 见 §5.2 |
| `static_files.rs` (167) | `adm/server/static_files.py` | 见 §5.5；`LOGIN_HTML` 字符串原样搬入 |
| `test_ui.rs` (887) + `crates/adm-server/ui/*` | `adm/server/test_ui.py` + `assets/test-ui/` | 见 §5.9；含 3 类单测 |
| `crates/adm-cli/src/{main,client,doctor}.rs` (683/111/139) | `adm/cli/**` | 见 §5.10 |
| `.github/workflows/build.yml` / `build.sh` / `install.sh` | 改造（P5） | 见 §6-P5 与 §8 |

---

## 5. 关键机制迁移设计

### 5.1 并发模型与运行状态

- 整个服务单进程、单 `asyncio` 事件循环（uvicorn）。`AppState` 改为常规对象的字段 + `asyncio.Lock`：
  - 对应字段全部保留语义：`running_process/running_model_id/running_port/running_container/running_engine`、`downloading_progress/downloading_phase/pulling_images/download_cancel`、`config_write_lock`、`model_running/model_generation`、`start_in_progress/stop_expected`、`tensorfold_busy/watchdog/tasks/liveness`。
  - 原则：状态锁只做读改写，**绝不在持锁期间 await 长任务**（启动/下载/镜像拉取在锁外执行），避免死锁与阻塞事件循环。
  - `StartGuard`/`StopGuard` 用 `contextlib` 或 `try/finally` 还原"异常路径清除标记、正常停止保留 `stop_expected` 供退出监控消费"的差别（这是现网防重关键，需单测覆盖）。
  - 外部命令一律 `asyncio.create_subprocess_exec`（列表参数，禁 `shell=True`，需要管道时才显式组合）；阻塞文件/CPU 小操作可同步，长操作 `asyncio.to_thread`。
  - 后台任务（退出监控、看门狗、日志转发、探测循环）统一登记在 `TaskGroup`/集合里，`finally` 取消并等待，避免 Python 退出时残留协程/子进程。
  - 锁与集合初始化在 `Ctx` 构造（`AppState.new`）时完成；测试可直接构造 `AppState`（现有 `app_state` 单测）。

### 5.2 事件总线与 SSE

- `EventBus`：
  - 全局递增 `id`（从 1 起）；`deque` 历史缓冲 512 条。
  - 订阅者：每个 SSE 连接的 `asyncio.Queue(maxsize=512)`；`emit()` 对每个队列 `put_nowait`，`QueueFull` 时丢弃该连接最旧帧或丢弃当前帧（等价 `broadcast` 积压丢弃、**绝不阻塞生产者**），同步方法、无 await。
  - `emit(topic, payload)` 在 `Ctx.emit` 同步调用；`model_log` 必须先落盘再 emit。
  - `replay_since(last_id)` 只回放状态类：`model-started`、`model-stopped`、`sudo-permission-fixed`（+ `image-push-progress` 终态若现有代码有判定，按 `events.rs::is_state_topic` 现状逐条对照搬运）。
  - mirror：事件总线内嵌在 `Ctx` 即可（无需跨任务镜像）；SSE 订阅直接在 hub 上。
- SSE 路由：
  - 响应头 `content-type: text/event-stream`、`cache-control: no-cache`、`x-accel-buffering: no`；不压缩。
  - 帧格式严格：`id: <n>\nevent: <topic>\ndata: <json>\n\n`；每 15s 发 `: ping\n\n`（用 `asyncio.wait_for(queue.get(), timeout=15)` 实现，或独立心跳协程）。
  - `topics` 缺省 = 除 `model-log` 外全部；`topics=all` 全订阅；`model-log` 必须显式列出。
  - 断连清理：`request.is_disconnected()` / 捕获取消，移除订阅队列。
  - 鉴权中间件覆盖 `/api/events`（Bearer + Cookie 都认）。

### 5.3 RPC 分发与错误

- 参数解析与 Rust serde 对齐：
  - 字段缺省走默认（`str=""`、`list=None`、bool 默认值、嵌套模型默认实例）；未知字段忽略；`None` 与缺省等价。
  - `snake_case` 请求字段兼容：`Settings` 等嵌套对象保持 snake_case；顶层参数壳用 camelCase（`modelId` → `model_id` 等），**注意** `start_model` 的 `params` 内字段以 `web/views/model_list.js` 实际发送为准，逐字段抓包核对，不能凭 Rust 结构猜测。
  - 空 body → 全默认；JSON 解析失败或类型不符 → `400 invalid_input`，文案 `参数解析失败: ...` 尽量保持格式。
  - 列表/字典字段禁止 `NaN/Infinity` 进入响应（Python `json` 默认允许，需 `allow_nan=False` 或用 pydantic 序列化）。
- 响应：`JSONResponse({"ok": True, "data": ...})`；错误走统一异常处理器映射 `AppError.code/status`，响应体 `{"ok": False, "code": ..., "error": ...}`；未知命令 404 `{"ok":false,"code":"not_found","error":"未知命令: <cmd>"}`；`logout_current_user` 保持 409 Conflict 文案。
- 请求体上限 8 MiB（对应 axum 默认限制），仅在 `/api/rpc/*` 生效；`test_ui` 代理单独 128 MiB。
- RPC 日志：写操作白名单 + `status>=400` 才记；`read_log/list_log_dates/write_app_log` 永不记；记录耗时、cmd、status、ip、当前 model_id/port；`level=INFO/WARN/ERROR`。
- 批量启动/下载等长任务不设请求超时（uvicorn 默认无 worker timeout；不要开 `--timeout-keep-alive` 误伤 SSE 以外逻辑）。

### 5.4 鉴权

- `Auth` 对象（启动时加载）：
  - token 优先级：`--token` > 环境变量 `ADM_TOKEN` > `<data>/token` > 生成 32 hex（`secrets.token_hex(16)`）；写入时 `0o600`（Windows 忽略权限设置失败）；文件存在且与生效值不同则回写。
  - 登录 `POST /api/auth/login {"token": ...}`：`hmac.compare_digest` 常量时间比较；成功生成随机 sid（`secrets.token_urlsafe`），写 `sessions.json`（`{sid: expiresAt}`，过期清理），`Set-Cookie: adm_session=<sid>; HttpOnly; SameSite=Strict; Path=/; Max-Age=604800`。
  - 失败限速：按 TCP 对端 IP 计数，连续 5 次失败后 10s 内一律 429（成功登录清零/按现有实现语义核对）；日志 `AUTH` 分类记录但**不记录 token**。
  - 会话校验：cookie 存在且未过期（顺便刷新或按现状不续期，逐行对照 `auth.rs` 移植）；CLI Bearer：`Authorization: Bearer <token>` 常量时间比较。
  - 中间件：`/api/rpc/*`、`/api/events`、`/api/session`、`/api/auth/logout` 走鉴权；`/api/health`、`/api/auth/login`、登录页本身免鉴权；`--no-auth` 跳过。
  - 错误体固定 `{"ok":false,"code":"unauthorized","error":"未登录或会话已过期"}`，401。
  - 不校验 Host（与现状一致）。

### 5.5 静态资源与登录页

- 资源读取：`adm/_assets/web/**`（wheel 内）或 `--web-dir <dir>`（磁盘，canonicalize 后必须仍在根目录下）；禁止 `..`。
- 未登录：`GET /`、`/index.html`、`/login` 返回内嵌 `LOGIN_HTML`；其他静态 401 纯文本；`/api/*` 由中间件返回 JSON 401（不要被静态回退吞掉）。
- 已登录：规范化路径；找不到且路径无 `.` → 回退 `index.html`；MIME 白名单表与 Rust 一致；`Cache-Control: no-cache`（以当前代码实际输出为准；若后续补 ETag 另开变更）；`/api/*` 未知路径 JSON 404。
- `GET /test-ui` → 308 到 `/test-ui/`（保留 query）。

### 5.6 日志系统

- 严格按 `doc/logging.md`：字段 `ts, level, source, category, tag, message, schema=1, app, pid, host?, model_id?, container?, stream?, extra?`。
- 写入：`os.open(path, O_WRONLY|O_CREAT|O_APPEND)` 后整行 `os.write`；失败静默（日志不影响主流程）；不跨进程加锁（O_APPEND 单行小写入原子性满足现约定）。
- `classify_tag` 映射表逐项搬运（`vLLM/SGLang/ComfyUI→docker/model.runtime` 等）；`model_log` 写盘后再 `emit("model-log", {model_id, line, source})`；`TENSORFOLD` 归 `docker` 源 / `model.runtime`。
- 启动时 `init()` 清理 7 天前日志；`read_log`（人类可读，兼容旧 `.log` 转换）、`read_log_raw`（原样 JSONL，旧日志转换行带 `legacy:true`）、`list_log_dates`、`clear_all_logs`、`open_log_dir`。
- 脱敏：任何写日志的路径都不能包含密码/token；`redact()` 同时覆盖引号包裹形态。

### 5.7 Docker / 子进程 / 权限 / SSH

- 命令执行封装：参数列表；stderr/stdout 用 `errors="replace"` 按行读（对应 `lossy_lines`），保留 ANSI 清洗与进度解析函数（`parse_size`、`progress_fraction`、`split_layer_line`、`status_word`）及其单测。
- 进程树/超时：启动子进程时 Unix 用 `start_new_session=True`，超时 `os.killpg(pgid, SIGTERM)` 等待后 `SIGKILL`；Windows 用 `taskkill /T /F`。下载取消要保留 `.part`。
- 代理注入子进程 env（`HTTP_PROXY/HTTPS_PROXY/ALL_PROXY` 等按现有代码的变量集合搬运；docker 客户端/daemon 场景区分清楚）。
- `docker_perm`：Linux 探测 `/var/run/docker.sock` 属组与当前用户组关系；判定/建议/修复脚本文案保持原文（前端直接展示）；pkexec 仅在 `DISPLAY`/会话存在时尝试，否则返回可复制命令。
- SSH：
  - `ssh_run` / `scp`：直接 `ssh`/`scp` 二进制 + 现有 `-o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -p <port> [-i key] user@host cmd`，超时 kill 子进程。
  - `ssh_pw_run(_stdin)`：asyncssh `connect(host, port, username, password, known_hosts=None, connect_timeout=10)` + `exec`；`stdin` 数据写入后 `write_eof()`；收集 exit status/stdout/stderr；整体 `asyncio.wait_for(timeout)`；结束时 `close()` 确保无连接泄漏；错误文案保持"SSH 连接/认证/执行超时"语义。**验证**：本机或本地 sshd 建两个测试账号，对比 Rust 与 Python 在同密码错/超时/长命令下的输出与耗时。

### 5.8 下载与镜像拉取（model_list 重点）

- 清单：`fetch_model_list` 拉远程 `model.json`（超时/错误处理同现状），`scan_local_models` / `scan_part_files` 扫描 `models/` 与 `.part` 文件。
- `download_model`：
  - `model_download_files` 两种条目不可混用（仓库条目 `org/name[/路径或通配]` vs 完整 URL）；glob 展开、分片 URL 展开规则逐函数移植（`expand_shard_urls`、`glob_match`、`matches_include_patterns` 已有单测）。
  - hfd 流程：`ensure_hfd_script` 写 `hfd.sh`、`ensure_aria2c`、ModelScope 直连优先回退 hf-mirror/hfd、`hfd_run_with_resume` 退避与进程组停止、进度轮询 `hfd_poll_progress`、`.done` 标记、取消标志与阶段事件。
  - 进度事件节流与字段（`model_id/progress/speed/file/type`）对齐 frontend 与 spec。
  - `finish_model_download` 负责拉镜像（`engine_image` 优先 / `vllm_image`）、`pulling_images` 互斥与 `download-complete`。
- 拉镜 `pull_image`：`docker pull` 流式解析进度、PTY（`script -qec`）/非 PTY 双路径、`strip_ansi`、层进度、`model-pull-progress` 事件、`ensure_image_tag`；启动阶段只做镜像存在性预检，不拉取。
- 启动引擎（`start_model_inner` 分发）：
  - `start_vllm_docker` / `start_sglang_docker`：参数拼装函数（`push_vllm_args`、`build_container_env_args`、`build_common_docker_prefix`、`resolve_extra_mounts` 等）逐函数移植并保留单测（清单 `vllm_flags` 键去重、`push_flag_if_absent`、跳过项日志）。
  - `start_multi_node`：worker 先起 head 后起，no-Ray 硬规则，双引擎命令 `build_multi_node_head_args/worker_*` 保持输出顺序与内容完全一致（用 golden 对比参数数组）。
  - `start_comfyui_docker`：`engine_command` 自定义命令路径不得收到 LLM 专属参数。
  - 启动/停止状态语义（`model_running/model_generation/stop_expected`、容器退出诊断 `container_exit`、`model-started/stopped` 事件）。
  - `delete_local_model` 与正在下载/运行互斥保护。

### 5.9 test_ui 代理与 timings

- 路由：`/test-ui`、`/test-ui/`、`/test-ui/{path}`（剥前缀后若 `/v1` 或 `/v1/*` 走代理，否则静态）；根路径 `/v1`、`/v1/*` 直接走代理；`/props` 同 `handle_any`（按 `router.rs` 现状确认是否保留）。
- 目标解析：显式绑定端口优先，否则回落 `ctx.running_port`；无运行模型返回 503 JSON。
- 代理：`httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(None, connect=3.0))`；透传方法/路径（含 query）/请求头（剔除 hop-by-hop）/请求体（上限 128 MiB）；响应 `StreamingResponse` 透传（SSE 不缓冲、不加压缩）。
- 聊天请求归一化：JSON body 补 `stream_options.include_usage=true`（已存在则保留，不覆盖显式长度限制字段）；保留原 `chat_template` 行为。
- timings 状态机：按行切分 SSE record（`take_record`）、解析 `usage`、首 token 计时（`t0`）、`process_record`、`build_timings_record` 在 `[DONE]` 之前插入 llama.cpp 形状 `timings`（`prompt_per_second`/`predicted_per_second` 等，逐字段对齐）；透传 chunk 时序不变。
- 测试：搬运 `test_ui.rs` 的 3 个集成测试（静态资源与代理可用、回退运行态端口、无模型 503）以及请求归一化单测；补 Python 状态机对比用例（同一段 SSE 输入下输出字节一致）。
- 资源：`assets/test-ui/{index.html,style.css,app.js}`，逻辑不重写；前端 `web/views/test.js` 用 `location.origin + "/test-ui/"` 拼地址不受影响。

### 5.10 CLI

- Typer（Click）子命令与参数逐一对应：`serve`（默认，`--host 0.0.0.0 --port 7788 --web-dir --token --no-auth --open --no-auto-permission`）、`status [--json]`、`model list/start/stop/download/cancel`、`config get/set`、`logs [--date] [-f] [--json]`、`doctor [--json]`、`token [--rotate]`、`service install/uninstall [--print] [--user]`、`version`。
- 发现：读 `<data>/adm.pid`（JSON `{pid, port, ...}`）→ `GET /api/health`（2s 超时）→ HTTP RPC（Bearer，`timeout=None` 长操作不超时）；不可达 → 打印提示并用退出码 4（`status/model` 等需要服务的命令）；`config/logs/doctor/token/service` 本地执行。
- 退出码：`0` 成功、`1` 业务失败、`2` 用法错误（Click 默认退出码是 2，正好对齐；`--help` 也返回 0 校验）、`3` 端口占用（`serve` 捕获绑定失败含 `PORT_IN_USE` 文案）、`4` 服务/资源未找到、`5` 未授权（HTTP 401 时映射）。
- 日志：`cli_event` 开始/结束埋点（`source=cli`, `category=cli`, `extra.command` 等），`version`/`logs` 不写日志避免自反馈。
- `serve` 横幅、PID 文件 `adm.pid`（`{pid, port}`）、`--open` 延迟打开浏览器、信号处理：
  - uvicorn 进程内注册 `SIGINT`/`SIGTERM` → 触发关闭事件；限时 10s 等 HTTP 关闭（SSE 长连接期间超时强制断开）→ `cleanup_processes()` → 删除 pid 文件 → 退出。
  - 实现方式建议：不依赖 uvicorn 默认信号处理，改用 `Server.serve()` 配合自定义信号与 `should_exit`（或 `asyncio` 事件驱动），确保清理函数在任何退出路径（含异常）都执行。
- `doctor` 检查项与输出格式（human/JSON）同现状；`service` 单元文本同 `install.sh` 模板（`ExecStart` 改为新入口）。

### 5.11 平台差异

- 主要目标 Linux（Ubuntu 24.04 aarch64 / DGX Spark），保留 Windows 分支（数据目录/日志目录、docker daemon.json 路径、进程树 kill、OpenSSH 路径查找）并与 Rust 现行为一致。
- 依赖 wheel 需覆盖 `aarch64-manylinux`（`asyncssh`/`cryptography`、`pydantic-core`、`uvicorn` 均有预编译 wheel，CI 验证 `uv sync --frozen` 在 arm64 跑通）。

---

## 6. 阶段计划（施工顺序，每阶段独立可验证）

### P0 工程骨架与契约骨架（1.5–2 天）

- 建 `pyproject.toml`（uv、hatchling、依赖锁定）、`src/adm` 骨架、pytest 基础、`web/` 与 `scripts/docker/` 纳入 wheel 资源。
- 实现：`/api/health`、静态资源（内嵌 + `--web-dir`）、登录页 + `auth` 基本链路、`/api/session`、RPC 注册表骨架（全部 40 个命令占位返回 `not_implemented`/500 前先用真实空实现结构）、404/错误格式、`adm-dgxSpark serve/version` 最小 CLI、`adm.pid` 与横幅。
- 产出：`uv run adm-dgxSpark serve --web-dir web --no-auth --port 7788` 可打开页面（登录遮罩在 `--no-auth` 下跳过）。
- 判据：`uv run pytest` 通过（health、静态回退、未知 RPC 404、错误 envelope）；Rust 端到端契约 fixture 抓取脚本可用（见 §7）。

### P1 基础设施层（3–4 天）

- `errors / config / paths / types / logger / platform / docker_perm / ssh / ssh_pw / download / proxy / ctx / state / lifecycle`。
- 搬运对应 Rust 单测（`types`、`logger`、`lossy_lines`、`platform`、`docker_perm`、`app_state`、`container_exit`）。
- 判据：与 Rust 输出对比：`config.json` 读写字节、日志 JSONL 行字段、`read_log` 文本、docker 权限分类、SSH 校验/探测脚本字符串一致；断点续传/取消测试通过。

### P2 配置、系统信息与模型下载/清单（4–6 天）

- `pages/settings.py`（20 个命令，含 daemon.json 镜像/代理、多机探活、推镜像/同步流式进度、`ensure_ssh_key`、日志操作、权限修复）。
- `pages/index.py`、`hardware.py`；`model_list` 的清单解析/扫描/下载/hfd/aria2c/取消/删除/状态/进度。
- 判据：`pnpm typecheck` 不变；网页「设置」「模型列表」读写、下载（含取消、断点续传、代理）、日志读取与 Rust 版行为一致；事件 `download-*` 字段对齐。

### P3 引擎启动与专项页面（6–8 天）

- `start_model` 全部分支：`start_vllm_docker`、`start_sglang_docker`、`start_comfyui_docker`、`start_multi_node`、`stop_model`、容器退出监控与 `model-started/stopped/model-log`。
- `pages/dgx_deploy.py`（7 步部署/回滚/双轨）。
- `pages/comfyui.py`（权重检查、拉镜）。
- `pages/tensorfold.py` + `tensorfold_ref_bundle`（准备流水线、资源文件读取、双机/视觉 sidecar/看门狗/双轨降级/Engram 下载）。
- 判据：在目标硬件上跑通：单机 vLLM/SGLang、ComfyUI、双机多节点（或 mock/本地两节点）、DGX 直连（两节点真机或回放脚本验证命令序列）、TensorFold 准备幂等steps、视觉 sidecar；SSE 事件与日志与 Rust 版逐字段对比；启动防重/停止竞态用例通过。

### P4 服务端收口：鉴权、SSE、test-ui、日志（3–4 天）

- `auth.py` 完整（限速/会话持久化/Bearer/--no-auth）、`events.py`（512 缓冲、Last-Event-ID 状态重放、15s 心跳、慢客户端丢弃）、`static_files.py`（所有边界）、`test_ui.py`（代理 + timings 状态机 + 测试页资源）、`rpc.py` 日志留痕规则。
- 判据：搬运并跑通 `test_ui` 全部测试；SSE 重连补发/心跳/默认 topics 测试；限速测试；HTTP 状态码与错误码全矩阵对照 Rust 版。

### P5 CLI、打包、CI 与文档（2–3 天）

- CLI 完整子命令、退出码、`--json` 输出、`doctor`、`token`、`service`、`logs -f`。
- 打包与部署：
  - `uv build` 产出 wheel；推荐发布物为「wheel + uv 创建的独立 venv + `/usr/bin/adm-dgxSpark` wrapper」的 tar.gz（安装到 `/opt/adm-dgxSpark` 或 `/usr/lib/adm-dgxSpark`，`install.sh` 负责解包与 systemd 单元更新）；保留资产名 `adm-dgxSpark-aarch64-linux.tar.gz` 与 `version` 输出兼容现有升级逻辑。若必须保持"单文件二进制"再评估 PyInstaller/Nuitka（列为可选，不作为首选，因 aarch64 + 加密依赖维护成本高）。
  - 更新 `build.sh`、`install.sh`、systemd 单元模板（`ExecStart` 指向 venv 的 `adm-dgxSpark serve --host 0.0.0.0 --port 7788`，`WorkingDirectory`/`HOME`/`PATH` 保持）。
  - 更新 `.github/workflows/build.yml`：`uv sync --frozen` → `uv run pytest` → `pnpm typecheck` → wheel/venv 打包 → 同资产名发布；`ubuntu-24.04-arm` runner 上确认全部 wheel 可装。
- 删除 Rust 工程前核对清单；同步文档：
  - `AGENTS.md`（开发命令、结构、工具链改为 uv/pytest/pnpm；Rust 规则改写为 Python 对应规则）。
  - `doc/web-cli.md`（安装/systemd/CLI 路径/排障）。
  - `doc/web-cli-implementation-spec.md`（新增/更新「Python 实现状态」偏差记录，外部契约不动）。
  - `doc/logging.md` 仅在实现细节有偏差时更新（schema 不变）。
- 判据：CI 全绿；`install.sh` 在 Ubuntu arm64 全新安装/升级/回滚通过；`systemctl restart` 后旧会话 cookie/token 仍有效；`adm-dgxSpark version` 与 wheel 版本一致。

---

## 7. 测试与验收

### 7.1 单元测试（从 Rust 移植）

原 `#[cfg(test)]` 分布：`app_state`、`types`、`container_exit`、`docker_perm`、`logger`、`lossy_lines`、`platform`、`dgx_deploy`、`model_list`、`tensorfold`、`test_ui`。逐模块改写成 `tests/test_*.py`，**保持断言意图与样例数据**（特别是 `test_ui` 的请求归一化、代理集成、503 回退；`model_list` 的清单解析/参数拼装；`dgx_deploy` 的 netplan/RoCE 规则；`tensorfold` 的白名单 env 与校验）。

### 7.2 差分/契约测试（Rust 版作为参考实现）

- 在目标 Linux 环境并行启动 Rust 版与 Python 版（不同端口、独立 `ADM_DATA_DIR`），用脚本回放同一组请求：
  - 40 个 RPC 命令各至少 1 个成功用例 + 缺参/非法 JSON/未知命令/未鉴权/冲突用例；比较 HTTP 状态码、`{ok,code}`、`data` 结构（忽略随机值/时间戳/路径前缀，规范化后比较，容易不确定的字段用 JSON schema 断言）。
  - 参数型 RPC（`start_model` 全分支、`download_model`、`save_settings`、`dgx_deploy_run`、`tensorfold_prepare`）用桩命令记录实际执行的 docker/ssh 命令行（在 PATH 前置 shim 脚本），对比两版生成的**参数数组/脚本原文**完全一致。
  - SSE：订阅全部事件，触发下载/启动/停止/权限流程，比较事件名、payload 键集合与类型；验证心跳间隔；模拟 `Last-Event-ID` 重连。
  - 文件产物：`config.json`、`token` 权限、`sessions.json`、`YYYY-MM-DD.jsonl` 行字段、`hfd.sh` 内容、`.done/.part` 状态。
  - CLI：每个子命令的 stdout（规范化路径/时间后）、stderr、退出码。
- 这些用例沉淀为回归套件；Rust 代码删除后仍保留 fixture。

### 7.3 端到端 / 真机验收

- 浏览器手动冒烟（4 个视图 + 测试页）：
  - 首页/模型列表：扫描本地模型、拉清单、下载（含取消/续传）、启动（vLLM/SGLang/ComfyUI）、停止、删除、日志面板（`model-log`）、事件断开重连。
  - 「设置」页：配置读写、语言、代理、docker 权限修复、镜像加速、多机探活、推镜像/同步模型进度条。
  - 「视频生成」页：ComfyUI 状态检查与拉镜。
  - 「测试」页：聊天流式输出、首字/prefill/decode 速度（timings 合成）、无模型 503 提示。
  - DGX 直连部署弹窗/流程（两节点）：7 步、失败回滚、密码脱敏。
  - TensorFold 双机准备与启停：`tensorfold-prepare` 进度、日志、第二轨降级 WARN。
- 鉴权：未登录 401/登录页、`?token=` 自动登录并清 URL、登出、重启后会话有效、5 次失败限速 429、Bearer CLI。
- 安全核查：grep 日志/事件/进程命令行确认无密码/token 泄漏；`0o600` 权限；`--no-auth` 警告横幅。
- 并发与生命周期：并发点两次启动被拒（409/文案）；下载中取消；`SIGTERM` 时容器/子进程清理、10s 内退出、`adm.pid` 删除、端口释放。
- 性能底线：SSE 心跳不漂移；慢客户端不拖慢事件生产者；长下载/长启动期间其他 RPC 与静态页仍可响应。

### 7.4 验收清单（全部勾选方可删除 Rust 代码）

- [ ] `web/` 零改动且 `pnpm typecheck` 通过。
- [ ] 40 个 RPC 命令全实现，响应/错误码/文案对照通过。
- [ ] 12 个 SSE 事件名字与字段不变，默认 topics/重放/心跳/慢客户端行为通过。
- [ ] 鉴权/限速/会话持久化/Bearer/`--no-auth` 通过。
- [ ] 静态资源、登录页、SPA 回退、test-ui 代理 + timings 通过。
- [ ] CLI 全部子命令、退出码、`--json`、服务发现通过。
- [ ] 数据目录/配置文件/日志 schema/旧日志兼容/7 天清理通过。
- [ ] 引擎五条启动路径、DGX 部署、ComfyUI、TensorFold、下载/拉镜在真机或桩环境通过。
- [ ] `uv.lock` 锁定、CI arm64 全绿、`install.sh` 新装/升级通过。
- [ ] `AGENTS.md`、`doc/web-cli.md`、`doc/web-cli-implementation-spec.md` 已同步。

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| `model_list.rs`/`tensorfold.rs`/`dgx_deploy.rs` 体量大、细节多（PTY 拉镜、hfd 进程组、参数拼装顺序、设备拓扑探测） | 行为偏差导致拉镜/启动失败 | 逐函数移植 + 桩命令记录对比 + 真实硬件/两节点回归；Rust 版保留到验收通过 |
| asyncio 锁/取消语义与 Rust `Mutex`+`Drop` 守卫不同 | 启动/停止竞态、死锁、清理漏执行 | 锁只包状态读写、长操作在锁外；守卫/清理写 `try/finally`；专项并发测试与信号测试 |
| Python `json` 接受 `NaN`、pydantic 默认转换宽松 | 响应/配置格式漂移 | `allow_nan=False`、严格类型与 `extra="ignore"` 行为测试、差分对比 fixture |
| `config.json`（snake_case）与 RPC 参数（camelCase）混淆 | 设置读写错位 | 两套模型分离；用真实前端抓包字段核对 `start_model.params` 等嵌套结构 |
| SSH 密码实现差异（asyncssh vs russh） | 首次部署失败/超时/字符编码 | 与本地 sshd 对照测试；保留 10s 连接/认证超时、整体超时、stdin EOF、退出码解析；错误文案对齐 |
| 内嵌资源遗漏（`ref-bundle`、`vision/`、`seccomp`、`web/`） | 打包后 TensorFold/页面 404 | 构建后安装 wheel 实际运行；`SHA256SUMS` 与资源清单测试；禁止仓库相对路径 |
| 打包与发布资产形态变化 | 现有升级链路中断 | 保持 release 资产名与目录约定；`install.sh`/CI 同步改造并做升级测试；单文件要求另评估 |
| 代理/HTTP 客户端差异（httpx 环境代理、无超时、连接复用） | 下载走错代理或挂起 | 显式 `trust_env=False`/按配置注入；连接超时与总超时分别控制；对照 Rust/reqwest 行为测试 |
| 日志多进程写入/时区格式 | AI 分析与设置页解析失败 | `O_APPEND` 单行写入 + schema 校验单测 + 与 Rust 输出行对比 |
| arm64 Linux wheel 可用性 | CI 失败/无法安装 | 固定 `uv.lock`，在 `ubuntu-24.04-arm` 上做安装与测试门禁 |
| 长任务/SSE 与 uvicorn 默认参数冲突（keep-alive、超时、压缩） | 长下载/流式被断或缓冲 | 关闭不必要超时与压缩；实测长连接与流式透传 |

---

## 9. 工作量估算

| 阶段 | 天 |
|---|---|
| P0 骨架 | 1.5–2 |
| P1 基础设施 | 3–4 |
| P2 设置/系统/清单下载 | 4–6 |
| P3 启动引擎 + 专项页 | 6–8 |
| P4 服务端收口 | 3–4 |
| P5 CLI/打包/CI/文档 | 2–3 |
| 合计（单人，含差分测试） | **20–27 天** |

---

## 附录 A：40 个 RPC 命令 → 目标模块

| 模块 | 命令 |
|---|---|
| `pages/index.py` | `get_system_info` |
| `pages/hardware.py` | `get_hardware_info` |
| `pages/model_list.py` | `scan_local_models`、`scan_part_files`、`fetch_model_list`、`download_model`、`start_model`、`stop_model`、`get_model_status`、`delete_local_model`、`get_downloading_models`、`get_downloading_phases`、`cancel_download` |
| `pages/settings.py` | `save_settings`、`load_settings`、`get_app_version`、`read_log`、`list_log_dates`、`open_log_dir`、`fix_docker_permission`、`write_app_log`、`clear_all_logs`、`get_docker_mirror_config`、`save_docker_mirror_config`、`get_docker_proxy_config`、`save_docker_proxy_config`、`multi_node_probe`、`ensure_ssh_key`、`push_image_to_remote`、`sync_model_to_remote`、`get_app_data_dir`、`get_local_username`、`logout_current_user` |
| `pages/dgx_deploy.py` | `dgx_deploy_run` |
| `pages/comfyui.py` | `comfyui_setup_status`、`pull_comfyui_image` |
| `pages/tensorfold.py` | `tensorfold_setup_status`、`tensorfold_prepare` |
| `server/test_ui.py` | `start_test_ui`、`stop_test_ui` |

## 附录 B：12 个 SSE 事件

`download-progress`、`download-complete`、`download-cancelled`、`model-pull-progress`、`model-started`、`model-stopped`、`image-push-progress`、`model-sync-progress`、`dgx-zero-deploy`、`tensorfold-prepare`、`sudo-permission-fixed`、`model-log`（字段与默认订阅规则见 `doc/web-cli-implementation-spec.md` §4.3/§4.4）。
