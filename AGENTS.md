# ADM-BE — Agent 指南

无 GUI 的单二进制 `adm`（兼容命令 `adm-dgxSpark`）：进程内跑 axum HTTP 服务，浏览器访问 `http://<host>:7788` 使用全部功能；CLI 子命令覆盖运维动作。前端为原生 HTML/CSS/JS ESM（无框架、无打包器）。

## 硬性规则

- **改代码必须即时同步文档**：命令/参数、RPC 与 SSE 契约、事件字段、清单字段、部署流程、CI/构建行为一经改动，必须在同一次改动内更新对应文档（映射见文末「文档」表；契约类改 `doc/web-cli-implementation-spec.md`，运维类改 `doc/web-cli.md`）；`doc/` 有增删时同步更新本文件。不允许「先改代码、文档以后再补」。

## 开发命令（包管理器一律用 `pnpm`）

```bash
cargo run -p adm-cli -- serve --web-dir web   # 开发模式（前端从磁盘读，刷新即生效）
cargo build --release -p adm-cli              # 产物 target/release/adm
cargo test --workspace                        # Rust 单测（含 test_ui 代理/SSE timings）
pnpm typecheck                                # 前端类型检查（jsconfig + checkJs，改完必跑）
adm doctor                                    # 环境自检（docker / GPU / token / 残留容器）
```

## 工程结构

```
crates/adm-core/    业务逻辑（docker / ssh / 下载 / 模型管理），不依赖 axum/clap
  src/lib.rs        VERSION = workspace 版本
  src/app_state.rs  AppState（配置 / 启动锁 / 下载集合）
  src/ctx.rs        Ctx（state + paths + EventBus），Deref<Target=AppState> 兼容历史字段访问
  src/lifecycle.rs  cleanup_processes（SIGINT/SIGTERM 时停容器/杀进程树）
  src/common/       config / error / ssh(+ssh_pw) / types / utils（platform 等）
  src/pages/        index / hardware / model_list / settings / dgx_deploy / comfyui / tensorfold
crates/adm-server/  axum：router / rpc / events(SSE) / auth / static_files / test_ui
crates/adm-cli/     bin `adm`（clap；兼容命令 `adm-dgxSpark`）：serve（默认）/ status / model / config / logs / doctor / token / service / version
web/                前端源码（index.html + views/*.js + i18n.js + api.js + types.d.ts + model_types.json），include_dir 内嵌
 doc/                规格与方案文档
scripts/docker/     ComfyUI / TensorFold 镜像构建脚本与随仓库静态资源（不参与编译）
```

## HTTP 契约（契约源：`doc/web-cli-implementation-spec.md`）

- `POST /api/rpc/<cmd>`：40 个命令，参数 camelCase，返回 `{ok:true,data}` / `{ok:false,code,error}`（400/401/404/409/499/500）。
- `GET /api/events?topics=a,b`：SSE；缺省不含 `model-log`（需显式订阅）；心跳 15s。
- 鉴权：默认强制 token（`<data>/token`，首启生成）；浏览器登录换 HttpOnly cookie，CLI 用 `Authorization: Bearer`。
- 登录失败限速：同 IP 连续 5 次失败后 10s 内拒绝；Host 不做白名单校验（任意域名/IP 均可访问）。
- 静态：未登录 `GET /` 返回服务端内嵌登录页；登录后才下发 SPA。
- 内置测试页：`/test-ui/*` 为原生 HTML/CSS/ESM 聊天页，根路径 `/v1/*` 同源代理到运行中模型端口（`crates/adm-server/src/test_ui.rs`）；每轮显示 prefill / decode 速度。

## 前端约定

- **传输层只走 `web/api.js`**：`invoke(cmd,args)` → RPC；`listen(topic,cb)` → SSE，回调保留 Tauri 形状 `{payload}`。视图模块（`template / mount / unmount / handleTauriEvent`）与 `window.__adm_invoke` / `__adm_listen` / `__adm_state` / `openUrl` / `ADM` 名字不变。
- 全局事件监听只在 `index.html` `init()` 注册一次、永不释放；视图只做 DOM 更新。
- 远程访问：模型 WebUI 用 `location.hostname` 拼接；内嵌测试页用 `location.origin + "/test-ui/"`，不要写 `127.0.0.1`。
- 类型：全局声明在 `web/types.d.ts`，不得新增 `// @ts-nocheck`，用 JSDoc。

## Rust 侧约定

- 命令签名：`pub async fn xxx(ctx: Arc<Ctx>, args...) -> Result<T, AppError>`；CLI 与 HTTP 复用同一批函数。
- 事件出口只有 `ctx.emit(topic, json!({...}))`；面向用户的模型/容器日志走 `logger::model_log(&ctx, ...)`（先落盘 JSONL 再 emit，含 `model_id`/`stream`）。
- 数据目录：Linux `~/.local/share/com.adm.be/`，Windows 可执行文件同目录，`ADM_DATA_DIR` 可覆盖；配置 `config.json`、模型 `models/`、日志 `logs/YYYY-MM-DD.jsonl`（Linux 在 `<data>/logs`，Windows 在 `~/.adm-be/logs`；统一 JSONL，source=web/cli/docker/core）。
- 不要给事件改名或改字段：前端按名订阅（见下表）。

### 事件（名字/字段不可改）

| 事件 | 关键字段 |
|---|---|
| `download-progress` / `download-complete` / `download-cancelled` | `model_id`、`progress`、`speed`（可选） |
| `model-pull-progress` | `model_id`、`image`、`progress`（模型下载收尾、ComfyUI 拉镜、TensorFold 准备/启动拉镜） |
| `model-started` / `model-stopped` | `model_id`、`port` |
| `image-push-progress` / `model-sync-progress` | `ip`、`phase`、`percent`、`detail` |
| `dgx-zero-deploy` | `step`、`phase`、`detail` |
| `tensorfold-prepare` | `model_id`、`step`（0..=5 准备步骤；6 启动阶段）、`phase`、`detail`（`run` 时为当前动作）、`percent` / `eta_secs`（可选） |
| `sudo-permission-fixed` | `group`、`verified`、`needLogout` |
| `model-log` | `model_id`、`line`、`source` |

## 关键业务约束（改代码前必读）

- **引擎分发**：`start_model` 按清单 `engine` 走 vLLM（`start_vllm_docker`）/ SGLang（`start_sglang_docker`）/ ComfyUI（`start_comfyui_docker`）/ 多机（`start_multi_node`，双引擎）/ TensorFold（`start_tensorfold_dual_node`，双机 TP=2 + 视觉 sidecar，`tensorfold_prepare` 幂等准备）。容器名 `adm-<engine>-<model>[-rank-<R>]`（TensorFold：`adm-tensorfold-<model>-rank-{0,1}` / `-vision`）。
- **镜像**：由清单 `engine_image`（优先）/ `vllm_image` 唯一指定；拉取只在模型下载阶段（`finish_model_download`），启动只做预检。
- **参数权威源**：spark-arena/eugr 定制镜像 → `github.com/eugr/spark-vllm-docker`；官方镜像 → `docs.vllm.ai` + 镜像内 `vllm serve --help`。SGLang → 官方文档 + `sglang.launch_server --help`。
- **多机硬规则**：no-Ray（`--distributed-executor-backend mp`）；`--nnodes/--node-rank/--master-addr/--master-port/--headless/--tensor-parallel-size` 由后端统一追加，用户 `vllm_flags` 里不要写；worker 先起、head 后起。
- **启动防重**：`AppState.start_in_progress` + `StartGuard`；镜像与权重下载互斥（`pulling_images`）。
- **测试页 timings**：代理注入 `stream_options.include_usage`，在 `[DONE]` 前合成 llama.cpp 格式 `timings`（有单测）。
- **DGX 直连部署**：`dgx_deploy_run` 7 步幂等 + 回滚；**绝不 `netplan apply`**；提权走 stdin 送密码，密码不进 argv；事件 detail 统一 `redact()`。双轨 RoCEv2 扩展详见 `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` §4.7/§5.7（`multi_node_args.dual_rail` 默认 `true`、`rail2_ip_a=192.168.178.11`、`rail2_ip_b=192.168.178.12`；`dual_rail=false` 时仅配主轨，旧行为不变）。
- **TensorFold 双机（DeepSeek-V4.1-Flash-1214）**：镜像名由清单 `engine_image` 唯一指定，本机缺失时 `tensorfold_prepare` 步骤 1 / `start` 自动调 `model_list::pull_docker_image` 从 registry 拉取（进度 `model-pull-progress`；仍可用 `scripts/docker/dsv41-tensorfold/build-image.sh` 本地构建并 `--push`），worker 缺失/ident 不一致由 prepare `docker save | ssh docker load` 同步；参数从清单 `vllm_env` 解析（设置页「模型启动参数」的 `launch_params.port` / `launch_params.ctx_size` 覆盖清单 `PORT` / `CONTEXT`，不新增页面调参）；运行仅 Linux `dgx-spark-128G` 且需 2 台节点；第二轨不可达自动 WARN 降级单轨；Engram 源文件优先 ModelScope 国内镜像直连下载（失败回退 hf-mirror/hfd）；`tensorfold_busy` 与下载/启动互斥；日志走 `model_log`（tag `TENSORFOLD` 归 `docker` 源 / `model.runtime`）。详细契约见部署规格文档。
- **模型叠加层（`model_overlay`）**：`download_model` 要求基座就绪（`.done` + `local_weights_complete`）后，只复制 26 个待改写分片、未改写文件硬链接基座，并从清单 `repo` / `revision` 指向的**公开整包仓库**按 HTTP Range 取回替换张量（不访问 gated overlay 仓库、不需要 HF token、不重下整包）；在 `<data>/.overlay-tmp/<model_id>` 组装成功后原子 rename 到 `<data>/models/<model_id>`，写 `model_overlay.json` 审计；失败/取消清理暂存且不改基座；head 约需 121 GiB 增量，worker 的 TensorFold prepare 仍会 rsync 完整 198 GiB。详见 `doc/model-overlay.md`。
- **Docker 权限**：本机与远端统一 `docker_perm` 探测（按 socket 实际属组），pkexec 仅在存在图形会话时尝试，否则返回可复制的终端命令。

## 模型清单

模型清单通过 `include_str!` 编译期嵌入 `doc/model.json`（运行期不访问远程），改清单需重新编译二进制。关键字段：`model_download_files`（仓库条目 `org/name[/路径或通配]` 或完整 URL）、`model_overlay`（复用已下载基座：`base_model` / `repo` / `revision` / `tensor_template` / `tensors` / `layer_min` / `layer_max`；详见 `doc/model-overlay.md`）、`engine`、`engine_image`、`vllm_image`、`vllm_flags`、`vllm_env`、`vllm_extra_mounts`、`engine_command`、`engine_ready_patterns`、`engine_ready_probe`、`engine_ready_path`、`support_video`、`hidden_in_list`。`engine=tensorfold` 时只使用 `vllm_env`（参数白名单见规格 §4.2，其中 `PORT` / `CONTEXT` 可被设置页 `launch_params` 覆盖）与 `engine_image`，忽略 `vllm_flags` / `vllm_extra_mounts`。

## 构建与发布

- CI：`.github/workflows/build.yml`，`v*` 标签或手动 `workflow_dispatch` 触发；单 job `ubuntu-24.04-arm`（`aarch64-unknown-linux-gnu`），依次 `cargo test --workspace --target …` → `cargo build --release -p adm-cli --target …` → `strip` 打包 `dist/adm-dgxSpark-aarch64-linux.tar.gz`（内含 `/usr/bin/adm` 与 `/usr/bin/adm-dgxSpark` 兼容软链，不打 deb）→ 上传 artifact；标签构建再经 `softprops/action-gh-release` 发布。
- 版本号唯一真源：根 `Cargo.toml` 的 `[workspace.package] version`（用于 `adm version` 与更新检查）。
- CLI 命令名唯一真源：`adm-core` 的 `CLI_NAME`（clap 帮助名与登录页 token 提示均有单测对齐）。
- 前端修改必须同步 `pnpm typecheck`；Rust 改动跑 `cargo test --workspace`。

## 文档

| 文档 | 内容 |
|---|---|
| `doc/web-cli-implementation-spec.md` | 实施规格与进度（HTTP/SSE/CLI 契约、任务分解、偏差记录） |
| `doc/web-cli.md` | 部署与运维（systemd / 反代 / token / 排障） |
| `doc/dgx-direct-zero-deploy-plan.md` | DGX 双机直连部署方案 |
| `doc/logging.md` | 统一 JSONL 运行日志：schema、分类、jq 查询与 AI 分析用法 |
| `doc/minimax-h3-single-node-deploy-plan.md` | MiniMax-H3（ComfyUI）方案 |
| `doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md` | DeepSeek-V4.1-Flash-1214 双机部署实施规格（2× DGX Spark · TensorFold EXL3，已实现 v1） |
| `doc/model-overlay.md` | 模型叠加层（`model_overlay`）：复用已下载基座、公开仓 Range 取替换张量生成独立模型；磁盘/运行/验证说明 |
| `doc/python-uv-fastapi-refactor-plan.md` | Rust → Python + uv + FastAPI 重构实施规格（契约/接口/模块映射/任务分解/验收/实施记录，未施工） |
| `doc/model.json` | 模型清单（编译期嵌入二进制，运行期不访问远程） |
