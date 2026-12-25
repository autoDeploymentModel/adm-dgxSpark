<div align="center">

# ADM-BE

**Automatic Deployment Model — DGX Spark 大模型一键部署与运维控制台（单二进制 + Web 界面）**

把 vLLM / SGLang / ComfyUI 的容器编排、镜像拉取、权重下载、参数调优收进一个界面：选模型 → 点下载 → 点启动。断点续传、国内镜像加速、双机直连部署全部内置，让 GB10（DGX Spark / 128G 统一内存）上的推理部署从「翻文档敲命令」变成「点几下」。

![Binary](https://img.shields.io/badge/Binary-single%20adm--dgxSpark-blue?style=flat-square)
![Rust](https://img.shields.io/badge/Rust-2021_edition-000000?style=flat-square&logo=rust)
![Engine](https://img.shields.io/badge/Engine-vLLM%20%7C%20SGLang%20%7C%20ComfyUI-2496ED?style=flat-square&logo=docker)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

📬 项目地址 <https://github.com/autoDeploymentModel/adm-dgxSpark> ｜ 问题反馈 [GitHub Issues](https://github.com/autoDeploymentModel/adm-dgxSpark/issues) ｜ 欢迎扫码交流

<img src="https://raw.githubusercontent.com/autoDeploymentModel/.github/main/wx.png" alt="微信" width="180" />

</div>

---

## 目录

- [它是什么](#它是什么)
- [核心能力](#核心能力)
- [支持的模型](#支持的模型)
- [快速开始](#快速开始)
- [Web 控制台](#web-控制台)
- [CLI 参考](#cli-参考)
- [模型清单](#模型清单)
- [工程结构](#工程结构)
- [数据目录与日志](#数据目录与日志)
- [开发与测试](#开发与测试)
- [构建与发布](#构建与发布)
- [文档](#文档)
- [许可证](#许可证)

---

## 它是什么

ADM-BE 是面向 **DGX Spark（GB10 / sm_121）** 的本地大模型部署工具。推理引擎全部以 Docker 容器运行，权重以 HF safetensors 目录落盘到本机数据目录，镜像与启动配方由内置模型清单统一指定，用户只需要在浏览器里操作。

形态上它是**一个 Rust 二进制**：进程内跑 axum HTTP 服务并提供 Web 控制台（前端为原生 HTML/CSS/JS ESM，无框架、无打包器），同一个二进制同时提供 CLI 子命令，方便无头（headless）主机和 systemd 托管。

## 核心能力

- **多引擎自动分发** — 按清单 `engine` 字段走 vLLM / SGLang / ComfyUI 三条启动链路，容器命名 `adm-<engine>-<model>[-rank-<R>]`，同一套界面管理。
- **一键下载** — 整仓（`hfd.sh`）或逐文件两种清单模式；自动切换 hf-mirror 加速；`.part` / aria2 断点续传与实时速度显示。
- **镜像自动准备** — 下载完成时按 `engine_image` / `vllm_image` 拉取镜像（已存在则跳过），启动路径上只做预检，绝不等待拉取。
- **双机 / 多机集群** — DGX 双机光口直连一键部署（免密 SSH → 光口探测 → 固定 IP → 连通性 → Docker → 写回节点表）；多机 vLLM 严格走 no-Ray，`--nnodes` / `--node-rank` / `--master-addr` / `--tensor-parallel-size` 由后端统一追加。
- **视频生成** — MiniMax-H3（ComfyUI）单机部署：镜像与权重分开准备、互斥下载、状态可视，直出 768p/24fps 立体声视频，独立「视频生成」页管理。
- **内置测试台** — 原生 HTML/CSS/ESM 聊天页，经同源 OpenAI 代理到运行中的模型，直接测对话并查看每轮 prefill / decode 速度（代理合成 `timings`）。
- **统一日志** — web / CLI / docker / core 全部写入按日 JSONL（`logs/YYYY-MM-DD.jsonl`），字段含 `source` / `category` / `tag` / `model_id` / `stream`，便于 AI 与 jq 分析；设置页按日查看、导出 `.jsonl`、清除。详见 [`doc/logging.md`](doc/logging.md)。
- **安全默认** — 首启生成访问 token，浏览器登录换 HttpOnly cookie，CLI 走 `Authorization: Bearer`；登录失败按 IP 限速。
- **健壮退出** — SIGINT / SIGTERM 时停止容器并清理进程树，不留残留。

## 支持的模型

模型清单编译期嵌入二进制（源文件 `doc/model.json`，运行期不访问远程）。当前清单 7 个条目（模型列表显示 6 个），均为 `dgx-spark-128G` 适配：

| 模型 | 引擎 | 模态 | 体积 | 说明 |
| --- | --- | --- | --- | --- |
| **DeepSeek-V4-Flash-0731-CRACK** | vLLM（B12x 定制） | 纯文本 | 167 GB | DeepSeek-V4-Flash-0731 的社区去对齐（abliterated）权重，NVFP4 量化 + DSpark 投机解码（5 token） |
| **Qwen3.8-Flash-Next** | vLLM（PLE 补丁镜像） | 多模态 | 133 GB | NVFP4 量化 + MTP-3，600K 上下文（`PLE_FORCE_FP8=1` 必需） |
| **Qwen3.8-Flash-Next-Uncensored** | vLLM（PLE 补丁镜像） | 多模态 | 124 GB | 去对齐版，PLE n-gram 表 FP8 量化，比 RadixArk 版小 47 GiB |
| **Ling-3.0-flash-VL-fp8** | **SGLang** | 多模态 | 124 GB | 124B 总参 / 5.5B 激活，262K 上下文；**需多机部署（2 节点）** |
| **DeepSeek-V4.1-Flash-1214** | **TensorFold**（双机 TP=2） | 文本 / 多模态 | ≈198 GB 权重 + ≈189 GB Engram | EXL3 mul1 2.92bpw，1M 上下文 / 4 并发；**需 2 台 DGX Spark；镜像按清单 `engine_image` 从 registry 拉取（也可用 `build-image.sh` 本地构建并推送）** |
| **DeepSeek-V4.1-Flash-1214-Ablit** | **TensorFold**（双机 TP=2） | 文本 / 多模态 | ≈121 GB 增量（复用已下载基座；仅下载 651 MB 替换张量） | 去审查（abliterated）版：复用已下载的 `DeepSeek-V4.1-Flash-1214`，仅叠加 104 个 EXL3 `attn.wo_b` 替换张量（L10–35）；独立模型目录，**下载前需先下载基座**，详见 [`doc/model-overlay.md`](doc/model-overlay.md) |
| **MiniMax-H3-ComfyUI** | **ComfyUI** | 视频生成 | ≈67 GB | NVFP4-AWQ 编码器 + int8 剪枝 DiT（FL2VA / Ref2VA），原生音视频 768p/24fps + 立体声；在「视频生成」页准备与启动，不在模型列表显示 |

对话类模型均支持工具调用与思维链，标注「多模态」的额外支持图像输入。参数随镜像走，不同架构（B12x MLA / NoPE-MLA / qwen3.5-moe 系）的内核与参数**不可跨架构照抄**，具体配方由清单内 `vllm_flags` / `vllm_env` 固定。

> 清单内置于二进制，随版本发布；本表为写入时快照，以应用内「模型列表」实际显示为准。

## 快速开始

### 前置条件

| 依赖 | 说明 |
| --- | --- |
| DGX Spark（GB10 / 128G 统一内存） | 目标机型；多模态/大模型需要 2 台 |
| Docker | 全部推理引擎以容器运行，需当前用户有 docker 权限 |
| 一个 DGX 能访问的网络 | 下载权重、拉取镜像；国内环境会按需走 hf-mirror / docker 加速器 |

### 一键安装（Ubuntu arm64 / DGX Spark）

```bash
curl -fsSL -o install.sh https://raw.githubusercontent.com/autoDeploymentModel/adm-dgxSpark/main/install.sh
sudo bash install.sh
```

脚本会解析 GitHub 最新 Release，下载 `adm-dgxSpark-aarch64-linux.tar.gz`，安装到 `/usr/local/bin/adm-dgxSpark`，写入并启用开机自启的 `adm-dgxSpark.service`（`serve --host 0.0.0.0 --port 7788`），最后打印访问地址、token 路径与最近 60 行服务日志。

- **重复执行即升级** — 与已安装版本按 `sort -V` 比较，已是最新则跳过下载与重启。
- **失败回滚** — 新二进制 `adm-dgxSpark version` 校验不通过时自动还原旧版本。
- **运行用户** — 取执行 `sudo` 的用户，该用户需在 `docker` 组，否则容器 / 模型功能不可用（脚本会给出提示）。
- **平台限制** — 仅支持 Ubuntu aarch64 + systemd；缺少 `curl` 时脚本会自动用 apt 安装。

安装后浏览器打开 `http://<主机IP>:7788/`，token 在 `~/.local/share/com.adm.be/token`（`sudo cat` 查看，首次启动生成）。

### 手动安装

从 [Releases](https://github.com/autoDeploymentModel/adm-dgxSpark/releases) 下载 `adm-dgxSpark-aarch64-linux.tar.gz`（Ubuntu arm64），解压到 `/` 即得 `/usr/bin/adm-dgxSpark`：

```bash
sudo tar -xzf adm-dgxSpark-aarch64-linux.tar.gz -C /
```

或从源码构建：

```bash
cargo build --release -p adm-cli      # 产物 target/release/adm-dgxSpark
```

### 启动

```bash
adm-dgxSpark                          # 等价于 adm-dgxSpark serve，默认 0.0.0.0:7788
adm-dgxSpark serve --port 7788 --open # 指定端口并打开浏览器
adm-dgxSpark serve --no-auth          # 仅限隔离内网：关闭鉴权
adm-dgxSpark token                    # 查看访问 token（首启自动生成）
```

浏览器打开 `http://<主机IP>:7788`，用上述 token 登录即可。`adm-dgxSpark doctor` 可在启动前自检环境（docker / GPU / 端口 / 数据目录 / token 权限 / 残留容器）。

### 以系统服务运行（Linux）

一键安装脚本已包含 systemd 单元；手动安装时可自行生成：

```bash
sudo adm-dgxSpark service install           # 写入 /etc/systemd/system/adm.service
sudo adm-dgxSpark service install --print   # 只打印单元内容，不写文件
```

### 典型使用流程

1. 「模型列表」选择适配机型 → 找到目标模型 → 点**下载**（镜像随下载阶段一并准备）。
2. 下载完成后点**启动**，等待就绪，在卡片上点**打开 WebUI**（多机模型会自动完成节点部署）。
3. 到「测试」页对内嵌测试台发请求，查看 prefill / decode 速度。
4. 「视频生成」页独立准备 MiniMax-H3 的镜像与权重并启动 ComfyUI。

## Web 控制台

| 页面 | 路由 | 作用 |
| --- | --- | --- |
| 模型列表 | `#/list` | 适配机型过滤、下载 / 启动 / 停止模型、打开 WebUI |
| 视频生成 | `#/video` | MiniMax-H3（ComfyUI）镜像与权重准备、启停、打开 WebUI |
| 设置 | `#/settings` | 模型启动参数、Docker 镜像 / 代理、DGX 直连配置、外观主题、运行日志、版本与关于 |
| 测试 | `#/test` | 内嵌原生聊天页，对运行中的模型做标准 OpenAI 对话与速度测试 |

**HTTP 契约**（契约源 `doc/web-cli-implementation-spec.md`）：

- `POST /api/rpc/<cmd>` — 38 个命令，参数 camelCase，返回 `{ok:true,data}` 或 `{ok:false,code,error}`（400/401/404/409/499/500）。
- `GET /api/events?topics=a,b` — SSE 事件流，心跳 15s；缺省不订阅 `model-log`。
- 鉴权：默认强制 token；浏览器登录换 HttpOnly cookie，CLI 用 `Authorization: Bearer`。
- 静态资源：未登录访问 `GET /` 返回内嵌登录页，登录后才下发 SPA。
- 内置测试页：`/test-ui/*` 为原生 ESM 页面，根路径 `/v1/*` 同源代理到运行中模型端口；每轮显示 prefill / decode 速度。

主要事件（名字与字段稳定，前端按名订阅）：

| 事件 | 关键字段 |
| --- | --- |
| `download-progress` / `download-complete` / `download-cancelled` | `model_id`、`progress`、`speed` |
| `model-pull-progress` | `model_id`、`image`、`progress` |
| `model-started` / `model-stopped` | `model_id`、`port` |
| `image-push-progress` / `model-sync-progress` | `ip`、`phase`、`percent`、`detail` |
| `dgx-zero-deploy` | `step`、`phase`、`detail` |
| `sudo-permission-fixed` | `group`、`verified`、`needLogout` |
| `model-log` | `model_id`、`line`、`source` |

## CLI 参考

```
adm-dgxSpark [serve] [--host <ADDR>] [--port <PORT>] [--web-dir <DIR>]
             [--token <TOKEN>] [--no-auth] [--open] [--no-auto-permission]
adm-dgxSpark status [--json]                     运行态摘要（需服务已启动）
adm-dgxSpark model list [--json]                 列出本地模型
adm-dgxSpark model start <MODEL_ID> [--device <DEV>]  启动模型
adm-dgxSpark model stop                          停止当前模型
adm-dgxSpark model download <MODEL_ID>           下载模型
adm-dgxSpark model cancel <MODEL_ID>             取消下载
adm-dgxSpark config get [KEY]                    读取配置（缺省输出整份 JSON）
adm-dgxSpark config set KEY VALUE                修改配置项
adm-dgxSpark logs [--date YYYY-MM-DD] [-f] [--json]  查看运行日志（-f 持续输出；--json 原始 JSONL）
adm-dgxSpark doctor [--json]                     环境自检
adm-dgxSpark token [--rotate]                    查看 / 重新生成 token（重启后生效）
adm-dgxSpark service install [--print] [--user U]  安装 systemd 单元（Linux）
adm-dgxSpark service uninstall [--print]         卸载 systemd 单元
adm-dgxSpark version                             打印版本
```

`status` / `model` 需要服务已启动（自动发现端口并读取 `<data>/token`）；`config` / `logs` 在服务未启动时直接读本机文件。

## 模型清单

模型列表来自内置于二进制的 `doc/model.json`（运行期不访问远程）。除下载清单外，每个模型可携带：

| 字段 | 说明 |
| --- | --- |
| `model_download_files` | 统一下载清单：仓库条目 `org/name[/路径或通配]` 或完整文件 URL，**两者不可混用** |
| `model_overlay` | 模型叠加层（复用已下载基座）：`base_model` / `repo` / `revision` / `tensor_template` / `tensors` / `layer_min` / `layer_max`；只复制基座副本并从公开整包仓库按 HTTP Range 取回替换张量，不重下整包。**基座必须先下载完成**；详见 [`doc/model-overlay.md`](doc/model-overlay.md) |
| `model_support_devices` | 支持的机型列表，空数组表示全机型可用 |
| `engine` | `vllm`（缺省）/ `sglang` / `comfyui` / `tensorfold`（双机 TP=2，只使用 `vllm_env` 与 `engine_image`） |
| `engine_image` | 引擎镜像，为空回退 `vllm_image` |
| `vllm_flags` / `vllm_env` / `vllm_extra_mounts` | 模型专属启动参数 / 环境变量 / 附加挂载，最后追加、优先级最高 |
| `engine_command` / `engine_ready_patterns` / `engine_ready_probe` | 自定义容器入口 / 就绪关键字 / HTTP 就绪探针 |
| `support_video` / `hidden_in_list` | 标记视频模型 / 不在列表显示（如 ComfyUI 条目） |

设置页「模型启动参数」仅保留最大上下文长度（下拉：256K / 512K / 768K / 1M，默认 512K）/ 共享内存 / 监听端口，并以 `extra_args`、`extra_env` 兜底；TP、显存占比、量化、KV Cache、调度、parser 等推理参数全部以模型清单 `vllm_flags` 为准（内置清单唯一权威源）。

> ⚠️ 镜像来源决定参数权威：spark-arena/eugr 定制镜像以 [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) 为准，官方镜像以 [docs.vllm.ai](https://docs.vllm.ai) 与镜像内 `vllm serve --help` 为准；SGLang 以官方文档与 `sglang.launch_server --help` 为准。**多机模式不要手动写 `--distributed-executor-backend` / `--nnodes` / `--node-rank` / `--master-addr`**，这些由后端自动追加。

## 工程结构

```
crates/adm-core/     业务逻辑（docker / ssh / 下载 / 模型管理），不依赖 axum / clap
  src/lifecycle.rs   退出清理（停容器 / 杀进程树）
  src/pages/         index / hardware / model_list / model_overlay / settings / dgx_deploy / comfyui
crates/adm-server/   axum：静态资源、RPC、SSE、鉴权、test_ui 同源代理
crates/adm-cli/      bin `adm-dgxSpark`（clap）：serve / status / model / config / logs / doctor / token / service
web/                 前端源码（index.html + views/*.js + i18n.js + api.js + types.d.ts），编译期内嵌
doc/                 规格与方案文档
scripts/docker/      ComfyUI 镜像与权重脚本（不参与编译）
```

前端传输层只走 `web/api.js`：`invoke(cmd,args)` → RPC，`listen(topic,cb)` → SSE，视图只做 DOM 更新；全局事件监听在 `index.html` 的 `init()` 注册一次。

## 数据目录与日志

- **Linux**：`~/.local/share/com.adm.be/`（`config.json`、`models/`、`logs/`、`token`）
- **Windows / 兜底**：可执行文件同目录
- **覆盖**：设置环境变量 `ADM_DATA_DIR`

日志按日期落盘为 **JSONL**：`logs/YYYY-MM-DD.jsonl`（Linux 在 `<data>/logs`，Windows 在 `%USERPROFILE%\.adm-be\logs`；一天一个文件，保留 7 天），每行一个 JSON 对象，`source=web|cli|docker|core`、`category` / `tag` / `model_id` / `stream` 等字段用于分类检索；面向用户的模型 / 容器输出同一份日志并经 SSE 推送。设置页「运行日志」可按日期查看（格式化文本）、导出 `.jsonl`、清除；CLI 用 `adm-dgxSpark logs --json`。格式与 jq 示例见 [`doc/logging.md`](doc/logging.md)。

## 开发与测试

| 依赖 | 版本 | 用途 |
| --- | --- | --- |
| [Rust](https://www.rust-lang.org/tools/install) | stable | 编译 `adm-dgxSpark` 单二进制 |
| [Node.js](https://nodejs.org/) | 22+ | 仅用于 `pnpm typecheck`（前端零构建） |
| [pnpm](https://pnpm.io/) | 9+ | 包管理器（**不要用 npm / yarn**） |
| Docker | 近期版本 | 全部推理引擎以容器运行 |

```bash
pnpm install
pnpm dev            # cargo run -p adm-cli -- serve --web-dir web --no-auth --port 7788
cargo test --workspace   # Rust 单测（含 test_ui 代理 / SSE timings）
pnpm typecheck      # 前端类型检查（jsconfig + checkJs，改完必跑）
cargo build --release -p adm-cli
```

开发时加 `--web-dir web` 可让前端从磁盘读取，改完刷新浏览器即生效；正式构建时 `web/` 由 `include_dir!` 内嵌进二进制。前端修改必须同步跑 `pnpm typecheck`，Rust 改动跑 `cargo test --workspace`。

## 构建与发布

CI 配置在 `.github/workflows/build.yml`：推送 `v*` 标签触发，Ubuntu arm64（`aarch64-unknown-linux-gnu`）测试、构建并发布 Release（`adm-dgxSpark-aarch64-linux.tar.gz`，仅二进制）。仓库根目录的 `install.sh` 即以下载该产物并注册 systemd 服务的方式完成一键安装 / 升级。

```bash
git tag v1.0.7
git push origin v1.0.7
```

版本号唯一真源为根 `Cargo.toml` 的 `[workspace.package] version`。

## 文档

| 文档 | 内容 |
| --- | --- |
| `AGENTS.md` | 架构与全部技术决策的单一真源 |
| `doc/web-cli-implementation-spec.md` | HTTP / SSE / CLI 契约与实施进度 |
| `doc/web-cli.md` | 部署与运维（systemd / 反向代理 / token / 排障） |
| `doc/vllm-deployment.md` | vLLM 部署全流程、参数表、排查 |
| `doc/dgx-direct-zero-deploy-plan.md` | DGX 双机直连一键部署方案 |
| `doc/minimax-h3-single-node-deploy-plan.md` | MiniMax-H3（ComfyUI）单机视频生成方案 |
| `doc/model-overlay.md` | 模型叠加层（`model_overlay`）：复用已下载基座、Range 取替换张量生成独立模型 |
| `doc/model.json` | 模型清单（编译期嵌入二进制，运行期不访问远程） |

## 许可证

本项目基于 **MIT 许可证** 开源。

```
MIT License

Copyright (c) 2026 ADM

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
