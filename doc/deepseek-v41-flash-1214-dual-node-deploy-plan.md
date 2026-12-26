# DeepSeek-V4.1-Flash-1214 双机部署实施规格（2× DGX Spark · TensorFold · EXL3 TP=2）

> **唯一施工依据**：面向执行者（AI Agent / 工程师）。按 §8 顺序执行；文件路径、函数 / 命令 / 事件 / 容器 / 挂载名、常量逐字照做，不得跳步、不得自行发明契约。
> 目标机型：2× DGX Spark（GB10，128 GB 统一内存/台，ARM64 · CUDA 13 · sm_121），CX7 双轨 RoCEv2 直连（默认双轨；第二轨不可达自动降级单轨）。**head = rank 0 = ADM-BE 所在机；worker = rank 1 = `multi_node_args.nodes[1]`**。
> 上游配方：`https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`（`main` / tag `v1.4.5`，补丁 0001–0110）。
> 状态：**已实现（v1，2026-12-16；2026-12-17 交互简化：取消准备/提示弹窗，启动按钮自动准备+显示阶段状态）**：core 准备/启停与看门狗、双轨设置与一键部署、RPC 38→40、前端卡片自动准备与按钮状态、`scripts/docker/dsv41-tensorfold/build-image.sh` 与内嵌静态资源均已落地；`cargo test --workspace`、`pnpm typecheck` 通过。实现时同次同步 `doc/web-cli-implementation-spec.md`、`doc/model.json`、`doc/web-cli.md`、`AGENTS.md`。

## 1. 目标与范围

在首页模型卡片上支持 **DeepSeek-V4.1-Flash-1214（EXL3 mul1）双机 TensorFold（TP=2）**：设置页「DGX直连配置」增加双轨 RoCEv2 配置并把一键部署扩展为配两个 PCIe twin 网口，TensorFold 用双轨通信（第二轨不可达自动降级单轨）；卡片「启动」自动准备（镜像 / 主权重 / Engram / 资产 / 指纹，未完成项直接执行）并在按钮上显示阶段状态，`start_model` / `stop_model` 启停两 rank + 视觉 sidecar，对外提供 `http://<head>:<PORT>/v1` 的 OpenAI/Anthropic 兼容接口；日志写入统一 JSONL。

### 1.1 已锁定决策（不再讨论）

| # | 决策 | 结论 |
|---|---|---|
| D1 | 入口 | **首页模型卡片**（`web/views/model_list.js`）：不新增底部 Tab / 路由 / 独立视图，不设 `hidden_in_list`；卡片不设「准备」按钮；点「启动」时自动检测全部准备逻辑，未完成项直接执行 `tensorfold_prepare` 后继续启动（不弹窗），阶段/进度显示在「启动」按钮上 |
| D2 | 镜像 | 镜像名由内置 `model.json` 的 `engine_image` 指定，缺失时 prepare 步骤 1 / start 按该字段从 registry `docker pull`（复用 `pull_docker_image`：多源回退 / 空闲超时重试一次 / untagged tag 修正 / `model-pull-progress`）；仍可用 `scripts/docker/dsv41-tensorfold/build-image.sh` 本地构建并 `--push` 到 registry（`--tag` / `--base` / `--save` 可选，§3.4），不再要求本地构建；worker 由 prepare 用 `docker save \| ssh docker load` 同步 |
| D3 | 双轨网络 | **默认双轨**：设置页「DGX直连配置」新增「双轨 RoCEv2」配置（`multi_node_args.dual_rail` 默认 `true`、`rail2_ip_a="192.168.178.11"`、`rail2_ip_b="192.168.178.12"`）；扩展 `dgx_deploy` 一键直连：主轨沿用 `192.168.177.11/12/24`，PCIe twin 第二网口配 `rail2_ip_a`/`rail2_ip_b`（同 /24），写进同一份 `/etc/netplan/40-cx7.yaml`（写前备份 `.adm-bak`，已部署单轨机器可幂等补配）；TensorFold 按上游 `rails()` + `probe_rails()` 自动取双轨，第二轨不可达/未配置 → WARN 并降级单轨，不阻断；`dual_rail=false` 时仅单轨 |
| D4 | Engram 下载 | 优先 **ModelScope 国内镜像**（`deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `master`，文件大小/sha256 与 HF pin 修订 `1589ebaa` 一致）直连下载 4 个文件（`download_with_resume` 断点续传 `.part` + `download-progress` 进度），失败回退 `hfd.sh`（hf-mirror / 代理 / 续传）；落 `<data>/tensorfold/cache/engram-src-<rev8>/` |
| D5 | 参数 | **全部在模型清单 `vllm_env`**（上游 `config.sh` 同名 `KEY=VALUE`；缺省 = 内置默认 = 上游默认）；不新增 `Settings` / `config.json` 字段、无页面调参 UI |
| D6 | 看门狗 | Rust 异步任务（本机 0.5s 采样 + SSH 读 worker `/proc/meminfo`，软/硬门槛触发后 `docker kill` 两 rank 并记日志；软门槛低于引擎 `FLOOR_HARD_GIB`） |
| D7 | DERISKED 变体 | 不做（不新增清单条目 / 分支） |
| D8 | 命名 | `engine: "tensorfold"`；`model_id: "DeepSeek-V4.1-Flash-1214"`；容器 `adm-tensorfold-<model_id>-rank-{0,1}` / `adm-tensorfold-<model_id>-vision`；新事件 `tensorfold-prepare` |
| D9 | 冒烟失败 | 记 WARN 日志，**保持运行**（不回滚） |
| D10 | API Key | 首期 `API_KEY=0`；不实现 `--api-key-file` / key 文件 |

**范围外（禁止顺手实现）**：DERISKED 变体；新底部 Tab / 路由 / `web/views/dualnode.js` / `hidden_in_list: true`；除 §4.7 双轨三字段外的 `Settings` / `config.json` 新字段、TensorFold 页面调参表单；单机回退；改动既有 vLLM / SGLang / ComfyUI / 多机行为与既有事件字段；`dgx_deploy` 既有 7 步编号 / `dgx-zero-deploy` 事件形状；修改主轨常量 `IP_A`/`IP_B` 或支持 ≥3 条轨。

## 2. 硬性不变量

1. **只新增 `engine == "tensorfold"` 分支**：`start_model_inner` 在 `comfyui` 分支之后、目录模型通用分支之前分发到 `tensorfold::start_tensorfold_dual_node`；其它引擎零改动。
2. **`Settings` / `config.json` 只新增 §4.7 的 `MultiNodeArgs` 双轨三字段**（`dual_rail` / `rail2_ip_a` / `rail2_ip_b`，均 `#[serde(default)]` 向后兼容旧配置）；TensorFold 参数只由清单 `vllm_env` 解析（§4.2）；不改 `RemoteModel`。`AppState` 可新增运行时锁字段（允许；非配置）。
3. **单入口 + 幂等 + 互斥**：`tensorfold_prepare` 探测已完成步骤并跳过；与 `start_model` / `stop_model` / `download_model` 互斥（`AppState.tensorfold_busy: Mutex<Option<String>>` + RAII 守卫；模型运行中或 `start_in_progress` 中拒绝 prepare，获锁后复核两者）。
4. **启动顺序**：清残留 → 端口检查 → 发布「启动中」运行态（供 `stop_model` 取消与退出清理）→ 内存准入 → 看门狗 → vision sidecar → **rank1（worker）** → **rank0（head）** → 就绪轮询 → 冒烟；任一失败全量回滚（两 rank 容器 + vision + 看门狗 + 运行态）。启动/准备/存活探测连续 3 次 SSH 或 docker 失败按探测失败立即报错，不空等超时。
5. 事件只经 `ctx.emit`，用户日志只经 `logger::model_log(ctx, model_id, level, tag, line, "stdout"|"stderr")`；既有事件名/字段不得改。
6. SSH 只用密钥 `common::ssh::ssh_run`；远端命令逐参 `sh_quote`；rank-secret 不进日志 / 事件 / argv。
7. 运行环境仅 Linux（对象固定 `dgx-spark-128G`）；非 Linux 报错「仅支持 Linux DGX Spark」。
8. 完成后 `cargo test --workspace`、`pnpm typecheck` 全绿；同步更新 §8 所列文档 / 清单。

## 3. 上游配方（照抄常量）

### 3.1 版本 pin 与镜像

| 项 | 值 |
|---|---|
| Base 镜像 | `nvcr.io/nvidia/pytorch:26.07-py3` |
| TensorFold | `https://github.com/ashhart/TensorFold.git` @ `83b5b7f186570f74066f31454b43f499d54a8628`（应用 `zig/patches-upstream/` 全部补丁；pin tag `v1.4.5` 为 0001–0110，含主机程序缓存上限 0080 / 多流竞态 0079 / 会话恢复 fail-fast 0094 等修复，以实际检出为准） |
| Zig | `0.17.0`，sha256 `9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8`；mirror `https://zig.linus.dev/zig` |
| xgrammar | `v0.2.8` @ `97787376faee5ed8466cfad57c99855e4ce2f6aa` |
| 编解码 | libjpeg-turbo `3.1.4.1`（sha256 `ecae8008…`）、libwebp `1.6.0`（sha256 `e4ab7009…`） |
| 镜像 tag | `tensorfold-dsv41:dsv41-mul1-tp2-<hash12>`（`v1.4.5` 计算结果为 `b8fada8cbca9`；旧 `v1214` 为 `c2340e605303`）；`hash12 = sha256(patches-upstream/*.patch + zig/Dockerfile + "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE")` 前 12 位；`LABEL tf.hash=<hash12>` |
| 资产生成参考 | TensorFold @ `c4646171139ee8a3c38103eaa1699dad226ec12b`；recipe `https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git` @ `c2ff5c723979b258dd40dbbc8177d19b2911ee45`（patches `391d677b300d9b53e64f4265a261c0b329ea58e0`；tools 取 `engine/zig/tools/zig`） |
| 主权重 | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`（EXL3 `mul1` 2.92 bpw） |
| Engram | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522`；文件 `model-00047-of-00048.safetensors`（`101535150936` 字节）、`model-00048-of-00048.safetensors`（`101537926640` 字节）、`model.safetensors.index.json`、`config.json`；国内镜像 ModelScope `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `master`（同名文件大小与 sha256 一致；下载地址 `https://www.modelscope.cn/models/<repo>/resolve/master/<file>`） |

**`scripts/docker/dsv41-tensorfold/build-image.sh` 合同**：可重复执行；克隆/复用上游 pin commit，以上游 `zig/Dockerfile` + `zig/patches-upstream/` 为 context 执行 `docker build`（`--build-arg BASE_IMAGE/TF_REPO/TF_REF/ZIG_VERSION/ZIG_SHA256/ZIG_MIRRORS/IMAGE_HASH`）；`--tag` 可覆盖 tag、`--base` 覆盖基础镜像、`--save` 导出 `<basename>.tar.gz` + `.sha256`、`--push`（可选，GHCR 等）；构建后断言镜像内 `/opt/tensorfold/bin/{tensorfold-dsv41,tf-dsv41,tf-dsv41-token-map,tf-dsv41-assets,tf-dsv41-engram-pack}` 与 `/opt/tensorfold/share/tp_mailbox.fatbin` 存在。镜像含 `PATH=/opt/tensorfold/bin`、`LD_LIBRARY_PATH=/opt/tensorfold/lib`，约 25 GB；构建期依赖 nvcr.io / apt / zig 源 / GitHub / libjpeg / libwebp 网络。

**随仓库静态资源**（`scripts/docker/dsv41-tensorfold/`，`tensorfold.rs` 用 `include_str!` / `include_bytes!` 编译进二进制，**不依赖运行期安装目录**）：`seccomp-io-uring.json`（上游 `scripts/seccomp-io-uring.json` 原样）、`vision/{vision_encoder.py,video_frames.py,inference/{config.json,image_processor.py,vision.py}}`（上游 `v1.4.5` `tools/vision/` 原样，含 `{"ping":true}` 健康探针与 EXIF 方向处理；旧 `v1214` 侧车缺 ping 会与引擎 0087 健康检查不兼容）、`NOTICE`（保留 Apache-2.0 归属）。

### 3.2 权重 / Engram / 资产

- **权重**：<data>/models/<model_id>/ 必备 config.json、tokenizer.json、model.safetensors.index.json，且 config.json 的 quantization_config.quant_method=="exl3"、codebook=="mul1"；`rsync -a --delete <head_model_dir>/ <worker>:<worker_model_dir>/`。
- **Engram 打包**（容器 `--rm --network none --user $(id -u):$(id -g)`）：`<image> tf-dsv41-engram-pack pack /hf/<src_basename> /out --rank <r> --world 2`（`-v <src>:/hf:ro -v <out>:/out`）；输出 `engram-l1-r{r}of2.bin`、`engram-l14-r{r}of2.bin`（≈94 GiB/rank）；rank1 先打 staging 再 rsync 到 worker，成功后删 staging。
- **运行时资产**（head 生成，`--network none`；参考树缓存 `<data>/tensorfold/refs/{tf-<rev8>,tools-<rev8>}`，由程序从**内嵌参考树**落地：`scripts/docker/dsv41-tensorfold/ref-bundle/`（TensorFold c464617 + recipe 391d 三个补丁后的完整源码 + recipe `engine/zig/tools/zig` 完整脚本树（含 `triton_fill.py` / `dsv41_rope_tables.py` / `dsv41_triton_options.json` 及 `dsv41_triton/dsv41_zig_triton` 自研 Triton kernel 包与 `dsv41_m1_capture.py` 等编译依赖），`SHA256SUMS` 校验）编译进二进制（`pages/tensorfold_ref_bundle.rs` 的 `REF_BUNDLE_FILES`），准备阶段 `materialize_ref_bundle` 解压并逐文件校验，**不再访问 GitHub / 不走任何下载流程**）：
  - `tf-dsv41-token-map --tokenizer /model/tokenizer.json --config /model/config.json --output /assets/engram-token-map.bin`
  - `python3 /tools/dsv41_rope_tables.py --config /model/config.json --rows (CONTEXT+2048) --out /assets/rope.bin`（`-e PYTHONPATH=/ref/src -e HOME=/tmp`；期望字节 `16+2*(CONTEXT+2048)*64*4`）
  - `python3 /tools/triton_fill.py sigs --py /ref/src --out /assets/sigs.json`（`-e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton-cache`）
  - 每 rank `r∈{0,1}`：`tf-dsv41-assets aot-needs /assets/sigs.json /assets/needs-r{r}.json`（env = serve env 1:1 + `TF_TP_RANK=r`）→ `python3 /tools/triton_fill.py compile --py /ref/src --needs /assets/needs-r{r}.json --options /tools/dsv41_triton_options.json --arch 121 --have /assets/aot --out /assets/aot`（`--gpus all`）
  - 完成条件：`engram-token-map.bin`、`rope.bin`、`aot/aot.json` 非空；整目录 rsync 到 worker。

### 3.3 运行时命令与容器参数

- **通用 docker 参数**（两 rank）：`--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband --security-opt seccomp=<seccomp 文件> --log-driver json-file --log-opt max-size=100m --log-opt max-file=3` + 挂载 `/model:ro`、`/engram:ro`、`/assets:ro`、`/prepared`、`/sessions`、`/cache`、`/run/secrets/rank-secret:ro`。
- **rank0 命令**：`tensorfold-dsv41 serve /model --host 0.0.0.0 --port <PORT> --name <SERVED_NAME> --context <CONTEXT> --parallel <PARALLEL> --max-tokens <MAX_TOKENS>` + `--no-thinking`（THINKING=0）+ `--no-drafts`（DRAFTS=0）+ `--reasoning-effort <REASONING_EFFORT>`（非空时）。
- **rank1 命令**：`tf-dsv41 follow /model /assets`。
- **vision sidecar**（仅 `VISION=1`）：`<vision_container> --init --gpus all --network host --memory=6g -e VISION_PRELOAD=1 -v <模型目录>:/model:ro -v <vision 目录>:/vision:ro --entrypoint python3 <image> /vision/vision_encoder.py --model /model --host <bind> --port 18950 --max-images <VISION_MAX_IMAGES> --max-rows <VISION_MAX_ROWS>`；等端口监听 ≤ `VISION_WAIT=300s`；bind=`127.0.0.1`（head，`VISION_ON_WORKER=0`）或 worker CX7 地址（`VISION_ON_WORKER=1`，`doc/model.json` 默认值：head 还要跑 ADM/桌面，sidecar 放 worker 给 head 腾出约 1–2 GiB）。
- **rank secret**：32 随机字节 base64（mode 600）→ head `<data>/tensorfold/state/rank-secret`，scp 到 worker `~/.local/state/dsv41-tensorfold/rank-secret`（目录 chmod 700）；容器 env `TF_RANK_SECRET_FILE=/run/secrets/rank-secret`。
- **seccomp**：head `<data>/tensorfold/state/seccomp-io-uring.json` + worker `~/.local/state/dsv41-tensorfold/seccomp-io-uring.json`（均来自内嵌资源，mode 600）。
- **每 rank 追加 env**：`TF_TP_MASTER=<head CX7 源地址>`、`TF_TP_PORT=<dist_init_port>`、`TF_TP_DEVICE=0`、`TF_TP_RANK=0|1`、`TF_TP_ROCE_HCA=<该 rank HCA 列表（逗号分隔，主轨在首位）>`、`NCCL_SOCKET_IFNAME=<该 rank 主网卡>`、`NCCL_IB_HCA=<该 rank HCA 列表>`、`NCCL_IB_GID_INDEX=<GID index>`。
- **设置页额外环境变量（`multi_node_args.extra_env`）**：每行 `KEY=VALUE`（忽略空行 / `#` 注释；键须 `[A-Z0-9_]` 且长 > 1、值非空，否则忽略并 WARN）先以 `-e KEY=VALUE` 注入两 rank；随后注入本方案固定基线 / 派生 / 每 rank / 清单 `vllm_env` 透传（同名键后者生效，被覆盖的 extra_env 键记 WARN）。用途：`NCCL_DEBUG=TRACE` / `NCCL_SOCKET_NTHREADS=1` 等排查变量。
- **就绪**：轮询 `GET http://127.0.0.1:<PORT>/v1/models`（5 s 间隔，`WAIT_TIMEOUT=2400s`），同时检查两容器非 Exited/Dead。
- **冒烟**：`POST /v1/chat/completions` body `{"model":"<SERVED_NAME>","max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"What is 17 * 23? Reply with the number only."}]}` → `choices[0].message.content` 非空；失败按 D9。
- **内存**：启动准入两台 `MemAvailable ≥ MIN_AVAIL_GIB`（默认 110；`MIN_AVAIL_WAIT_S=120`）；看门狗 `MEMGUARD_GIB=0.5` 持续 `MEMGUARD_HOLD_S=4s` 或连续 2 次采样 `< MEMGUARD_HARD_GIB=0.25` → `docker kill` 两 rank（只作最后保护：引擎允许正常服务回落至 `TF_DSV41_FLOOR_HARD_GIB=2.0`，260K 上下文请求 prefill 瞬时回落约 1.1–1.4 GiB；head 仅 3.42 GiB 基线时实测谷值 0.81 GiB，故清单默认 `VISION_ON_WORKER=1` + `POOL_TOKENS=1048576` 给 head 预留 ≥2 GiB 裕量，门槛低于该谷值避免误杀）；固定 env `TF_DSV41_FLOOR_GIB=3.5` / `TF_DSV41_FLOOR_HARD_GIB=2.0` / `TF_DSV41_SERVE_DIP_GIB=2.0`。
- **磁盘参考**：head ≥ 600 GiB、worker ≥ 300 GiB（仅预检 WARN，不阻断）。**GPU 锁频**：两台人工执行 `nvidia-smi -lgc 0,2200`（不自动提权）。
- **固定基线 env（`build_engine_env` 必含；值为字面量）**：

```
TF_EXPERIMENTAL=deepseek  TF_TP_WORLD=2  TF_COMM_BACKEND=roce  TF_DSV41_ASSETS=/assets
TF_DSV41_ENGRAM_DIR=/engram  TF_DSV41_PREPARED=/prepared  TF_DSV41_PREPARED_WRITE=1
TF_DSV41_GRAPHS=1  TF_DSV41_R1=1  TF_DSV41_OWN_PREFILL=1  TF_DSV41_SAMPLING=1
TF_DSV41_KV_SPLIT_COMPACT=1  TF_DSV41_KV_SPLIT_DEDUP=1  TF_DSV41_KV_SPLIT_EARLY=1  TF_DSV41_KV_SPLIT_HISTORY=1
TF_DSV41_FORMS_INPLACE=1  TF_DSV41_FLOAT_LINEAR=1  TF_DSV41_IMAGES=native  TF_DSV41_BIAS_VL=1  TF_DSV41_GRAMMAR=1
TENSORFOLD_TOOL_GRAMMAR=0  TF_DSV41_SESSIONS=1  TF_DSV41_SESSION_SLOTS=1  TF_DSV41_SESSION_RAM_MIB=256
TF_DSV41_SESSION_DISK=/sessions  TF_DSV41_SESSION_DISK_GIB=64  TF_DSV41_SESSION_DISK_MIN=1024
TF_DSV41_PREFILL_PIECES=1  TF_DSV41_PREFILL_DECODE_ROWS=512  TF_SSE_PACE=1
TF_DSV41_ENGRAM_GATE=1  TF_DSV41_ENGRAM_WARM=1  TF_DSV41_ENGRAM_REAP_BATCH=1  TF_DSV41_ENGRAM_CACHE=524288
TF_DSV41_L2PF=1  TF_DSV41_L2PF_MB=12  TF_DSV41_L2PF_PACE_GBPS=150  TF_DSV41_PREFETCH_AHEAD=1  TF_DSV41_PREFILL=replay
TF_DSV41_PF_DENSE=fused  TF_DSV41_GM_V2=1  TF_DSV41_GM_V3=1  TF_DSV41_PF_OVERLAP=0  TF_DSV41_PF_OVERLAP_SITE=0
TF_DSV41_INDEX_BUDGET_MIB=64  TF_DSV41_INDEX_BOUND=1  TF_DSV41_SHORT_IDX_SKIP=1  TF_DSV41_STREAM_RB=2
TF_DSV41_KV_NORM_STORE=1  TF_DSV41_KV_SKIP_CLEAN_SYNC=1  TF_DSV41_ROUTER_GROUP_ROT=1  TF_DSV41_X3LD_EPI=1
TF_DSV41_MHC_PFDEC=0  TF_DSV41_COEF_LATE=0  TF_DSV41_LIN2=1  TF_DSV41_LIN2_CLUSTER=0  TF_DSV41_ROUND_GRAPH=1
TF_DSV41_CALIB=zig  TF_DSV41_CALIB_DIR=/cache/calib  TF_DSV41_SAMPLED_CAL=1  TF_DSV41_SAMP_BATCH=1
TF_DSV41_DRAFT_BATCH_PROJ=1  TF_DSV41_DRAFT_OVERLAP=1  TF_DSV41_SPEC_NUCLEUS=1  TF_DSV41_DRAFT_TEMP_ADAPT=0
TF_DSV41_HYBRID_SPARK=0  TF_DSV41_MARKOV_FP8=1  TF_DSV41_MARKOV_FULL=2  TF_DSV41_COPY_DRAFTER=1  TF_DSV41_COPY_FIRST=1
TF_DSV41_LOOKUP=1  TF_DSV41_LOOKUP_MIN=4  TF_DSV41_PREDICTION=1  TF_DSV41_PREDICTION_MAX=65536
TF_DSV41_ROWS_CAP=64  TF_DSV41_BRANCHES=1  TF_DSV41_BRANCHES_PRIO=side  TF_DSV41_MHC_DEFER=1
TF_DSV41_GREEDY_GPU=1  TF_DSV41_SCHEMA_PROMPT=1  TF_DSV41_PF_DENSE_FP8=1  TF_DSV41_DENSE_GB10=1
TF_DSV41_ATTN_SPLIT_P2=1  TF_DSV41_MHC_SITE_ROWS=512  TF_DSV41_DSPARK_WIDTH=5  TF_DSV41_DSPARK_NARROW=3
TF_DSV41_DSPARK_W2=0  TF_DSV41_DS_L2PF_MASK=15  TF_DSV41_DS_DRAFT_NUC=1  TF_DSV41_DS_COMPACT=1  TF_DSV41_DS_NUC_GAMMA=0.5
TF_DSV41_EMC=0  TF_DSV41_DEPTH_JOINT=2  TF_DSV41_DEPTH_HOST_MS=0.5  TF_DSV41_DEPTH_FAIR=0.0
TF_DSV41_MARGIN_CAL=1  TF_DSV41_NUCLEUS=64  TF_DSV41_DRAFT_CAPTURE=1  TF_DSV41_L2PF_F2=1
TF_DSV41_L2PF_O_MB=16  TF_DSV41_L2PF_F_MB=11  TF_DSV41_L2PF_X_MB=16  TF_DSV41_L2PF_HEAD_MB=16
TF_DSV41_L2PF_ENGRAM_LATE=1  TF_DSV41_ENGRAM_WKV_SHARD=1  TF_DSV41_ENGRAM_KEEPALIVE_MS=25  TF_DSV41_BUCKET_VERIFY=1
TF_DSV41_MHC_PROJ_DEFER=14  TF_DSV41_MHC_PROJ_MIN_ROWS=6  TF_DSV41_STALL_EXIT_S=300
TF_TP_MAILBOX_MAX_KB=1024  TF_TP_PLAN_LINK=rdma  TF_TP_PLAN_PIN=auto  TF_TP_PLAN_TIMEOUT=1800
TF_TP_ROCE_FAST=1  TF_TP_ROCE_POLLERS=1  TF_TP_ROCE_STAGGER_NS=150
TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin  TF_DRAIN_S=20  TF_SSE_KEEPALIVE_S=15
NCCL_CUMEM_ENABLE=0  NCCL_CUMEM_HOST_ENABLE=0  HF_HUB_OFFLINE=1
```

**派生 env（由 §4.2 参数计算）**：`TF_DSV41_CONTEXT=<CONTEXT>`、`TF_DSV41_POOL_TOKENS=<POOL_TOKENS>`、`TF_DSV41_SLOTS=<PARALLEL>`、`TF_DSV41_DRAFTS=TF_DSV41_SLOT_DRAFTS=TF_DSV41_SPEC_DRAFT=TF_DSV41_DRAFT_GRAPHS=<DRAFTS>`、`TF_DSV41_KV_SPLIT=<KV_SPLIT>`、`TF_DSV41_EXPERT_TOPP=<EXPERT_TOPP>`（空省略）、`TF_DSV41_FLOOR_GIB=<FLOOR_GIB>`、`TF_DSV41_FLOOR_HARD_GIB=<FLOOR_HARD_GIB>`、`TF_DSV41_SERVE_DIP_GIB=<SERVE_DIP_GIB>`、`TF_DSV41_DRAFT_CHAIN=TF_DSV41_DRAFT_CHAIN_CUDA=<PARALLEL<=1 ? 0 : 1>`、`TF_DSV41_ADAPT_BYPASS=<EXPERT_TOPP 为空 ? 4 : 0>`、`TF_DSV41_VISION_ADDR/VISION_MAX_IMAGES/VISION_MAX_ROWS`（仅 VISION=1；ADDR=`127.0.0.1:18950` 或 `<worker CX7 地址>:18950`）。

### 3.4 推理引擎镜像：按清单 `engine_image` 拉取（可选本地构建 / 推送 registry）

**原则**：TensorFold 推理引擎镜像由内置 `model.json` 的 `engine_image` 唯一指定，**默认按该字段从 registry 拉取**：`tensorfold_prepare` 步骤 1 与 `start_model` 在本机缺失时自动 `docker pull`（复用 `model_list::pull_docker_image`：镜像源回退、空闲超时重试一次、untagged tag 修正，进度经 `model-pull-progress` 上报；本机已有则跳过不重复拉取），worker 缺失/ident 不一致由 prepare 用 `docker save | ssh docker load` 同步（§5.2）。仍可用 `build-image.sh` 在 head 本地构建后 `docker push` 到 registry（或本地 tag 与清单一致），应用不再要求本地构建。

**构建位置与平台**：推荐在 **head（ADM-BE 所在 DGX Spark，linux/arm64，Docker + NVIDIA Container Toolkit）** 上直接构建（镜像固定 `linux/arm64` + sm_121）。x86 宿主需 binfmt/QEMU 跨架构（`docker run --privileged --rm tonistiigi/binfmt --install arm64`），编译慢，仅作备选；在别处构建后用 `--save` 导出 tar.gz + `.sha256`，scp 到 head 执行 `gunzip -c <archive>.tar.gz | docker load`。**构建机需 Docker daemon 可用**（未启动时直接报错）；构建期需访问 `nvcr.io`（base）、apt、GitHub（TensorFold/xgrammar/libjpeg-turbo/libwebp）、Zig 源；建议构建盘预留 ≥ 60 GiB（镜像 ≈25 GB + base/构建缓存）。

**Windows 宿主（Docker Desktop）**：**可以构建**（默认 WSL2 后端 + BuildKit）；验证模拟器：`docker run --rm --platform linux/arm64 alpine uname -m` 应输出 `aarch64`（缺失时 `docker run --privileged --rm tonistiigi/binfmt --install arm64`），构建命令同上并带 `--platform linux/arm64`。限制：全程 QEMU 模拟 arm64（镜像内 arm64 版 Zig/nvcc 编译也走模拟），预计耗时数小时且占内存/磁盘大；Docker Desktop 须已启动并为 WSL2 分配足够内存/磁盘；源码建议放在 WSL2 文件系统并 `core.autocrlf=false`（避免 patch 被转 CRLF）；Windows 上不能运行 sm_121 CUDA 镜像，`--help` 自检即使成功也不能替代实机验证 → 构建后 `--save` 导出，拷到 head `docker load` 再在 Spark 上自检/运行。**首选仍是 head 原生 arm64 构建**，Windows 仅作备用构建机。

**一键脚本（推荐，T2 实现）**：

```bash
./scripts/docker/dsv41-tensorfold/build-image.sh
# 可选：--tag <image:tag> / --base <基础镜像（可换可达前缀）> / --save（导出 tar.gz + .sha256）/ --push（可选，默认不用）
# 脚本：克隆/复用上游 pin commit → 复制 zig/Dockerfile + zig/patches-upstream 到构建上下文 → 计算 hash12
#       → docker build --platform linux/arm64 --build-arg BASE_IMAGE/TF_REPO/TF_REF/ZIG_VERSION/ZIG_SHA256/ZIG_MIRRORS/IMAGE_HASH
#       → 校验镜像 LABEL tf.hash == hash12 → 校验镜像内 /opt/tensorfold/bin/*、libtfgrammar.so、tp_mailbox.fatbin 存在
```

**手工等价命令（排障 / 未用脚本时）**：

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git /tmp/dsv41-upstream
cd /tmp/dsv41-upstream
HASH=$(bash -c 'source scripts/config.sh; image_hash')   # 12 位 hash（patches + zig/Dockerfile + pins）
docker build --platform linux/arm64 -t "tensorfold-dsv41:dsv41-mul1-tp2-$HASH" \
  -f zig/Dockerfile \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3 \
  --build-arg TF_REPO=https://github.com/ashhart/TensorFold.git \
  --build-arg TF_REF=83b5b7f186570f74066f31454b43f499d54a8628 \
  --build-arg ZIG_VERSION=0.17.0 \
  --build-arg ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8 \
  --build-arg ZIG_MIRRORS="https://zig.linus.dev/zig" \
  --build-arg IMAGE_HASH="$HASH" \
  zig    # 构建上下文 = zig/（Dockerfile 内 COPY patches-upstream）；SM 默认 121
```

**构建后本地自检**（§7 / T2 验收同款）：

```bash
docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "tensorfold-dsv41:dsv41-mul1-tp2-$HASH"   # == $HASH
docker run --rm --entrypoint tensorfold-dsv41 "tensorfold-dsv41:dsv41-mul1-tp2-$HASH" --help
docker run --rm --entrypoint tf-dsv41 "tensorfold-dsv41:dsv41-mul1-tp2-$HASH" --help
```

**与清单 / 应用衔接**：
- 清单 `engine_image` 指向 registry 镜像（如 `crpi-.../adm1/deepseekv41f-1214:20261218`，或本地构建后推送的 `tensorfold-dsv41:...` tag）；本机缺失时 prepare 步骤 1 / start 自动 `docker pull`。
- worker 由 prepare 步骤 1 `docker save | ssh docker load` 同步；`tensorfold_setup_status.image.worker` 要求 worker 镜像存在且 ident 与本机一致，不一致时准备状态判为未就绪并自动重新同步。
- 重新推送/重建后若镜像内容变化（image ident 变化）→ `prepared` 指纹失配，需重新「一键准备」（点击「启动」自动触发）。运行期完全离线（`HF_HUB_OFFLINE=1`）。

## 4. 契约

### 4.1 模型清单条目（`doc/model.json` 示例）

```json
{
  "model_id": "DeepSeek-V4.1-Flash-1214",
  "model_download_files": ["Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"],
  "model_support_devices": ["dgx-spark-128G"],
  "engine": "tensorfold",
  "engine_image": "tensorfold-dsv41:dsv41-mul1-tp2-<hash12>",
  "engine_ready_probe": true,
  "engine_ready_path": "/v1/models",
  "exclusive_group": "dsv41",
  "vllm_env": [
    "CONTEXT=1048576", "POOL_TOKENS=1048576", "PARALLEL=4", "MAX_TOKENS=32768",
    "THINKING=1", "REASONING_EFFORT=high", "DRAFTS=1", "KV_SPLIT=0",
    "EXPERT_TOPP=0.85", "VISION=1", "VISION_ON_WORKER=1",
    "VISION_MAX_IMAGES=50", "VISION_MAX_ROWS=40000", "PORT=8888"
  ],
  "model_size": "≈198 GB 权重 + ≈189 GB Engram",
  "model_type": "文本/多模态（图像·视频输入）",
  "model_description": "DeepSeek-V4.1-Flash-1214 EXL3 mul1 2.92bpw · TensorFold 双机 TP=2 · 1M 上下文 / 4 并发",
  "support_tools": true, "support_reasoning": true, "support_images": true, "support_video": false
}
```

`model_download_files` 只放主权重仓库（走现有 `download_model` → `<data>/models/<model_id>`）；Engram 由 `tensorfold_prepare` 单独下载。无 `hidden_in_list`；`vllm_flags` / `vllm_extra_mounts` 忽略。设置页「模型启动参数」的 `launch_params.port` / `launch_params.ctx_size` 优先于清单 `PORT` / `CONTEXT`（见 §4.2）。

#### 4.1.1 叠加条目（`model_overlay`）

同一 `engine: "tensorfold"` 还可声明「基座 + 替换张量」的独立模型（当前清单第二个条目 `DeepSeek-V4.1-Flash-1214-Ablit`）。它先要求基座 `DeepSeek-V4.1-Flash-1214` 已下载完成，随后只复制基座 26 个待改写分片、其余文件硬链接，并从公开整包仓库按 HTTP Range 取回替换张量（104 个 `attn.wo_b.*`，682,266,728 字节），不重下 199 GiB 整包；发布为独立 `<data>/models/<model_id>/` 后，启动/准备/看门狗沿用本节与非 TensorFold 无关的既有流程，路径、容器名、prepared 指纹、worker 目录名都按新的 `model_id` 生成。示例：

```json
{
  "model_id": "DeepSeek-V4.1-Flash-1214-Ablit",
  "model_download_files": ["zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit"],
  "model_overlay": {
    "base_model": "DeepSeek-V4.1-Flash-1214",
    "repo": "zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit",
    "revision": "d4c6d9e802c506488d9c10170fb90ef1b663979e",
    "tensor_template": "layers.{layer}.attn.wo_b.{tensor}",
    "tensors": ["mul1", "suh", "svh", "trellis"],
    "layer_min": 10,
    "layer_max": 35
  },
  "engine": "tensorfold",
  "exclusive_group": "dsv41"
}
```

`model_download_files` 在叠加条目中仅作条目标识（须为仓库条目 `org/name`），不会交给 hfd；`vllm_env` / `engine_image` 与基座相同时直接复用即可。**磁盘**：head 约 +121 GiB（26 片复制 120.47 GiB + 0.64 GiB 替换张量）；worker 的 prepare 仍会 rsync 完整 ~198 GiB 到自己 `model_dir/<model_id>`，两份模型并存时 worker 需再留 ~198 GiB。完整字段、Range 规划、`model_overlay.json`、验证与限制见 [`model-overlay.md`](model-overlay.md)。

### 4.2 `vllm_env` 可配置白名单（KEY=上游 `config.sh` 同名；缺省 = 内置默认）

| KEY | 默认 | 校验 / 映射 |
|---|---|---|
| `CONTEXT` | `1048576` | 正整数，≤ 1048576，且须为 256 的整数倍（`KV_SPLIT=1` 时须为 512 的整数倍；上游 `tf-dsv41-assets` `poolFromEnv` 对 `TF_DSV41_CONTEXT` 做 `@divExact(limit, 256)`、split 时 `@divExact(pages, 2)`，否则 Zig panic `exact division produced remainder`）；→ `TF_DSV41_CONTEXT` + rank0 `--context`；**指纹项**；设置页 `launch_params.ctx_size` 下拉（256K=`262144` / 512K=`524288`（默认）/ 768K=`786432` / 1M=`1048576`，均为 256/512 整数倍）覆盖此值（旧配置非选项值时自动归一到最近选项并保存；资产目录 `assets-<model_id>-ctx<CONTEXT>` 随生效值变化，改上下文后需重新准备） |
| `POOL_TOKENS` | `1572864` | 正整数；→ `TF_DSV41_POOL_TOKENS`；**指纹项**。清单示例取 `1048576`（上游 README 对 head 内存紧张场景的推荐值，相对 1.5M 每 rank 省约 0.88 GiB；仍容纳 4 路 260K 会话） |
| `PARALLEL` | `4` | 1–16；→ `TF_DSV41_SLOTS` + rank0 `--parallel`；**指纹项** |
| `MAX_TOKENS` | `32768` | 正整数；rank0 `--max-tokens` |
| `THINKING` | `1` | `0\|1`；0 → rank0 `--no-thinking` |
| `REASONING_EFFORT` | `high` | `low\|medium\|high\|xhigh\|max` 或空；非空 → rank0 `--reasoning-effort` |
| `DRAFTS` | `1` | `0\|1`；0 → rank0 `--no-drafts`；**指纹项** |
| `KV_SPLIT` | `0` | `0\|1`；→ `TF_DSV41_KV_SPLIT`；**指纹项** |
| `EXPERT_TOPP` | `0.85` | 0–1 小数或空；→ `TF_DSV41_EXPERT_TOPP` |
| `VISION` | `1` | `0\|1`；sidecar 开关 |
| `VISION_ON_WORKER` | `0` | `0\|1`；sidecar 放 worker；清单示例取 `1`（head 承载 ADM/桌面时避免额外占用约 1–2 GiB） |
| `VISION_MAX_IMAGES` | `50` | 正整数 |
| `VISION_MAX_ROWS` | `40000` | 正整数 |
| `PORT` | `8888` | 1–65535；→ rank0 `--port`；**设置页 `launch_params.port`（>0；缺省/0 回落 8000）覆盖此值**；须 ≠ `dist_init_port` |
| `SERVED_NAME` | `model_id` | 非空字符串；rank0 `--name` / 冒烟 `model` 字段 |
| `FABRIC_PEER` | `""` | worker CX7 地址覆盖（空=自动探测） |
| `MIN_AVAIL_GIB` | `110` | 数（f64） |
| `MEMGUARD_GIB` / `MEMGUARD_HOLD_S` / `MEMGUARD_HARD_GIB` | `0.5` / `4` / `0.25` | f64 / u64 / f64；仅作最后保护，必须低于正常服务期谷值（260K 上下文 prefill 瞬时回落约 1.1–1.4 GiB，旧值 1.0 在 head 仅 3.42 GiB 基线时会误杀正常请求）；同时用清单 `VISION_ON_WORKER=1` + `POOL_TOKENS=1048576` 留足 head 裕量 |
| `FLOOR_GIB` / `FLOOR_HARD_GIB` / `SERVE_DIP_GIB` | `3.5` / `2.0` / `2.0` | f64 |

**解析规则**（`parse_params(&[String]) -> Result<TensorfoldParams, AppError>`）：
1. 每行必须 `KEY=VALUE`；重复 KEY 取最后一条并记 WARN。
2. 白名单 KEY 按上表校验（失败返回含 KEY 与约束的错误）；未出现的 KEY 用默认值。
3. `TF_DSV41_*` / `TF_TP_*` / `NCCL_*` 前缀 → 原样透传 env，但**不得与由白名单参数生成的 env 名冲突**（冲突报错）。
4. 其余未知 KEY → 返回错误「未知 vllm_env 参数: <KEY>」。

### 4.3 目录 / 容器名 / 端口

| 用途 | head（`<data>`） | worker | 容器内 |
|---|---|---|---|
| 主权重 | `<data>/models/<model_id>/` | `<node.model_dir>/<model_id>`（默认 `/home/<user>/models/<model_id>`；`NodeInfo.model_dir` 为空时按现有 `effective_remote_model_dir` 规则） | `/model:ro` |
| Engram 源 | `<data>/tensorfold/cache/engram-src-<rev8>/` | —（仅 head） | 打包时 `/hf:ro` |
| Engram packed | `<data>/tensorfold/cache/engram-<rev8>-r0/` | `~/.cache/dsv41-tensorfold/engram-<rev8>-r1/` | `/engram:ro` |
| 资产 | `<data>/tensorfold/cache/assets-<model_id>-ctx<CONTEXT>/` | `~/.cache/dsv41-tensorfold/assets-<model_id>-ctx<CONTEXT>/` | `/assets:ro` |
| 运行目录 | `<data>/tensorfold/cache/{prepared,sessions,cache}-<model_id>/` | `~/.cache/dsv41-tensorfold/{prepared,sessions,cache}-<model_id>/` | `/prepared` `/sessions` `/cache`（rw） |
| 状态 | `<data>/tensorfold/state/{prepared,rank-secret,seccomp-io-uring.json}` | `~/.local/state/dsv41-tensorfold/{rank-secret,seccomp-io-uring.json}` | `/run/secrets/rank-secret:ro` |
| vision | `<data>/tensorfold/vision/` | `~/.cache/dsv41-tensorfold/vision/`（仅 `VISION_ON_WORKER=1`） | `/vision:ro` |
| 参考树 | `<data>/tensorfold/refs/{tf-<rev8>,tools-<rev8>}/` | — | 构建期只读 |

- `<rev8>` = `1589ebaa`（Engram rev 前 8 位）。容器名：`adm-tensorfold-<model_id>-rank-0`（head）、`adm-tensorfold-<model_id>-rank-1`（worker）、`adm-tensorfold-<model_id>-vision`（head 或 worker）。
- 端口：模型服务端口取设置页 `launch_params.port`（缺省 8000，覆盖清单 `PORT`）；TP 握手 `multi_node_args.dist_init_port`（默认 9090）；vision 固定 `18950`。

### 4.4 RPC（新增 2 个；注册到 `adm-server/src/rpc.rs`，命令数 38 → 40）

| 命令 | 参数 | 返回 |
|---|---|---|
| `tensorfold_setup_status` | `{ "modelId": String }` | `TensorfoldSetupStatus`（§4.4.1）；缺节点 / SSH 失败不报错，以 `nodes.workerOk=false` 等字段表达 |
| `tensorfold_prepare` | `{ "modelId": String }` | `Result<(), AppError>`：执行 §5.2 幂等流水线，长任务（无服务端超时）；与下载/启动/停止互斥（冲突返回明确文案）；结束时前端重拉 status |

#### 4.4.1 `TensorfoldSetupStatus`（全部 camelCase）

```json
{
  "image": { "name": "", "local": false, "worker": false },
  "weights": { "localReady": false, "workerReady": false, "missing": [] },
  "engram": { "srcReady": false, "packedR0": false, "packedR1": false, "revision": "1589ebaad349c28fa53ee02584ff0b48c1728522" },
  "assets": { "ready": false, "context": 1048576, "dir": "" },
  "prepared": { "ready": false, "fingerprintMatch": false },
  "nodes": { "configured": false, "workerOk": false },
  "link": { "ok": false, "headAddr": "", "workerAddr": "", "headDev": "", "workerDev": "", "headRails": [], "workerRails": [], "gidIndex": 0, "detail": "" },
  "memory": { "headAvailGib": 0.0, "workerAvailGib": 0.0 },
  "disk": { "headFreeGib": 0.0, "workerFreeGib": 0.0 },
  "running": false
}
```
说明：`image.local` = 本机存在 `engine_image`；`image.worker` = worker 存在且 ident 与本机一致（不一致时 `tensorfold_prepare` 步骤 1 会重新同步）；`prepared.ready = 指纹文件存在 && fingerprintMatch`；`prepared.fingerprintMatch = 当前计算指纹 == 文件内容`；`assets.ready` 要求本地必需产物非空、`ref-bundle.stamp` == 当前内嵌清单哈希且 worker 对应目录文件数/总字节一致；`engram.srcReady` 仅表示源缓存存在（打包成功后源缓存即删除，前端启动前检查不再以 `srcReady` 为条件，只要求 `packedR0 && packedR1`）；`link.ok` = 链路探测流程成功（主轨 head 路由/网卡/HCA/RoCEv2 GID 就绪且 worker 双向可达；第二轨不可达只降级并在 `detail` 记 WARN，不算 `false`）；`headRails` / `workerRails` 为 HCA 列表（首项主轨；双轨探活后 2 项；`dual_rail=false` 或降级时 1 项）；`missing` 为主权重相对缺失文件名（≤8 条）。

### 4.5 SSE 事件

- **新增** `tensorfold-prepare`：`{ "model_id": String, "step": 0..=6, "phase": "start"|"skip"|"run"|"done"|"error", "detail": String, "percent": u8?, "eta_secs": u64? }`；`step` 含义：0 预检、1 镜像、2 权重、3 Engram、4 资产、5 指纹；6 = 启动阶段（`start_model` 期间上报，不属准备步骤）。每步开始发 `start`（已完成发 `skip`，仍发一次）、结束发 `done`；`run` 为细化进行中事件：`detail` 为当前具体动作（如 `同步主权重到 worker <ip>` / `打包 rank 0 Engram（已写入 X / Y GiB）` / `等待模型加载就绪`），`percent` 与 `eta_secs` 能估算时给出（镜像同步按已传输字节/速度、rsync 按已用时间与百分比、Engram 打包轮询输出目录体积按约 94.6 GiB 目标、Engram 下载带 `download-progress.eta_secs`）；长耗时无输出步骤（打包 / 资产生成 / AOT 编译）每 2s 发心跳。详细日志另走 `model-log`。必须在 `web/index.html init()` 的全局监听转发列表里注册（同 `dgx-zero-deploy`，永不释放）。
- **复用**：`model-started` / `model-stopped`（`model_id` + `port`）、`model-log`、`download-progress` / `download-complete` / `download-cancelled`（主权重；ModelScope Engram 下载的 `download-progress` 额外带 `eta_secs` 可选字段）、`image-push-progress`（镜像同步：`ip`、`phase`、`percent`、`detail`）、`model-sync-progress`（权重/资产 rsync）、`model-pull-progress`（TensorFold 准备/启动阶段按清单 `engine_image` 拉取镜像时触发，前端并入步骤 1「拉取镜像」进度）。
- 文档同步：`doc/web-cli-implementation-spec.md` 命令表 + 事件表；`AGENTS.md` 事件表 / 引擎分发 / 文档表。

### 4.6 前端（`web/views/model_list.js`，不改 `index.html` 路由/导航）

1. `engineLabel`：`tensorfold` → ` · TensorFold`。
2. 状态缓存：`S().tensorfoldStatus[modelId]`；页面 `init()`（拿到模型清单后）对每个 `engine === "tensorfold"` 条目调用 `tensorfold_setup_status({ modelId })`（失败忽略）。`model-started` / `model-stopped` 后重拉 status。
3. 卡片：
   - 不提供卡片「准备」按钮（删除原 `data-tf-prep-btn` / `准备 ✓` / `准备 未就绪` 按钮）；不提供准备弹窗与「启动前检查未通过」提示弹窗。
   - 「下载」沿用现有 `handleDownload`（主权重通过清单 `model_download_files` 下载）。
   - 「启动」：点击后置位 `S().startingModelId`（按钮禁用并显示阶段文本 `S().startStatusText[modelId]`），先调 `tensorfold_setup_status({ modelId })`：全部准备步骤（镜像 `image.local && image.worker`、主权重 `weights.localReady && weights.workerReady`、Engram `engram.packedR0 && packedR1`（打包完成后源缓存已删除，不再要求 `srcReady`）、资产 `assets.ready`、指纹 `prepared.ready`）已就绪直接走 `start_model`；有未完成项则直接调用 `tensorfold_prepare({ modelId })`（幂等跳过已完成步骤）后继续 `start_model`（清单 `vllmEnv` 由现有逻辑透传）。状态拉取失败同样尝试 `tensorfold_prepare`；错误经 toast 展示，不弹窗。
   - 运行中：保留「关闭模型」；`engine=tensorfold` **隐藏「查看模型」**（无 WebUI；测试走底部「测试」Tab）。
4. 卡片启动状态（`S().startViews[modelId]` 实时视图 + `S().startStatusText[modelId]` 文本兜底；`mount` 内 1s 定时器刷新已用时 / 预计剩余倒计时）：
   - 卡片新增状态块（`.card-start-status`）：标题（`准备 主权重` / `启动中` / `检测准备状态`）+ 百分比 + 详情行（后端 `detail` 当前动作 · 速度 · `预计剩余 X 分 Y 秒` 或 `已用时 X`）；「启动」按钮同步显示 `准备 <步骤> N%` / `启动中 <已用时>`（不再长期停留在泛化的「准备中...」）。
   - 状态流转：`检测准备状态...` → 准备步骤 0..=5（预检/镜像/主权重/Engram/资产/就绪；每步 `start` 后由 `run` 细化当前动作）→ 步骤 6 启动阶段（校验指纹与镜像 / 同步配置与密钥 / 链路探测 / 清残留 / 端口检查 / 发布启动中运行态 / 内存准入 / 视觉 sidecar / 启动 rank1、rank0 / 等待模型加载就绪 / 冒烟测试）→ `已启动`。
   - 自动准备期间按事件刷新：`tensorfold-prepare`（step/phase/detail/percent/eta_secs → 视图）、`image-push-progress`（同步镜像百分比）、`model-sync-progress`（rsync 百分比与 detail）、`download-progress`（Engram 下载百分比/速度/eta_secs；无 `eta_secs` 时前端按百分比采样速率估算 ETA）；`model-pull-progress`（准备/启动阶段按 `engine_image` 拉取镜像 → 步骤 1「拉取镜像」百分比）。
   - 自动准备结束（成功/失败）清理 `downloadingModels[modelId]`、`startViews[modelId]` 与阶段文本；成功由 `model-started` 事件接管，失败 toast `启动失败: <原因>` 并恢复可点「启动」。
   - 切页/刷新状态恢复：`init()` 调 `get_model_status`，`starting=true`（TensorFold 拉起容器前发布的启动中运行态）时恢复 `startingModelId` 与阶段 6「启动中」视图（刷新后 `startViews` 丢失则重建），不得按 `running` 显示「已启动」；仅 `running=true`（已就绪）才切换运行态。非本页发起的启动失败由 `tensorfold-prepare`（step=6、phase=error）事件退出等待态并 toast。
5. `handleTauriEvent`：`tensorfold-prepare` / `image-push-progress` / `model-sync-progress` / `download-progress` 驱动上述状态；`model-started` / `model-stopped` 刷新卡片与 status 并清空视图；不再有弹窗/步骤列表渲染。
6. `web/i18n.js` 补 EN 词条；`web/types.d.ts` 补 `tensorfoldStatus` / `startStatusText` / `startViews` 类型并移除 `tensorfoldPrepare`；`pnpm typecheck` 必须通过。样式不新增全局 reset，不改 `index.html` 的 nav / routes（只加全局事件转发）。

### 4.7 设置页双轨配置（`web/views/settings.js` + `crates/adm-core/src/common/types.rs`）

**配置字段**（`Settings.multi_node_args`，JSON snake_case，均 `#[serde(default)]` 兼容旧 `config.json`）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `dual_rail` | `true` | 是否启用双轨 RoCEv2；`false` = 一键部署只配主轨 + TensorFold 始终单轨（不删除已有第二轨 IP） |
| `rail2_ip_a` | `"192.168.178.11"` | 第二轨 A（本机）IPv4（/24）；须与 `rail2_ip_b` 同 /24 |
| `rail2_ip_b` | `"192.168.178.12"` | 第二轨 B（对端）IPv4（/24） |

- 主轨固定 `192.168.177.11`（A）/ `192.168.177.12`（B）（既有常量 `IP_A` / `IP_B` 不变）。
- 后端校验（`dgx_deploy_run` 入口，步骤 1 前；函数 `validate_rail2_ip(dual_rail, a, b) -> Result<(), AppError>`，可独立单测）：`dual_rail=true` 时两 IP 必填、合法 IPv4（不带掩码）、`rail2_ip_a != rail2_ip_b`、不与 `IP_A`/`IP_B` 相同、前三段相同（同 /24）、且不在 `192.168.177.0/24`；非法 → Err（含字段名与约束），不写任何文件。`dual_rail=false` 时不校验两 IP。
- `MultiNodeArgs::default()` 同步新增默认值；旧 `config.json` 缺字段反序列化等价于默认（开启双轨 + 上述两 IP）。

**UI（`panel-multinode`，位于「总开关」与「直连节点」之间新增 param-group「双轨 RoCEv2（PCIe twin 双网口）」）**：

- 复选框 `multi_dual_rail`（徽标 `multiNodeArgs.dual_rail`，默认勾选）+ 说明：「开启后一键部署同时配置两个 PCIe twin 网口（主轨 `192.168.177.11/12`，第二轨为下方 IP）；TensorFold 双轨 200Gb/s，第二轨不可达自动降级单轨（约 112Gb/s、all-gather 约慢 1.8×）并告警；已部署单轨机器勾选保存后重新点『开始一键部署』即可补配（幂等）」。
- 两个文本框 `multi_rail2_a` / `multi_rail2_b`（`value` 默认 `192.168.178.11` / `192.168.178.12`，徽标 `multiNodeArgs.rail2_ip_a` / `rail2_ip_b`，提示同 /24；未勾选 `multi_dual_rail` 时 `disabled`）。
- `getMultiNodeArgsFromForm()` 返回新增 `dual_rail: b("multi_dual_rail")`、`rail2_ip_a: s("multi_rail2_a")`、`rail2_ip_b: s("multi_rail2_b")`；`fillMultiNodeArgsForm(v)` 回填 `v.dual_rail !== false`、`v.rail2_ip_a || "192.168.178.11"`、`v.rail2_ip_b || "192.168.178.12"` 并同步 disable 态；`setupAutoSave()` 的 id 列表追加这 3 个 id，`multi_dual_rail` change 时同步 disable 态。
- 一键部署卡片说明文案补充：「启用双轨时同时配置 PCIe twin 两个网口（`192.168.177.x` + 第二轨 IP）；关闭时仅配主轨（旧行为）」。
- `web/i18n.js` 补 EN 词条；`pnpm typecheck` 通过。
- **不新增 RPC**：`dgx_deploy_run` 参数与返回不变，从已保存的 `Settings.multi_node_args` 读取双轨配置（表单字段已接入 `setupAutoSave`，改动即保存）。

## 5. Rust 实现规格

### 5.1 模块与公共类型

- 新增 `crates/adm-core/src/pages/tensorfold.rs`（`pages/mod.rs` 注册 `pub mod tensorfold;`），导出：
  - `pub async fn tensorfold_setup_status(ctx: Arc<Ctx>, model_id: String) -> Result<TensorfoldSetupStatus, AppError>`
  - `pub async fn tensorfold_prepare(ctx: Arc<Ctx>, model_id: String) -> Result<(), AppError>`
  - `pub(crate) async fn start_tensorfold_dual_node(app: &Arc<Ctx>, state: &Arc<Ctx>, model_id: &str, vllm_env: Option<&[String]>, engine_image: Option<&str>) -> Result<(), AppError>`
  - `pub(crate) async fn cleanup_tensorfold_sidecars(app: &Arc<Ctx>, mn: &MultiNodeArgs, key: Option<&str>)`（停 vision 本地 + worker、abort 看门狗、清空 `tensorfold_busy`）
  - 内部纯函数（均配单测）：`parse_params(&[String]) -> Result<TensorfoldParams, AppError>`、`build_engine_env(&TensorfoldParams, vision_addr: Option<&str>, passthrough: &[String], extra_env: &str) -> Vec<String>`、`prepared_fingerprint(...) -> String`、`parse_route_get(&str) / parse_gid_index(...) / parse_rails(&str) / twin_of(&str, &[String]) / parse_rail_info(&str)` 等。
- `crates/adm-core/src/app_state.rs` 新增字段：`pub tensorfold_busy: Mutex<Option<String>>`（准备互斥，RAII 守卫释放）、`pub tensorfold_watchdog: Mutex<Option<tokio::task::AbortHandle>>`（看门狗取消句柄）。
- `crates/adm-core/src/pages/model_list.rs`：
  - `start_model_inner`：`comfyui` 分支后、目录模型通用分支前：`if engine == "tensorfold" { return tensorfold::start_tensorfold_dual_node(...).await; }`；进入前若 `tensorfold_busy.is_some()` → bail「双机准备进行中，请稍候」。
  - `download_model`：入口检查 `tensorfold_busy.is_some()` → bail「双机准备进行中，请稍候」。
  - `stop_model`：现有 `ends_with("-rank-0")` 的远端停止逻辑复用（`stop_remote_containers` 的 model_id 前缀剥离增加 `adm-tensorfold-`）；本地 stop/rm 后若容器名以 `adm-tensorfold-` 开头 → 调 `tensorfold::cleanup_tensorfold_sidecars`。
- `crates/adm-core/src/lifecycle.rs`：`cleanup_processes` 的 `-rank-0` 分支已逐节点停 `base-rank-i`；追加：`base.starts_with("adm-tensorfold-")` 时在本机与 worker 各 `docker rm -f adm-tensorfold-<model_id>-vision`（阻塞 ssh，3s 超时）。
- `crates/adm-server/src/rpc.rs`：命令白名单/分发注册 2 个新命令（`tensorfold_setup_status` / `tensorfold_prepare`），参数按 §4.4。

### 5.2 准备流水线（`tensorfold_prepare`，幂等）

前置：`fetch_model_list()` 找 `model_id` 条目（找不到报错）；解析 `vllm_env` → `TensorfoldParams`；读 `Settings.multi_node_args`；检查 `running_process` 为空（否则报错「请先停止当前模型再准备」）与 `start_in_progress` 为 false（否则报错「模型正在启动中，请稍候再准备」）；取得 `tensorfold_busy` RAII 锁（占用中 → 冲突错误）并复核两者，避免与 `start_model` 入口瞬时检查交错。同步与远端操作均走 `ssh_run` + `sh_quote`；每步开始/跳过/完成/失败按 §4.5 发 `tensorfold-prepare`，细节走 `model_log`（tag `TENSORFOLD`）。`run` 细化事件：每步内部按当前动作上报（预检子项 / 镜像检查与传输 / rsync 百分比+ETA / Engram 下载与两 rank 打包体积轮询 / 资产四条命令与 AOT 编译心跳）；`run_docker_step` 对长耗时步骤每 2s 发心跳，Engram 打包按输出目录顶层文件体积 / `ENGRAM_PACK_BYTES`（约 94.6 GiB）估算百分比与 ETA。

| step | 完成判定（满足即 `skip`） | 未完成时动作 |
|---|---|---|
| 0 预检 | 总是执行 | 节点：`mn.nodes.len() >= 2` 且 `nodes[1]` 非 self 且 SSH `echo OK` 成功；本机/worker `docker info`、`nvidia-smi -L` 成功；磁盘可用（head 父目录 / worker `$HOME` 的 `df`）不足 600 / 300 GiB 记 WARN 不失败；调用 §5.5 链路探测并写日志（双轨/单轨降级只 WARN，不阻断准备；链路失败也不阻断 prepare，仅启动时强制） |
| 1 镜像 | 本机 `docker image inspect <engine_image>` 成功且 worker ident 与本机一致 | 本机缺失 → 按清单 `engine_image` 执行 `docker pull`（复用 `pull_docker_image`：镜像源回退 / 空闲超时重试一次 / untagged tag 修正，进度走 `model-pull-progress`；拉取失败 Err「镜像 <image> 拉取失败: …」）；worker 缺失或镜像 ID/ident 与本机不同 → `docker save <image> \| ssh worker docker load`（流式转发，`image-push-progress` 事件：`ip` / `phase` / `percent` / `detail`），随后 worker `docker image inspect` 复核 |
| 2 权重 | `<data>/models/<model_id>` 通过校验 + worker `<node.model_dir>/<model_id>/.done` 存在且大小一致（可选抽样） | 本地缺文件 → Err「请先下载模型」；本地量化校验失败 → Err；worker 未就绪 → `rsync -a --delete <local>/ <worker>:<remote>/`（`model-sync-progress`），完成后校验 `.done` 存在（必要时从本地补同步） |
| 3 Engram | `engram-l1-r{0,1}of2.bin` + `engram-l14-r{0,1}of2.bin` 在本机 r0 目录与 worker r1 目录均存在且非空 | staging `<data>/tensorfold/cache/engram-src-<rev8>/` 缺文件 → 优先 ModelScope 国内镜像直连下载 4 文件（`https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/master/<file>`，`modelscope_fetch_repo_to`：`download_with_resume` Range 断点续传 `.part` + `download-progress` 进度），失败记 WARN 回退 hfd 下载（`hf-mirror`/代理/续传；`deepseek-ai/DeepSeek-V4.1-Flash-1214@rev` include 4 文件）；缓存自愈：大小不符或 0 字节残留删除重下，`<分片>.part`（不超过预期）保留断点续传，超预期 `.part` 与旧 `.aria2` 清理；校验两 shard 字节数，下载后仍不符则清理损坏分片并自动重下（共 2 次尝试），仍失败才报错；r0 打包到 `…/engram-<rev8>-r0/`；r1 打包到 `…/engram-<rev8>-r1-stage/` → rsync 到 worker `~/.cache/dsv41-tensorfold/engram-<rev8>-r1/` → 删 staging |
| 4 资产 | assets 目录含 `engram-token-map.bin`、`rope.bin`（字节数 = `16+2*(C+2048)*64*4`）、`sigs.json`、`aot/aot.json`，且 `ref-bundle.stamp` == 当前内嵌清单哈希、worker 对应目录一致（大小 / 抽样） | 落地参考树到 `<data>/tensorfold/refs/`（`materialize_ref_bundle`：从**二进制内嵌的参考树** `scripts/docker/dsv41-tensorfold/ref-bundle/`（`pages/tensorfold_ref_bundle.rs` 的 `REF_BUNDLE_FILES`）解压出 `tf-<rev8>` 与 `tools-<rev8>`，按 `SHA256SUMS` 逐文件校验，**不访问 GitHub / 不走下载**）；若 `assets-*/ref-bundle.stamp` 不等于当前内嵌清单哈希，先清除旧派生资产（`sigs.json` / `rope.bin` / `needs-r*.json` / `aot/`）再重生成；依次执行 §3.2 四条命令（容器 `--network none`，compile `--gpus all`，`--user uid:gid`）；断言产物非空；`rsync -a --delete` assets → worker 后按远端全目录文件数 + 总字节校验一致（`assets_remote_match`，不再用 `echo stat …` 的失效脚本） |
| 5 指纹 | 指纹文件内容 == 当前计算指纹 | 计算并原子写入 `<data>/tensorfold/state/prepared`（tmp + rename）；`ready` 状态随之成立 |

**指纹 `prepared_fingerprint`**（字段顺序固定，`key=value` 逐行或拼接，最终 sha256 前 16 位或完整保存均可；须包含全部字段）：`engine=ashhart/TensorFold@83b5b7f18657`、`bundle=<ref_bundle_manifest_hash()：内嵌 REF_BUNDLE_FILES 中 SHA256SUMS 内容 sha256 前 16 位>`、`image=<engine_image 本地 image ident（`.RootFS.Layers+.Config.Env+.Config.Entrypoint+.Config.Cmd+.Config.WorkingDir` 的 sha256，或 image ID）>`、`model=<model_dir>@sha256(config.json+index.json) 前 16 位`、`wmodel=<worker_model_dir>`、`engram=<ENGRAM_ID>@<rev>`、`assets=<assets_dir>`、`context=<CONTEXT>`、`pool=<POOL_TOKENS>`、`kv_split=<KV_SPLIT>`、`parallel=<PARALLEL>`、`drafts=<DRAFTS>`、`worker=<worker ip>`。

### 5.3 启动（`start_tensorfold_dual_node`）

1. `state.try_begin_start()` + `StartGuard`；`running_process` 为空；`tensorfold_busy` 为空；读 `mn = Settings.multi_node_args`（校验 2 节点、`nodes[0].is_self`）+ 解析 `vllm_env` + 应用设置页 `launch_params`（端口 / 上下文覆盖清单，与 `tensorfold_setup_status` / `tensorfold_prepare` 同源，保证指纹与资产目录一致）+ `engine_image`（缺失报错）；校验端口 `!= dist_init_port`；本机镜像缺失时先按清单 `engine_image` 从 registry 拉取（复用 `pull_docker_image`，已存在跳过）；`prepared` 指纹一致（不一致 → Err「启动前准备未完成（prepared 指纹未就绪或不匹配），请重新点击「启动」自动准备」）。
2. 镜像预检：本机 + worker `docker image inspect <image>` 必须存在且 ident 一致（worker 缺失/不一致 → Err 提示重新点击「启动」自动准备同步镜像）。
3. 写/同步小文件：内嵌 seccomp → head state 目录 + scp 到 worker state（chmod 600）；rank-secret 不存在则生成（32 随机字节 base64，mode 600）+ scp 到 worker + chmod 700 目录；vision 内嵌文件写到 `<data>/tensorfold/vision/`（`VISION_ON_WORKER=1` 时同步 worker）。
4. 链路探测（§5.5，默认双轨；读 `mn.dual_rail`）→ 得 head/worker 源地址、主网卡、HCA 列表（主轨 + 探活后的第二轨）与 GID index；`TF_TP_MASTER` = head 源地址（`FABRIC_PEER` 非空时以它作为对端起始地址参与探测）；第二轨不可达 WARN 并降级单轨（不阻断启动）。
5. 清残留（先于端口检查，避免上次崩溃残留容器占端口）：本机与 worker `docker rm -f` 三个容器名（忽略失败）。
6. 端口检查：本机 bind 测试 `PORT` 与 `dist_init_port`；`VISION=1` 时 vision 所在主机（本机 bind 或 ssh 远端 `ss -ltn`）`18950` 空闲。随后发布「启动中」运行态（`running_process` / `running_model_id` / `running_port` / `running_container`=rank0 / `running_engine="tensorfold"`，`set_model_running(true)`）：启动期间可被 `stop_model` 取消、ADM 退出时由 `cleanup_processes` 清理；各阶段与轮询前检测取消（`running_model_id` 不再匹配或 `stop_expected` 命中 → Err「启动已取消（收到停止请求）」并回滚）。
7. 内存准入：本机 + worker `MemAvailable`（GiB，`/proc/meminfo`）均 ≥ `MIN_AVAIL_GIB`；不足时每 2 s 重试至 `MIN_AVAIL_WAIT_S=120s`，仍不足 → Err（提示停其它容器 / 调低清单 `POOL_TOKENS` / 设 `VISION_ON_WORKER=1`）。本机读取失败 / worker SSH 查询连续 3 次失败 → 直接 Err（不把 SSH 失败折算成 0 GiB 或空等）。
8. 启动看门狗（§5.6）并存 `AbortHandle`。
9. `VISION=1` 时起 sidecar（§3.3；本地 `docker run -d` 或 ssh 远端），轮询目标主机 18950 监听 ≤300s（worker SSH 探测连续 3 次失败即 Err），失败 → 回滚 Err。
10. 先起 rank1（worker）：一次 `ssh_run` 执行 `docker run -d --name <rank1> <通用参数> <挂载> <env -e 列表> <image> tf-dsv41 follow /model /assets`（docker 前缀按远端 `sudo -n` 探测结果）；随后起 rank0（head）：本地 `docker run -d --name <rank0> … <image> tensorfold-dsv41 serve …`。两 rank env = 固定基线 + 派生 + 每 rank（§3.3）+ 清单透传（冲突已在校验排除）。
11. 就绪等待：每 5 s 轮询 `GET http://127.0.0.1:<PORT>/v1/models`（reqwest 超时 ≤5s，200 即就绪，上限 2400s）；每轮检查本地/远端容器 `docker ps -a --filter name=<container> --format '{{.Names}} {{.Status}}'`（Exited/Dead → 抓两侧 `docker logs --tail 50`（rank1 退出同时带 head 与 worker 日志）→ 回滚 Err）；本地 docker / worker SSH 探测连续 3 次失败 → 以具体探测错误回滚 Err（不再空等 2400s 误报超时）；每轮前检测取消标记；超时 → 回滚 Err。
12. 冒烟（§3.3）；失败只记 WARN（D9）。
13. 启动运行态已在拉起容器前发布（`running_model_id` / `running_container` = rank0 容器名 / `running_port` = PORT / `running_engine = "tensorfold"`）；就绪/冒烟后取消复核 → 先 `end_start()`（保证 `get_model_status` 在 `model-started` 后立即返回 `running=true` 而非 `starting=true`）→ 递增 model generation 并启动日志转发任务（rank0 本地、rank1 SSH、vision 各自 `docker logs -f --tail 0` → `model_log`）+ 存活监控任务（rank1 退出或连续 3 次 SSH 探测失败 → 停 rank0/vision、清运行态并记 ERROR、触发停模型流程）；`ctx.emit("model-started", {"model_id", "port"})`。启动失败（回滚并清除运行态后）发 `tensorfold-prepare` `step=6`、`phase=error`、`detail=<原因>`，供刷新/切页后恢复「启动中」的客户端退出等待态。启动全过程按 §4.5 `tensorfold-prepare` `step=6` 上报；`get_model_status` 在 `start_in_progress` 期间（含拉起容器前校验与发布运行态后的就绪等待）返回 `running=false, starting=true`（`model_id` 取正在启动的模型 ID），`end_start()` 之后才 `running=true`，前端据此显示启动中而非已启动。`start_model` RPC 由服务端独立任务（`tokio::spawn`）执行，客户端刷新/断开连接不会中止启动。
14. 失败回滚（任一步 Err）：abort 看门狗 + 日志/监控任务 → 停并删 head rank0 → ssh 停删 worker rank1 → 停删 vision（所在主机）→ 清除启动中运行态（`clear_tensorfold_start_state`）→ 保留单步错误信息返回 Err（不 emit `model-started`）。启动期间 `stop_model` 取消同样走本回滚。

### 5.4 停止 / 清理

- `stop_model`：沿用现有 `begin_stop` / `StopGuard` / `model-stopped` 流程。TensorFold：先本地 `docker stop/rm` rank0（整体 20s 限时），随后用 `docker container inspect` 复核容器已移除（超时/失败不能假装已停；未确认移除 → Err 保留运行态、不动 worker/sidecar，可重试或手动 `docker rm -f`）；确认移除后再 `stop_remote_containers` 停 worker rank1 + `cleanup_tensorfold_sidecars`（rm vision 本地与 worker、abort 看门狗、清 `tensorfold_busy`、清 join 句柄）。启动期间运行态已发布，`stop_model` 可用于取消启动（启动流程检测到取消后回滚并返回 Err「启动已取消（收到停止请求）」）。其它多机引擎保持原顺序（先远端后本地）。
- `cleanup_processes`（SIGINT/SIGTERM）：沿用现有按 `-rank-0` 停各节点 rank；若 `base.starts_with("adm-tensorfold-")` 追加本机 + worker `docker rm -f adm-tensorfold-<model_id>-vision`。
- 删除模型（模型列表「删除」→ `delete_local_model`）：本机删除 `<data>/models/<model_id>` 后，同时删除清单 `engine_image` 对应的本机 Docker 镜像（若同一镜像仍被其它本地存在的模型共用则保留），并 SSH 删除 worker 的 `<node.model_dir>/<model_id>`（默认 `/home/<user>/models/<model_id>`，与 §4.3 主权重目录同一规则；worker 无该目录视为无需删除）及 worker 上的同一镜像（自动探测免密 sudo）；成功返回摘要；本机已删除但镜像或 worker 删除失败时返回错误（列出失败项与原因，可手动清理残留目录 / 镜像）。TensorFold 缓存（Engram / 资产 / prepared / sessions / cache）不随删除清理（重新准备可复用）。
- 日志落盘统一由 `model_log` 保证，无需额外 gz 归档。

### 5.5 链路探测（双轨 RoCEv2：移植上游 `nodes.sh` 的 `link_info` / `rails` / `rail_info` / `rail_ping` / `probe_rails`）

> 带宽：一根 QSFP 线由两个 PCIe Gen5 x4 twin 组成；双轨 = 200 Gb/s（上游 README 的 decode 64.5 tok/s C=1 等实测均为双轨口径）；单轨仅 ≈112 Gb/s、chunk all-gather 约慢 1.8×（`nodes.sh` 注释）。功能不受单轨影响。

1. 对端起始地址 = `FABRIC_PEER` 非空则用之，否则 `nodes[1].ip`；非 IPv4 先 `getent ahostsv4` 解析；若本机到它是 LAN 路由（`route get` 网卡无 RoCE）→ 遍历 worker 各 RoCE 网口 IPv4 找本机可直达者替换（等价上游 `cx7_peer`）。
2. `link_info(peer)`（本机 + worker 各跑一次，远端把 bash 函数文本经 ssh 发送，同 `worker_link_info` 模式）：`ip -o -4 route get <peer>` → `dev`、`src`；`hca = ls /sys/class/net/<dev>/device/infiniband | head -1`；在本机 `/sys/class/infiniband/<hca>/ports/1/gids/*` 找等于 IPv4-mapped GID（`0000:0000:0000:0000:0000:ffff:aabb:ccdd`，由 `src` 构造）且 `gid_attrs/types/<idx>` 含 `v2` 的 `idx`（GID index，典型 3）；任一缺失 → Err（提示检查 CX7 线 / 光口 IP / `FABRIC_PEER`）。worker 对 `HEAD_ADDR` 反向探测；要求 worker 的 gid 与 head 一致。
3. `rails(dev, gid)`（本机 + worker）：输出逗号分隔 HCA 列表，首项为 `dev` 自己的 HCA：
   - 同子网其他 RoCE v2 网卡：遍历 `/sys/class/net/*`，排除 `dev`；要求 `device/infiniband` 存在、`operstate=up`、有 IPv4（取 `ip -o -4 addr show dev <net> | awk '{print $4}' | head -1`）且与 `dev` 的 IPv4 同网段、该卡 `ports/1/gid_attrs/types/<gid>` 含 `v2` → 追加其 HCA（去重）；
   - twin 配对：`dev` 名匹配 `f[0-9]+np[0-9]+$` 时取尾段 `f<N>np<M>`，遍历 `/sys/class/net/*` 找同尾不同前缀、`operstate=up`、`device/infiniband` 存在、HCA 的 `ports/1/gid_attrs/types/<gid>` 含 `v2` 且未在列表中 → 追加（`twin_of` 逻辑同 §5.7）；
   - `mn.dual_rail == false` → 跳过第 3–5 步的扩展：`headRails = [head_hca]`、`workerRails = [worker_hca]`（单轨）。
4. `probe_rails`（仅 `mn.dual_rail == true` 且两侧 rails 数 > 1 且相等时）：对 k = 1..n-1（第 1 项主轨不探测）：
   - 两端 `rail_info(hca)`：在 `/sys/class/infiniband/<hca>/device/net/*` 取网卡名、IPv4（`ip -o -4 addr show dev <netdev>` 首地址去掩码）、MTU（`/sys/class/net/<netdev>/mtu`）；取不到时输出 `- - -`；worker 端经 ssh 执行相同函数；
   - 两端 IP/MTU 都合法 → `mtu = min(head_mtu, worker_mtu)`；head→worker：`ping -c 2 -W 2 -I <head_rail_dev> -M do -s $((mtu - 28)) <worker_rail_ip>`；worker→head 对称；两端都成功才保留该对 rail；
   - 任一端失败 → 同时从两侧列表丢弃该 k，追加 WARN detail：`second rail <head_hca> (<ip>, MTU <mtu>) <-> <worker_hca> (<ip>, MTU <mtu>) does not reach the peer: NOT used, running on fewer rails`；
   - 探测后两侧 rails 数量不等 → 双方回退仅主轨（同上游）并 WARN。
5. 输出 `LinkInfo { ok, head_addr, worker_addr, head_dev, worker_dev, head_rails: Vec<String>, worker_rails: Vec<String>, gid_index, detail }`；每 rank env：`NCCL_SOCKET_IFNAME=<主 dev>`、`NCCL_IB_HCA=<rails join ",">`、`NCCL_IB_GID_INDEX=<gid>`、`TF_TP_ROCE_HCA=<rails join ",">`。
6. `link` 主轨探测失败只影响 `tensorfold_setup_status.link.ok=false`（`detail` 给原因）；`start` 时主轨失败 Err；第二轨不可达只降级并 WARN（`link.ok=true`，`detail` 与 `model-log` 含告警）。`tensorfold_setup_status` 按当前 `mn.dual_rail` 实际执行 `rails + probe_rails`。

### 5.6 看门狗（D6）

spawn tokio 任务（句柄 `AbortHandle` 存 `AppState.tensorfold_watchdog`），判定逻辑对齐上游 `scripts/memguard.sh`：
- 本机每 0.5 s 读 `/proc/meminfo` 的 `MemAvailable`（kB→GiB）；worker 由独立采样任务每 2 s 经 `ssh_run "awk '/^MemAvailable:/ {printf \"%.1f\", \$2/1048576}' /proc/meminfo"`（超时 5s）读取，读数超过 10 s 视为过期不参与判定（SSH 失败不折算成低内存）；
- 软门槛 `MEMGUARD_GIB`（默认 0.5）：本机或 worker 可用 `< MEMGUARD_GIB` 且持续 ≥ `MEMGUARD_HOLD_S`（默认 4s）未回升 → 触发；期间任一次采样 ≥ 软门槛即清零并记 WARN（持续时长 + 最低值），不停止容器；默认软门槛必须低于正常服务期谷值——引擎允许正常服务回落至 `FLOOR_HARD_GIB`（2.0），260K 上下文请求 prefill 瞬时回落约 1.1–1.4 GiB（head 仅 3.42 GiB 基线时实测 2.25 → 0.81 GiB，旧值 1.0 持续 4s 会误杀正在处理的正常请求），故门槛定为 0.5 并配合清单 `VISION_ON_WORKER=1` + `POOL_TOKENS=1048576` 抬高 head 基线；
- 硬门槛 `MEMGUARD_HARD_GIB`（默认 0.25）：本机连续 2 次采样（间隔 0.5 s）或 worker 连续 2 次独立采样 `< MEMGUARD_HARD_GIB` → 立即触发；
- 触发后先记录 ERROR 日志（`write_log` + `model_log`），再 `docker kill` 本机 rank0 + ssh `docker kill` rank1（无优雅排空，单次 10s 超时）；容器退出由存活监控走停模型流程，任务结束（存活监控异常详情同时列出 rank0/rank1 状态与 `OOMKilled`，容器日志尾部截断保留最新行）；
- `MEMGUARD_GIB<=0` 不启动。

### 5.7 DGX 直连一键部署双轨扩展（`crates/adm-core/src/pages/dgx_deploy.rs`）

**总体**：保持既有 7 步、既有 `dgx-zero-deploy` 事件与 `{step, phase, detail}` 形状、`dgx_deploy_run` 签名不变；仅扩展 step2/3/4 与 `Ctx` 字段。`dual_rail=false` 时行为与改动前一致（只配主轨，`netplan_yaml` 输出与旧版逐字节一致）。

**常量 / 结构**：新增 `DEFAULT_RAIL2_IP_A = "192.168.178.11"`、`DEFAULT_RAIL2_IP_B = "192.168.178.12"`、`NETPLAN_BAK = "/etc/netplan/40-cx7.yaml.adm-bak"`；`Ctx` 新增 `dual_rail: bool`、`rail2_ip_a: String`、`rail2_ip_b: String`、`links_a: Vec<(String, String)>`、`links_b: Vec<(String, String)>`（`(iface, addr_without_prefix)` 有序列表，主轨在前）；`dgx_deploy_run` 入口 `load_settings(app)` 读 `multi_node_args.{dual_rail, rail2_ip_a, rail2_ip_b}`，调用 `validate_rail2_ip`（§4.7）后填入 `Ctx`；原 `iface_a`/`iface_b` 单字段由 `links_*` 取代（step3/4 与 restore 全部改用 `links_*`）。

**Step2 光口探测（`step2_iface` 返回 `(Vec<(String,String)>, Vec<(String,String)>)`）**：
1. 原有探测与校验不变（Up 非空、两侧数量/集合一致）。
2. 主轨判定：逐 iface 执行 `ip -o -4 addr show dev <if> | awk '{print $4}'` 读当前 IPv4；在 A 侧命中 `IP_A/24`、B 侧命中 `IP_B/24` 的网卡为主轨（已部署单轨机器稳定保留原网卡）；否则取原列表首个（沿用旧行为）。
3. twin 识别（`twin_of(iface, up_ifaces) -> Option<String>`）：iface 名匹配 `f[0-9]+np[0-9]+$` 取尾段，在 Up 网卡中找同尾、不同前缀的另一网卡；找不到/多于一个 → 无 twin。
4. `dual_rail=true` 且两侧都找到 twin：`links_a = [(primary_a, IP_A), (twin_a, rail2_ip_a)]`、`links_b = [(primary_b, IP_B), (twin_b, rail2_ip_b)]`，emit step2 detail 逐条列出（主/次、网卡、IP）。仅一侧有 twin 或两侧 twin 不匹配 → emit step2 WARN detail「未检测到成对的 PCIe twin 网口：本次按单轨配置」，`links_*` 仅主轨。
5. `dual_rail=false`：`links_*` 仅主轨（`[(primary, IP)]`），emit「双轨配置已关闭：仅配置主轨」。

**Step3 固定 IP（多网口 netplan 与备份回滚）**：
- `netplan_yaml(links: &[(String, String)]) -> String`：每个 `(iface, addr)` 生成一个 `ethernets` 条目（`dhcp4: no`、`addresses: [<addr>/24]`，已带 `/` 不重复加）；`links.len()==1` 时格式与旧版完全一致（保留旧单测）。`netplan_yaml` 仅接受 1–2 条（超过报错/`debug_assert`）。
- `need_netplan(c, is_a, links)`：对每条 `(iface, addr)` 要求 ① `[ -f NETPLAN_FILE ]` 且文件含 `iface:` 与 `addr/24`，② `ip -4 addr show dev <iface> | grep -q "<addr>/24"`；全部满足才输出 `NETPLAN_READY`，否则 `NETPLAN_NEED`（已部署单轨机器因缺第二轨条目 + IP → NEED，触发幂等补配）。
- `apply_netplan(c, is_a, links)`：
  1. 若 `NETPLAN_FILE` 存在 → `sudo cp -f NETPLAN_FILE NETPLAN_BAK`（备份旧配置；`.adm-bak` 后缀不被 netplan 读取）；
  2. 写入新 yaml（base64 → /tmp → `sudo cp` + `sudo chmod 600`，同现有做法）；
  3. `sudo netplan generate`（**绝不 `netplan apply`**）；
  4. 对每个 iface 执行 `sudo nmcli device set <iface> managed no`，再 `sudo systemctl restart NetworkManager`；
  5. `sudo systemctl daemon-reload; sudo systemctl enable --now systemd-networkd; sudo systemctl restart systemd-networkd; sleep 3;` 然后逐条校验 `ip -4 addr show <iface> | grep -q "<addr>/24"`，全部命中才输出 `NETD_OK`。
  - 任一步失败 → `restore_one(c, is_a, links)` 后返回 Err。
- `restore_one(c, is_a, links)`：若 `NETPLAN_BAK` 存在 → `sudo cp -f NETPLAN_BAK NETPLAN_FILE && sudo rm -f NETPLAN_BAK`；否则 `sudo rm -f NETPLAN_FILE`；`sudo netplan generate || true`；对 `links` 中在恢复后 `NETPLAN_FILE` 里**不存在** `iface:` 的网卡执行 `sudo nmcli device set <iface> managed yes || true`（备份含主轨时主轨保持 networkd 管理，仅新增的 twin 交还 NM）；`sudo systemctl restart NetworkManager || true; sudo systemctl daemon-reload || true; sudo systemctl restart systemd-networkd || true`。
- `step3_netplan`：A/B 分别 `need_netplan` → 跳过时 emit「已包含全部轨道」；否则 `apply_netplan`；B 失败时按现有语义回滚 A（仅当 A 本次应用过），`restore_one` 传 `links_*`；保持 `applied_a/applied_b` 标记。
- 事件 detail 文案区分双轨：`A：写入固定 IP 192.168.177.11（enp1s0f1np1）+ 第二轨 192.168.178.11（enP2p1s0f1np1）`。

**Step4 连通检测**：主轨双向 ping + 双向光口免密 SSH 逻辑与回滚不变；若 `links_a.len() > 1 && links_b.len() > 1` 追加第二轨探测（不参与回滚判定）：
- `ping -c 2 -W 2 -I <twin_a> <rail2_ip_b>`（A 本机）与 `ping -c 2 -W 2 -I <twin_b> <rail2_ip_a>`（B 远端，经 `remote_run`）；
- 两条都成功 → emit step4 run「第二轨连通正常（<twin_a> ↔ <twin_b>）」；
- 任一失败 → emit step4 run WARN「第二轨不可达（…）：不阻断，本次按单轨可用；TensorFold 启动探测会自动降级单轨」，继续 step5（**不调用 `rollback_both`**）。

**Step7**：写回节点表仍用主轨 `IP_A`/`IP_B`；保留 `dual_rail` / `rail2_ip_a` / `rail2_ip_b`（随 `load_settings` 原值保存）。

**已部署单轨机器补配路径**：设置页勾选双轨并填第二轨 IP（自动保存）→ 重新点「开始一键部署」；step1/5/6 幂等跳过或复验，step2 识别 twin，step3 因 `need_netplan` 缺第二轨而重写 `40-cx7.yaml`（先备份旧文件），step4 复验；失败自动恢复旧单轨备份。

## 6. 报错与回滚矩阵

| 场景 | 行为 |
|---|---|
| 非 Linux / 非 `dgx-spark-128G` | 立即 Err，不创建容器 / 文件 |
| `multi_node_args` 未启用或节点数 ≠ 2 / `nodes[0]` 非 self | Err「请在设置页配置 2 台 DGX Spark（可用 DGX 直连一键部署）」 |
| `tensorfold_busy` 占用 | prepare / start / download_model 返回冲突错误「双机准备进行中，请稍候」 |
| 模型运行中 / 启动中（`start_in_progress`）调 prepare | 运行中 Err「请先停止当前模型再准备」；启动中 Err「模型正在启动中，请稍候再准备」（获 `tensorfold_busy` 后复核，避免与 `start_model` 入口瞬时检查交错） |
| 清单找不到模型条目 / `vllm_env` 非法（未知 KEY、冲突、越界） | Err（信息含 KEY 与约束），不执行任何步骤 |
| `prepared` 指纹不匹配 | `start` Err「启动前准备未完成（prepared 指纹未就绪或不匹配），请重新点击「启动」自动准备」（卡片「启动」自动准备已覆盖，正常不出现）；内嵌参考树（ref-bundle）升级 → `assets.ready=false` 且指纹含 `bundle` 哈希失真，自动 prepare 会清旧派生资产并重生成 |
| 镜像/权重/Engram/资产缺失 | prepare 对应步骤 Err，给出可操作提示（见 §5.2），已通过步骤保留 |
| 内存准入不足 | start Err（提示停其它容器 / `POOL_TOKENS` / `VISION_ON_WORKER`），无残留容器 |
| 启动/准备/存活探测连续 3 次 SSH 或 docker 失败 | 启动/视觉/就绪/存活等待立即 Err 或触发停模型并清理（含具体 SSH/docker 错误），不再空等 2400s 误报超时；内存查询 SSH 失败直接报 SSH 错误不折算 0 GiB |
| rank1 / rank0 启动失败或早退 / 就绪超时 | 全量回滚（两 rank + vision + 看门狗 + 运行态），Err 含两侧容器日志尾部（≤50 行；rank1 退出同时带 head 日志）；连续 3 次探测失败立即报错 |
| vision sidecar 启动失败 | 回滚已启动资源，Err 含 sidecar 日志尾部 |
| 冒烟失败 | WARN 日志 + `model-log`，不回滚（D9） |
| 停模型 / 进程退出 | 停两 rank + vision + 看门狗，emit `model-stopped`；启动期间运行态已发布，`stop_model` 可取消启动并回滚，SIGINT/SIGTERM `cleanup_processes` 同样可清理；容器停止未确认（docker 无响应/仍存在）→ Err 保留运行态不 emit stopped |
| 链路探测失败（无路由 / 无入选网卡 / 无 RoCEv2 GID / worker 不可达） | `start` Err（提示检查 CX7 线 / 光口 IP / `FABRIC_PEER`）；`setup_status.link.ok=false`，`detail` 含原因 |
| 第二轨不可达（`dual_rail=true` 但 ping 失败 / 两侧轨数不等 / 未找到 twin） | 仅 WARN（`link.detail` + `model-log`），降级单轨继续启动，`link.ok=true`，`headRails`/`workerRails` 长度 1 |
| `dgx_deploy_run` 双轨配置非法（第二轨 IP 为空 / 非法 IPv4 / 与主轨同网段 / 两 IP 不同网段 / 两 IP 相同） | 步骤 1 前 Err（含字段与约束），不写任何文件 |
| `dgx_deploy` 双轨开启但只探测到单网口 / 无成对 twin | Step2 记 WARN，按单轨配置（不阻断） |
| `dgx_deploy` 第二轨配好但 ping 不通 | Step4 记 WARN，继续后续步骤（不阻断、不回滚；TensorFold 启动时降级单轨） |
| `dgx_deploy` 固定 IP 应用失败 | 恢复 `40-cx7.yaml.adm-bak`（存在时）或删除 `40-cx7.yaml`，交还未在恢复配置中的网卡给 NetworkManager，重启网络服务并返回 Err |

## 7. 测试与验收

**单测（`cargo test --workspace`）**：`parse_params`（默认值、每白名单 KEY 覆盖、非法值、未知 KEY、透传 KEY、白名单派生 env 冲突、重复 KEY）；`build_engine_env`（固定基线包含 §3.3 所列关键键、派生 env 随参数变化、`DRAFT_CHAIN` 随 `PARALLEL`、`ADAPT_BYPASS` 随 `EXPERT_TOPP`、vision env 仅 `VISION=1`、`extra_env` 解析与低优先级覆盖 WARN）；`prepared_fingerprint`（`CONTEXT/POOL_TOKENS/PARALLEL/DRAFTS/KV_SPLIT` 变化必变）；链路探测纯函数（`parse_route_get`、IPv4-mapped GID 匹配、`parse_rails` 同子网 + twin 配对去重、`parse_rail_info`、`twin_of`）；Engram 源缓存自愈（`check_and_heal_engram_src_with`：截断且无 `.aria2` 清理、有 `.aria2` 保留续传、孤立 `.aria2`/0 字节清理、元数据与字节数齐全才 ready）；`dgx_deploy`（`netplan_yaml` 单/双网口且单网口与旧格式一致、`validate_rail2_ip` 各非法分支、`twin_of`、`parse_up_ifaces` 既有用例）；路由/权限拒绝不吞错。

**前端**：`pnpm typecheck` 通过；设置页双轨开关/第二轨 IP 回填默认（旧配置缺失字段 → 勾选 + `192.168.178.11/12`）、保存后 `config.json` 含 `dual_rail/rail2_ip_a/rail2_ip_b`、取消勾选时输入框禁用；卡片无「准备」按钮、无准备/启动前检查弹窗；点「启动」时全量检测准备逻辑，未完成项直接执行 `tensorfold_prepare` 后自动继续 `start_model`；「启动」按钮显示阶段文本（检测准备状态... / 准备 <步骤>... / 同步镜像 N% / 下载 N% / 启动中...），进度随 `tensorfold-prepare` / `image-push-progress` / `model-sync-progress` / `download-progress` / `model-pull-progress` 更新；切页重进状态恢复；失败仅 toast（`启动失败: ...`）；无新路由/导航（`git diff web/index.html` 仅事件转发行）。

**实机（head + worker）**：清单 `engine_image` 指向已推送到 registry 的镜像（或 head 本地用 `build-image.sh` 构建出 `tensorfold-dsv41:...` 并 `docker tag`），prepare 步骤 1 本机缺失时自动 `docker pull`（已存在则跳过），并向 worker `docker save/load` 同步（二跑 skip，`image.worker` 要求 ident 一致）；`dgx_deploy` 开启双轨后两台各出现主轨 + 第二轨 IP 且 `40-cx7.yaml` 含两个 ethernet 条目，重跑 step3 跳过；`dual_rail=false` 时只配主轨；已部署单轨机器重跑一键部署完成补配且失败能恢复备份；TensorFold prepare 首跑生成全部产物，二跑所有步骤 `skip`；start 顺序 worker→head、双轨 `NCCL_IB_HCA` 含 2 个 HCA（`link.headRails.len()==2`）、`/v1/models` 200、冒烟通过、`model-started` 事件含 `port`；不配/拔掉第二轨或 `dual_rail=false` 时 WARN 降级单轨仍可启动；stop 后本机/远端无 `adm-tensorfold-*` 容器且 `model-stopped` 发出；缺镜像 / 缺权重 / 端口占用 / 内存不足各场景报错符合 §6 且无残留容器；`cargo test --workspace` 全绿。

## 8. 任务分解（执行顺序）

| # | 任务 | 文件 | 验收 |
|---|---|---|---|
| T1 | 文档与清单：本规格入库并完成 `AGENTS.md` 文档表更新；`doc/model.json` 追加 §4.1 条目 | `doc/…deploy-plan.md`、`AGENTS.md`、`doc/model.json` | 文档与示例一致，无代码改动 |
| T2 | 镜像脚本与静态资源（可选本地构建 / 推送 registry）：`build-image.sh`（§3.1 / §3.4 合同：可按需本地构建并 `--push`）；vendor 上游 `scripts/seccomp-io-uring.json`、`tools/vision/*` 与 `NOTICE` 到 `scripts/docker/dsv41-tensorfold/` | `scripts/docker/dsv41-tensorfold/` | 在 head 本地执行 `build-image.sh` 产出 `tensorfold-dsv41:dsv41-mul1-tp2-<hash12>`（`LABEL tf.hash` 一致）；`docker run --rm <image> tensorfold-dsv41 --help` 与 `tf-dsv41 --help` 成功；镜像内二进制/`libtfgrammar.so`/`tp_mailbox.fatbin` 齐全；`--save` 导出可在另一台 `docker load` 且 worker 可由 `docker save \| ssh docker load` 同步 |
| T3 | 设置双轨配置：`MultiNodeArgs` 新增 `dual_rail`（默认 `true`）/`rail2_ip_a`（`192.168.178.11`）/`rail2_ip_b`（`192.168.178.12`），更新 `Default`；设置页 `panel-multinode` 新增「双轨 RoCEv2」组（`multi_dual_rail` / `multi_rail2_a` / `multi_rail2_b`）、表单读写、自动保存、禁用态、说明文案、i18n | `crates/adm-core/src/common/types.rs`、`web/views/settings.js`、`web/i18n.js` | §4.7：旧配置反序列化默认开启双轨；开关/输入回填保存正确；`pnpm typecheck` 通过 |
| T4 | `dgx_deploy` 双轨扩展：常量 / `Ctx` / `validate_rail2_ip`、step2 主轨 + twin、step3 多网口 netplan + `.adm-bak` 备份恢复 + `need_netplan` 双口校验、step4 第二轨 ping（失败仅 WARN）、单测 | `crates/adm-core/src/pages/dgx_deploy.rs` | §5.7 / §7：双轨、单轨、已部署补配、回滚均符合规格；旧单网口行为与单测不变 |
| T5 | core 准备模块：`tensorfold.rs`（解析 / env 含 extra_env / 指纹 / 双轨 link / status / prepare）+ `AppState` 锁字段 | `crates/adm-core/src/pages/tensorfold.rs`、`pages/mod.rs`、`app_state.rs` | §7 单测通过；实机 prepare 幂等、事件序列正确、双轨探测正确 |
| T6 | core 启停：`start_tensorfold_dual_node`、日志/存活任务、看门狗、`cleanup_tensorfold_sidecars`；`model_list.rs` 分发与 `stop_model`、`lifecycle.rs` 清理 | `tensorfold.rs`、`model_list.rs`、`lifecycle.rs` | 实机全流程通过；失败场景均回滚且无残留容器 |
| T7 | RPC 注册：`tensorfold_setup_status` / `tensorfold_prepare` | `crates/adm-server/src/rpc.rs` | `cargo check --workspace`；RPC 参数/返回 camelCase 与 §4.4 一致；`cargo test --workspace` 全绿 |
| T8 | 前端：卡片「启动」自动准备 + 按钮阶段状态 + 事件处理 + i18n + 类型（仅 `index.html` 事件转发） | `web/views/model_list.js`、`web/index.html`、`web/i18n.js`、`web/types.d.ts` | 按 §4.6 与 §7 前端验收，`pnpm typecheck` 通过 |
| T9 | 文档同步：spec 命令/事件/进度；`doc/web-cli.md` 运维；`doc/dgx-direct-zero-deploy-plan.md` 记录双轨扩展；`AGENTS.md` 事件表/引擎分发/文档表 | `doc/web-cli-implementation-spec.md`、`doc/web-cli.md`、`doc/dgx-direct-zero-deploy-plan.md`、`AGENTS.md` | 契约文档与实现一致 |
| T10 | 实机联调验收：双轨一键部署 + 补配 → prepare → start → 双轨/单轨降级验证 → 冒烟 → stop → 二次启动；记录内存/磁盘/性能与故障场景 | — | §7 实机项全部通过 |

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-16 | 草案：按上游仓库 `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` 整理双机部署方案 |
| 2026-12-16 | 审核修订：D1 改为首页模型卡片 + 准备弹窗；D5 参数统一在清单 `vllm_env` |
| 2026-12-16 | 精简为面向 AI 开发的实施规格：锁定 D1–D10，重排为不变量 / 上游常量（含固定 env 基线）/ 契约（RPC·事件·目录·前端）/ Rust 实现 / 报错回滚矩阵 / 测试 / 任务分解 |
| 2026-12-16 | 审核修订（D3）：**不做双轨，默认单轨模式**（沿用现有 DGX 直连单口单 IP，只传主网卡单个 HCA；删除 twin / rails / probe_rails 与第二网段要求）；`link` 状态字段改为 `headDev/workerDev/headHca/workerHca/gidIndex` |
| 2026-12-16 | 审核修订（D3 恢复）：**默认双轨 RoCEv2**——设置页「DGX直连配置」新增「双轨 RoCEv2」配置（`multi_node_args.dual_rail` 默认 `true`、`rail2_ip_a=192.168.178.11`、`rail2_ip_b=192.168.178.12`）；`dgx_deploy` step2/3/4 扩展为配两个 PCIe twin 网口（`.adm-bak` 备份回滚、`need_netplan` 双口/实时 IP 幂等检查、已部署单轨机器重跑一键部署补配、第二轨 ping 不通仅 WARN）；§5.5 恢复上游 `rails()`/`probe_rails()` 双轨探测与单轨降级；补写 `extra_env` 注入规则；新增 §4.7 / §5.7，任务重排为 T1–T10 |
| 2026-12-16 | **推理引擎镜像改为本地先构建**：新增 §3.4（推荐在 head 本地执行 `build-image.sh`，不依赖 registry；手工等价 `docker build` 命令；`tf.hash` / `--help` 自检；x86 跨架构与 `--save`/`docker load` 备份路径；与 `prepare` 步骤 1 衔接）；D2、§5.2 步骤 1 报错、§7 实机项、T2 验收同步改为本地构建口径 |
| 2026-12-16 | **实现落地（T1–T9）**：`doc/model.json` 追加 §4.1 条目（`engine_image` 使用 `v1214` 默认 hash `c2340e605303`）；`scripts/docker/dsv41-tensorfold/` 本地构建脚本与上游静态资源入库；`MultiNodeArgs` 三字段与设置页双轨组、`dgx_deploy` 双轨扩展、`pages/tensorfold.rs`、RPC 38→40、前端准备弹窗与事件转发、契约/运维/Agent 文档同步完成；`cargo test --workspace` 与 `pnpm typecheck` 全绿。实机联调（T10）另行在 head+worker 上执行 |
| 2026-12-17 | **交互简化**：取消「准备弹窗」与「启动前检查未通过」提示弹窗；点「启动」时未完成准备步骤直接自动执行 `tensorfold_prepare` 后继续 `start_model`，阶段/进度显示在「启动」按钮上（`S().startStatusText`），不可自动完成的错误仅 toast；§4.6 / §5.3 / §6 / §7 同步 |
| 2026-12-17 | **Engram 下载改走 ModelScope 国内镜像**：`pages/model_list.rs` 新增 `modelscope_fetch_repo_to`（`/models/<repo>/resolve/<rev>/<file>` + `download_with_resume` 断点续传 + `download-progress` 进度事件）；`prepare_step3_engram` 优先 ModelScope（`master`），失败 WARN 回退 hfd/hf-mirror；源缓存自愈改为识别 `.part` 续传、清理旧 `.aria2` / 超预期 `.part`；D4、§3.1、§5.2 步骤 3 与 `web-cli.md` / `AGENTS.md` 同步 |
| 2026-12-17 | **参考树改为二进制内嵌（不走下载）**：新增 `scripts/docker/dsv41-tensorfold/ref-bundle/`（832 文件 ≈10 MB：TensorFold `c464617` 源码 + recipe `391d677` 三个补丁后的结果 + recipe `engine/zig/tools/zig` 完整脚本树（含 `dsv41_triton` / `dsv41_m1_capture.py` / `triton_aot_manifest.py` 等），全部 LF + `SHA256SUMS`）；`pages/tensorfold_ref_bundle.rs` 以 `include_bytes!` 表（`REF_BUNDLE_FILES`）编进二进制；`pages/tensorfold.rs` 删除 `ensure_tf_ref_tree` / `ensure_tools_ref_tree` 与 git 拉取/代理/加速源逻辑，改由 `materialize_ref_bundle` 解压落地 `<data>/tensorfold/refs/{tf-c4646171,tools-c2ff5c72}` 并逐文件校验；§3.2 / §5.2 步骤 4 同步，`proxy.rs` 移除已无调用方的 `apply_subprocess_proxy` |
| 2026-12-17 | **修复 `aot-needs` 报 `NoKernel`**：上一版内嵌 `tools/` 仅带 `triton_fill.py` / `dsv41_rope_tables.py` / `dsv41_triton_options.json`，缺 `dsv41_triton/dsv41_zig_triton`（`_stream_rb2` / `_scores_b` / `_dtopk_b` 等 Zig 引擎自研 Triton kernel）导致 `sigs.json` 不含这些 kernel、`tf-dsv41-assets aot-needs` 首轮即 `NoKernel`；现改为内嵌 recipe `engine/zig/tools/zig` 完整目录（168 文件，同时补齐 `compile` 阶段依赖 `dsv41_m1_capture.py` / `triton_aot_manifest.py` / `dsv41_m5_kv.py`），重新生成 `SHA256SUMS` 与 `REF_BUNDLE_FILES`；`refs/bundle.stamp` 与 `assets-*/ref-bundle.stamp` 版本戳在 bundle 升级后自动重落参考树并清除旧派生资产（`sigs.json` / `rope.bin` / `needs-r*.json` / `aot/`），避免复用旧 `sigs.json` |
| 2026-12-17 | **修复 worker 运行时资产同步后校验恒失败**：`assets_remote_match` 原先把 `stat -Lc %s <path>` 拼进 `echo stat …`，实际只回显命令文本、解析不到数字恒判不一致；改为本地校验 4 个必需产物非空后，远端用 `find -type f -printf '%s\n' \| awk` 统计整个 assets 目录的文件数与总字节并与本地 `dir_stats` 比较（配合 `rsync -a --delete` 确认无缺漏） |
| 2026-12-18 | **启动/停止链路隐患修复**：启动态在清残留/端口检查后、拉起容器前发布到 `running_*`（启动期间 `stop_model` 可取消、SIGINT/SIGTERM `cleanup_processes` 可清理容器；失败/取消回滚后 `clear_tensorfold_start_state` 清态）；清残留提前到端口检查前；内存/视觉/就绪/存活 SSH 或 docker 探测连续 3 次失败即报错（不再空等 2400s / 误报内存 0 GiB）；冒烟前复核取消；就绪等待 rank1 退出同时附 head 日志；`tensorfold_prepare` 检查并复核 `start_in_progress`；`stop_model` 对 TensorFold 改为先停本机 rank0 并用 `docker container inspect` 复核移除，未确认则保留运行态返回 Err，确认后再停 worker rank1 / 清 sidecar |
| 2026-12-18 | **准备状态/指纹补齐 ref-bundle 戳**：`assets_local_ok` / `tensorfold_setup_status.assets.ready` / `skip4` 要求 `assets-*/ref-bundle.stamp` == 当前内嵌清单哈希，`prepared_fingerprint` 追加 `bundle=<ref_bundle_manifest_hash()>`；内嵌参考树升级后旧资产/旧指纹自动失效并重新生成，避免复用缺 kernel 的旧 `sigs.json`/AOT。前端 `tfNeedsPrepare` 的 Engram 就绪改为仅 `packedR0 && packedR1`（源缓存在打包后已删除），避免每次启动重复执行 `tensorfold_prepare`；§4.4/§4.6/§5.2/§5.3/§5.4/§6 同步 |
| 2026-12-18 | **修复 `aot-needs` 报 `exact division produced remainder` panic**：上游 `aot_needs.zig` `poolFromEnv` 对 `TF_DSV41_CONTEXT` 做 `@divExact(limit, 256)`（`KV_SPLIT=1` 时再 `@divExact(pages, 2)`），上下文非 256/512 整数倍时触发 Zig panic（通常来自设置页 `launch_params.ctx_size` 自定义值）；`parse_params` 与 `apply_launch_params` 增加倍页校验并给出明确中文报错，§4.2 `CONTEXT` 行同步 |
| 2026-12-18 | **设置页「最大上下文长度」改为下拉**：固定 256K=`262144` / 512K=`524288`（默认）/ 768K=`786432` / 1M=`1048576` 四档（均为 256/512 整数倍，杜绝自定义非法值触发 `aot-needs` panic）；后端 `DEFAULT_CTX_SIZE` 同步为 `524288`；旧配置非选项值时前端归一到最近选项并静默保存；§4.2 与 README 同步 |
| 2026-12-18 | **修复 260K 上下文 + 多图请求被看门狗误杀**：现场日志（head 2.25 → 0.81 GiB，worker 3.40 GiB，`warn=1 hard=0.5` 持续 4s）显示请求带 5 张图、`sessions: slot 1 resumed 256320 of 260583 prompt tokens from RAM`，属 2048 行 prefill 的正常瞬时内存回落（约 1.1–1.4 GiB，引擎按 `FLOOR_HARD_GIB`/`PREFILL_PRICE` 正常放行）；head 因承载 vision sidecar（`VISION_ON_WORKER=0`）+ ADM 比 worker 少约 2.3 GiB 基线，叠加回落即跌穿旧软门槛 1.0。清单默认改为 `VISION_ON_WORKER=1`（vision 放 worker）+ `POOL_TOKENS=1048576`（≤1M 池，每 rank 再省约 0.88 GiB），使 head 260K 上下文基线从 2.25 升到约 4.3 GiB、prefill 谷值约 2.9 GiB；看门狗默认门槛降为 `MEMGUARD_GIB=0.5` / `MEMGUARD_HARD_GIB=0.25`（仅最后保护，正常请求谷值不再触发）；同步 §3.3、§4.1、§4.2、§5.6 与 `doc/web-cli.md`；远程 `model.json` 需同步这两项（指纹含 `POOL_TOKENS`，改后再次点「启动」会自动重准备） |
| 2026-12-18 | **上游配方升级 `v1214` → `v1.4.5`（修复长时间服务后 rank 被终止）**：`build-image.sh` 默认 `DSV41_UPSTREAM_REF=v1.4.5`（补丁 0001–0110，镜像 hash `b8fada8cbca9`），包含 0080 主机程序缓存上限（旧版每个新 `(rows, context bucket)` 图键泄漏 4–6 MB 主机内存，图缓存淘汰不释放，长时间长上下文会话后被 memguard/内核终止）、0079 多流 CUDA 竞态、0094 恢复会话 fail-fast 等修复；同步 vendor 上游 `v1.4.5` 的 `vision_encoder.py`（`{"ping":true}` 健康探针 / 图片 embedding LRU / `--cache-mib`）与 `inference/image_processor.py`；`doc/model.json` `engine_image` 更新为 `tensorfold-dsv41:dsv41-mul1-tp2-b8fada8cbca9`；同时看门狗触发日志改为先落日志再 `docker kill`（避免与存活监控 abort 竞争丢日志），存活监控异常详情同时列出 rank0/rank1 状态与 `OOMKilled`，`truncate_lines` 改为保留日志尾部（最新行） |
| 2026-12-18 | **推理引擎镜像改为按清单 `engine_image` 拉取**：`prepare_step1_image` 与 `start_tensorfold_inner` 在本机镜像缺失时改调 `model_list::pull_docker_image`（复用多源回退 / 空闲超时重试 / untagged tag 修正 / `model-pull-progress`，日志 tag `TENSORFOLD`），不再报错要求本地 `build-image.sh`；`tensorfold_setup_status.image.worker` 改为要求 worker ident 与本机一致（避免本机拉取/重建新镜像后 worker 仍为同名旧镜像导致准备状态误判就绪、启动反复失败）；前端 `model-pull-progress` 在 TensorFold 准备/启动期间并入步骤 1 进度；§3.4 / §4.4.1 / §4.5 / §4.6 / §5.2 / §5.3 / §7 与 `web-cli.md` / `AGENTS.md` / `README.md` 同步 |
| 2026-12-24 | **模型清单改为编译期内置**：`doc/model.json` 经 `include_str!` 嵌入二进制，`model_list::fetch_model_list` 不再访问远程 `https://adm.tuduoduo.top/b/model.json`；首页列表、下载与启动（含 TensorFold `engine_image` / `vllm_env`）统一读取内置清单，改清单需重新编译；`AGENTS.md` / `README.md` / `web-cli.md` / 实施规格同步 |
