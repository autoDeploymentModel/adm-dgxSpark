# ADM-BE 部署与运维（无 GUI / Web 控制台）

`adm-dgxSpark` 是单二进制：进程内跑 HTTP 服务，浏览器打开即为完整控制台；模型/容器/Docker/SSH 操作与旧桌面版完全一致。

## 1. 安装

```bash
tar -xzf adm-dgxSpark-aarch64-linux.tar.gz -C /
# 解压后二进制位于 /usr/bin/adm-dgxSpark
```

> 发布产物只有二进制 tar.gz（不打 .deb）；如需系统级管理，用下面的 `adm-dgxSpark service install`。

依赖：Docker（daemon 可用，当前用户能执行 `docker ps`）。GPU 机型需 NVIDIA 驱动 + `nvidia-smi`。

## 2. 首次启动

```bash
adm-dgxSpark serve                 # 默认监听 0.0.0.0:7788
```

首次启动会：

1. 建立数据目录 `~/.local/share/com.adm.be/`（可用 `ADM_DATA_DIR` 覆盖）；
2. 生成访问 token 到 `<data>/token`（权限 0600）；
3. 打印本机与局域网访问地址，例如：

```
ADM-BE v1.0.7  监听 0.0.0.0:7788
本机:   http://127.0.0.1:7788/?token=xxxxxxxx
局域网: http://192.168.1.10:7788/
token:  /home/user/.local/share/com.adm.be/token
数据目录: /home/user/.local/share/com.adm.be
```

浏览器打开后输入 token 登录（会话 7 天，HttpOnly cookie）。`adm-dgxSpark token` 可随时查看，`adm-dgxSpark token --rotate` 轮换（重启服务生效）。

常用参数：

| 参数 | 说明 |
|---|---|
| `--host 127.0.0.1` | 只允许本机访问（配合 SSH 隧道更安全） |
| `--port 7788` | 监听端口 |
| `--no-auth` | 关闭鉴权（仅限隔离内网） |
| `--web-dir <dir>` | 从磁盘读前端（开发用，改完刷新即生效） |
| `--open` | 启动后尝试拉起浏览器 |

## 3. systemd

```bash
sudo adm-dgxSpark service install --user $USER   # 写入 /etc/systemd/system/adm.service
sudo systemctl daemon-reload && sudo systemctl enable --now adm
journalctl -u adm -f
```

`--user` 应为**已在 docker 组**的普通用户（不要用 root 跑，避免数据目录属主漂移）。

## 4. 反向代理与 TLS

默认只提供 HTTP。跨不可信网段请用 SSH 隧道（`ssh -L 7788:127.0.0.1:7788 user@dgx`）或前置 TLS 反代。

nginx 关键配置：

```nginx
location / {
    proxy_pass http://127.0.0.1:7788;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    # SSE / 长任务
    proxy_buffering off;
    proxy_read_timeout 3600s;
}
```

Caddy 同样需要关闭响应缓冲（SSE `/api/events`）。Host 头不做白名单校验，公网 IP / 域名 / 反代均可直接访问。

## 5. CLI

```
adm-dgxSpark serve [...]                      # 启动服务
adm-dgxSpark status [--json]                  # 运行态（模型/端口/uptime）
adm-dgxSpark model list [--json]              # 本地模型
adm-dgxSpark model start <id> [--device d]    # 启动（默认单机；多机配置在设置页维护）
adm-dgxSpark model stop
adm-dgxSpark model download <id> | cancel <id>
adm-dgxSpark config get [key]                 # 读配置（无服务时直接读 config.json）
adm-dgxSpark config set <key> <json|string>
adm-dgxSpark logs [--date YYYY-MM-DD] [-f] [--json]  # --json 输出原始 JSONL
adm-dgxSpark doctor [--json]                  # docker/GPU/token/残留容器自检
adm-dgxSpark token [--rotate]
adm-dgxSpark service install|uninstall [--print]
adm-dgxSpark version
```

- 除 `serve` 外，检测到运行中的服务时命令走 HTTP（Bearer token）；未检测到时 `config`/`logs`/`doctor`/`token` 直接读写本机文件，`model`/`status` 会提示先启动服务。
- 退出码：`0` 成功、`1` 业务失败、`2` 用法错误、`3` 端口被占用、`4` 未找到、`5` 未授权。

## 6. HTTP API 摘要

| 接口 | 说明 |
|---|---|
| `GET /api/health` | 版本 / pid / uptime / 运行模型（免鉴权） |
| `POST /api/auth/login` | `{token}` → Set-Cookie |
| `POST /api/rpc/<cmd>` | 40 个命令，参数 camelCase（含 TensorFold `tensorfold_setup_status` / `tensorfold_prepare`） |
| `GET /api/events?topics=a,b` | SSE 事件流（缺省不含 `model-log`） |
| `GET /test-ui/` | 原生 HTML/CSS/ESM 测试页（标准 OpenAI 同源代理） |
| `POST /api/auth/logout` | 退出登录 |

RPC 成功：`{"ok":true,"data":...}`；失败：`{"ok":false,"code":"...","error":"..."}`（400/401/404/409/499/500）。

## 7. 数据与日志

- 配置：`<data>/config.json`（模型启动参数、多机节点表、代理、语言等）
- 模型：`<data>/models/<model_id>/`（含 `.done`）
- 日志：`<data>/logs/YYYY-MM-DD.jsonl`（一天一个文件，保留 7 天），统一 JSONL：`source=web|cli|docker|core` + `category` / `tag` / `model_id` / `stream` 分类；旧版 `.log` 只读兼容。设置页展示为格式化文本、导出 `.jsonl`；`adm-dgxSpark logs --json` 输出原始 JSONL。格式与 jq 示例见 [`logging.md`](logging.md)。
- 会话：`<data>/sessions.json`；pid：`<data>/adm.pid`
- TensorFold：`<data>/tensorfold/{cache,state,refs,vision}/`（Engram 源/打包、运行时资产、prepared 指纹、rank-secret、seccomp、参考树；worker 侧为 `~/.cache/dsv41-tensorfold/` 与 `~/.local/state/dsv41-tensorfold/`）；主权重仍为 `<data>/models/<model_id>/`
- 叠加模型：`<data>/models/<model_id>/model_overlay.json` 记录基座、来源 revision、替换张量与改写分片；下载中的暂存目录为 `<data>/.overlay-tmp/<model_id>/`（失败/取消自动清理，成功原子 rename）；未改写文件硬链接基座，删除基座不影响已发布的叠加模型

## 8. 排障

| 现象 | 处理 |
|---|---|
| 启动报端口占用 | 已有实例在跑（`adm-dgxSpark status`）；或 `--port` 换端口 |
| 浏览器 401 | token 错误/会话过期：重新登录；`adm-dgxSpark token` 查看；错 5 次会限速 10s |
| 页面能开但数据不刷新 | SSE 被反代缓冲：`proxy_buffering off`、`X-Accel-Buffering: no`；确认 `/api/events` 返回 `text/event-stream` |
| Docker 权限不足 | `adm-dgxSpark doctor` 看提示；设置页「一键修复」或按页面给出的 `usermod/chgrp/chmod` 命令执行后复检 |
| 测试页 503 | 模型未运行或已停止；启动模型后重新打开测试页。直接打开 `/test-ui/` 时服务端会按真实运行态转发（无需先打开控制台测试页）；仍 503 说明后端确实没有运行中的模型 |
| 测试页一直停在加载中 | 现在分别在 `start_test_ui`（10s）、`/test-ui/v1/models`（8s）、iframe 导航（25s）设了超时并显示原因；按提示确认模型已完全启动后点「刷新」 |
| 测试页报 `Origin header does not match this server` | 旧版代理把浏览器 `Origin` 透传给 vLLM，与重写后的 `Host: 127.0.0.1:<模型端口>` 不一致导致 400；新版代理已剥离 `Origin`，升级二进制后重启服务即可 |
| 多机模型提示「引擎进程正常退出（exit=0）」/「被信号终止」 | 多机前台 `docker exec` 退出不代表引擎退出；程序会探测 `/v1/models`，API 仍可用时保留容器与运行状态，不误报正常退出。若 API 也不可用，再按容器退出与日志尾部排查 |
| 下载/启动请求超时 | 进度以 SSE 为准；反代需 `proxy_read_timeout 3600s` |
| 下载报 403/429 或 `Download incomplete` | 已下载文件与 `.aria2` 控件保留。后端每 40 分钟断点重启 hfd 刷新 hf-mirror→Xet 的 1 小时临时签名（403），并以 `-x 4 -j 2` 降并发、失败退避重试（429）；仍失败时查看 `<data>/models/<id>/.hfd/download.log`，稍后重新点「下载」即可续传，勿手删已下文件/`.aria2` |
| 叠加模型下载失败：提示「需要复用基座模型…」/「磁盘空间不足」/ Range 校验失败 | 先下载并完成基座 `DeepSeek-V4.1-Flash-1214`；叠加只复制 26 个分片（约 120.5 GiB）并须多留 4 GiB，下载前 head 可用空间至少约 125 GiB；来源固定到公开整包仓库 commit，若镜像滞后会逐请求回退源站；详见 [`model-overlay.md`](model-overlay.md) |
| 数据目录属主错乱 | 不要用 root 跑服务；`sudo chown -R $USER <data>` |

## 9. 从桌面版迁移

数据目录完全沿用（`~/.local/share/com.adm.be/`），`config.json`、`models/`、`logs/` 无需迁移。桌面版与 Web 版可共存但不建议同时运行（会争用容器名与端口）。

## 10. TensorFold 双机（DeepSeek-V4.1-Flash-1214）

适用：2× DGX Spark（128 GB，Linux），`model.json` 中 `engine: "tensorfold"` 的条目（`model_id: DeepSeek-V4.1-Flash-1214`，EXL3 mul1 · TP=2；以及叠加条目 `DeepSeek-V4.1-Flash-1214-Ablit`，复用基座权重、只追加 651 MB 替换张量，详见 [`model-overlay.md`](model-overlay.md)）。契约与实现细节见 [`deepseek-v41-flash-1214-dual-node-deploy-plan.md`](deepseek-v41-flash-1214-dual-node-deploy-plan.md)。

1. **镜像（按清单 `engine_image` 拉取）**：内置 `model.json`（`doc/model.json`）的 `engine_image` 指向已推送 registry 的镜像（例如 `crpi-2210nfcb9oezh8zh.cn-shenzhen.personal.cr.aliyuncs.com/adm1/deepseekv41f-1214:20261218`）；本机缺失时点「启动」自动 `docker pull`（进度 `model-pull-progress`），随后自动 `docker save \| ssh docker load` 同步到 worker。如需自行构建镜像，仍可执行 `./scripts/docker/dsv41-tensorfold/build-image.sh`（默认上游 pin `v1.4.5`，当前产出 `tensorfold-dsv41:dsv41-mul1-tp2-b8fada8cbca9`；可 `--base` 换基础镜像前缀、`--save` 导出、`--tag` 自定义、`--push` 推送 registry），构建或重新推送后同步更新 `doc/model.json` 的 `engine_image` 并重新编译部署 `adm-dgxSpark`（清单编译期嵌入二进制）；从旧 `v1214` 镜像升级时建议在无请求时段重建并重新点「启动」自动同步 worker 与重生成准备指纹。**旧 `v1214` 镜像缺少上游 0080 主机程序缓存上限修复，长时间长上下文会话会持续泄漏主机内存直至 rank 被终止，务必重建。**
2. **双轨 RoCEv2 直连**：设置页「DGX直连配置」勾选「启用双轨 RoCEv2」（默认开启；主轨 `192.168.177.11/12`，第二轨默认 `192.168.178.11/12`），填好 A/B 密码后点「开始一键部署」。已部署单轨的机器可勾选保存后重新点一次一键部署幂等补配（写前自动备份 `/etc/netplan/40-cx7.yaml.adm-bak`，失败自动恢复）；关闭双轨仅配主轨。第二轨不可达时 TensorFold 自动降级单轨并记 WARN（不阻断，all-gather 约慢 1.8×）。
3. **准备**：卡片不提供独立「准备」按钮；点击卡片「启动」时自动调用 `tensorfold_setup_status` 检测全部准备逻辑（镜像 / 主权重 / Engram / 资产 / 指纹），有未完成项则直接执行 `tensorfold_prepare`（幂等跳过已完成步骤）：① 镜像（本机缺失先按清单 `engine_image` `docker pull`，再→`docker save | ssh docker load` 同步 worker；worker 镜像 ident 与本机不一致也会重新同步）② 主权重（用卡片「下载」按钮，落 `<data>/models/<model_id>` 并 rsync 到 worker）③ Engram（ModelScope 国内镜像拉取，失败回退 hf-mirror/hfd；校验后两 rank 打包）④ 资产（token-map / rope / triton AOT）⑤ 就绪（指纹）。不弹窗阻塞，卡片状态块与「启动」按钮实时显示当前动作/进度/预计剩余（无 ETA 时显示已用时）：`检测准备状态` → `准备 预检/镜像/主权重/Engram/资产/就绪`（内部细化：SSH/镜像检查、镜像同步、rsync 主权重、Engram 下载/打包体积/同步、资产命令与 AOT 编译）→ `启动中`（校验指纹与镜像 / 同步配置与密钥 / 链路探测 / 端口检查 / 清残留 / 内存准入 / 视觉 sidecar / 启动 rank1、rank0 / 等待模型加载就绪 / 冒烟测试）→ `已启动`，准备完成后自动继续启动；步骤不重复生成，日志写入统一 JSONL（设置 → 运行日志，tag `TENSORFOLD`）。参数由清单 `vllm_env` 决定；修改 `CONTEXT/POOL_TOKENS/PARALLEL/DRAFTS/KV_SPLIT` 后再次点「启动」会自动重新准备（指纹失配触发）。**内存余量**：清单默认 `VISION_ON_WORKER=1`（视觉 sidecar 放 worker CX7，不在 head 占约 1–2 GiB）与 `POOL_TOKENS=1048576`（相对 1.5M 每 rank 再省约 0.88 GiB）；260K 上下文请求的 prefill 瞬时回落约 1.1–1.4 GiB，若 `model.json` 仍写旧值 `VISION_ON_WORKER=0` / `POOL_TOKENS=1572864`，head 可用内存会像现场那样从 2.25 GiB 跌到 0.81 GiB 并触发旧看门狗门槛（现默认已降为软 0.5 / 硬 0.25 GiB，仅最后保护）。内置 `doc/model.json` 需同步这两项，改后重新编译 `adm-dgxSpark` 并在卡片点一次「启动」自动重新准备（`POOL_TOKENS` 为指纹项）。
4. **启停与接口**：点卡片「启动」（自动准备未完成项后直接启动，不弹提示窗；缺本机镜像 / 节点未配置等不可自动完成的错误以 toast 展示）；按 worker rank1 → head rank0 → vision sidecar 顺序启动，等 `GET http://127.0.0.1:<PORT>/v1/models` 就绪并做冒烟（冒烟失败仅 WARN 保持运行），发 `model-started`（`port`）；`stop_model` 停两 rank 与 vision 并清理 `adm-tensorfold-*` 容器。对外接口 `http://<head>:<PORT>/v1`（`PORT` 取清单 `vllm_env`，默认 8888）；浏览器测试走底部「测试」Tab（无独立 WebUI）。同一时间只允许运行一个模型；准备与下载/启动互斥（占用时返回「双机准备进行中，请稍候」）。
5. **排查**：节点 / 链路（双轨轨数 / 单轨降级原因）/ 内存 / 磁盘可随时用 `tensorfold_setup_status` 查询；启动或准备失败原因通过 toast（`启动失败: …`）与 `read_log` / `logs --json` 过滤 `tag==TENSORFOLD` 查看。日志目录：head `<data>/logs`，其中模型容器日志由 `logger::model_log` 落盘（`category=model.runtime`）。
