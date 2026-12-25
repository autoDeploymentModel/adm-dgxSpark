# 运行日志（统一 JSONL）

ADM-BE 的 **web / cli / docker / core** 日志统一写入同一份按日 JSONL 文件；设置页、CLI 与 AI 分析共用这一份数据。

## 1. 位置与保留

| 平台 | 目录 |
|---|---|
| Linux | `~/.local/share/com.adm.be/logs/` |
| Windows | `%USERPROFILE%\.adm-be\logs\` |
| 任意（覆盖） | `$ADM_DATA_DIR/logs/` |

- 文件：`YYYY-MM-DD.jsonl`（本地日期；一天一个文件，**只追加**）
- 保留：7 天，启动时清理更早文件
- 旧版 `YYYY-MM-DD.log`（纯文本）保留只读兼容：设置页与 `adm-dgxSpark logs` 仍可查看，但不再写入
- 写入失败静默（日志不影响主流程）；每行一次 `write_all`，多线程/多进程（server + CLI）追加安全

## 2. 记录格式（schema v1）

每行一个 JSON 对象：

```json
{"ts":"2026-11-29T12:34:56.789+08:00","level":"INFO","source":"docker","category":"model.runtime","tag":"vLLM","message":"Uvicorn running on http://0.0.0.0:8000","schema":1,"app":"1.0.8","pid":12345,"host":"dgx-a","model_id":"minimax-h3","stream":"stdout"}
```

| 字段 | 类型 | 必有 | 说明 |
|---|---|---|---|
| `ts` | string | ✓ | RFC3339 本地时间（毫秒 + 时区偏移） |
| `level` | string | ✓ | `DEBUG` / `INFO` / `WARN` / `ERROR`（大写） |
| `source` | string | ✓ | 来源：`core` / `web` / `cli` / `docker` |
| `category` | string | ✓ | 业务分类（见 §3），稳定字符串，适合聚合 |
| `tag` | string | ✓ | 组件标签：`vLLM` / `SGLang` / `ComfyUI` / `DOCKER` / `MODEL` / `DOWNLOAD` / `SYNC` / `DGX` / `PROXY` / `PERMISSION` / `APP` / `SERVER` / `RPC` / `AUTH` / `WEB` / `CLI` |
| `message` | string | ✓ | 人类可读内容；可含换行（JSON 已转义，仍是一行一条） |
| `schema` | number | ✓ | 当前为 `1` |
| `app` | string | ✓ | ADM 版本 |
| `pid` | number | ✓ | 进程 ID |
| `host` | string | 否 | `HOSTNAME` / `COMPUTERNAME` |
| `model_id` | string | 否 | 关联模型（容器输出、模型启停） |
| `container` | string | 否 | 关联容器名（退出诊断等） |
| `stream` | string | 否 | docker 输出流：`stdout` / `stderr` |
| `extra` | object | 否 | 结构化上下文（见下方示例） |

## 3. 来源与分类

### source

| source | 写入方 | 例子 |
|---|---|---|
| `web` | HTTP 服务（RPC 动作、登录、启停服务）与前端 `write_app_log` 上报 | `web rpc start_model -> HTTP 200`、`前端异常: ...` |
| `cli` | `adm-dgxSpark` 子命令（开始 / 退出） | `adm model.start 退出 code=0（812ms）` |
| `docker` | 容器 stdout/stderr、镜像拉取/构建、容器退出诊断 | `Uvicorn running on ...` |
| `core` | 服务内部业务（下载、代理、权限、DGX、配置） | `代理地址 ... 无效，下载走直连` |
| `legacy` | 旧版 `YYYY-MM-DD.log` 在 `read_log_raw` / `adm-dgxSpark logs --json` / 导出时逐行转换而来（带 `"legacy":true`） | `{"ts":"...","level":"INFO","source":"legacy",...}` |

### category

| category | 含义 |
|---|---|
| `server` | 服务启动/退出 |
| `auth` | 登录成功/失败/限速/退出 |
| `web.rpc` | Web RPC 动作（写操作与错误） |
| `web` | 前端上报（异常等） |
| `cli` | CLI 命令生命周期 |
| `model` | 模型生命周期（启动、停止、配置） |
| `model.runtime` | 推理引擎/容器运行输出、容器退出诊断 |
| `docker` | Docker 环境、拉镜、构建、运行 |
| `download` | 权重下载 / 断点续传 |
| `sync` | 镜像/模型同步到远端节点 |
| `dgx` | DGX 双机直连部署 |
| `network` | 代理等网络配置 |
| `permission` | docker 权限修复 |
| `settings` | 配置读写（预留） |
| `app` | 应用级调试 |
| `legacy` | 旧版文本日志转换（仅 raw/导出路径） |
| `general` | 未分类 |

### tag → source / category 默认映射

| tag | source | category |
|---|---|---|
| `vLLM` / `SGLang` / `ComfyUI` | `docker` | `model.runtime` |
| `DOCKER` | `docker` | `docker` |
| `MODEL` | `core` | `model` |
| `DOWNLOAD` | `core` | `download` |
| `SYNC` | `core` | `sync` |
| `DGX` | `core` | `dgx` |
| `PROXY` | `core` | `network` |
| `PERMISSION` | `core` | `permission` |
| `SERVER` / `RPC` / `AUTH` / `WEB` | `web` | 同名分类 |
| `CLI` | `cli` | `cli` |
| `APP` | `core` | `app` |

## 4. 典型记录

Web RPC 动作（含耗时与模型上下文，**不记录请求参数**）：

```json
{"ts":"2026-11-29T12:35:01.200+08:00","level":"INFO","source":"web","category":"web.rpc","tag":"RPC","message":"web rpc start_model -> HTTP 200 (812ms)","schema":1,"app":"1.0.8","pid":1234,"extra":{"cmd":"start_model","status":200,"ok":true,"duration_ms":812,"model_id":"minimax-h3","port":8000}}
```

CLI：

```json
{"ts":"2026-11-29T12:36:00.010+08:00","level":"INFO","source":"cli","category":"cli","tag":"CLI","message":"adm model.start 退出 code=0（812ms）","schema":1,"app":"1.0.8","pid":5678,"extra":{"command":"model.start","phase":"end","exit":0,"duration_ms":812,"model_id":"minimax-h3"}}
```

Docker 容器输出：

```json
{"ts":"2026-11-29T12:35:02.345+08:00","level":"WARN","source":"docker","category":"model.runtime","tag":"vLLM","message":"[WARNING] ...","schema":1,"app":"1.0.8","pid":1234,"model_id":"minimax-h3","stream":"stderr"}
```

容器退出诊断（`extra` 带结构化状态，`message` 含 `docker logs --tail 80`）：

```json
{"ts":"2026-11-29T12:40:00.000+08:00","level":"ERROR","source":"docker","category":"model.runtime","tag":"vLLM","message":"[2026-11-29 12:40:00] 引擎容器退出诊断 ...\n--- docker logs --tail 80 ---\n...","schema":1,"app":"1.0.8","pid":1234,"model_id":"minimax-h3","container":"adm-vllm-minimax-h3","extra":{"event":"container.exit","status":"exited","exit_code":137,"oom_killed":true}}
```

## 5. 读取方式

| 场景 | 方式 |
|---|---|
| 人工查看（可读文本） | 设置 → 运行日志；`adm-dgxSpark logs [--date D]` |
| 持续跟踪 | `adm-dgxSpark logs -f`（格式化）；`adm-dgxSpark logs -f --json`（原始 JSONL） |
| AI / 脚本 | 直接读 `<data>/logs/YYYY-MM-DD.jsonl`；或 `adm-dgxSpark logs --json` |
| 页面导出 | 设置 → 运行日志 → 导出日志（`.jsonl`） |

> `adm-dgxSpark logs` / `version` 本身不再写日志，避免读取日志时不断新增记录、形成自反馈。

> `read_log` RPC 默认返回格式化文本（设置页展示）；传 `format: "jsonl"` 返回原始逐行 JSON。旧版 `.log` 也会被转换为 JSONL（`source/category=legacy`、`legacy:true`），因此 `adm-dgxSpark logs --json` 与导出的 `.jsonl` 始终可逐行解析。

## 6. jq 常用查询

```bash
LOG=~/.local/share/com.adm.be/logs/$(date +%F).jsonl

# 仅错误
jq -c 'select(.level=="ERROR")' "$LOG"

# 某个模型的启动时间线
jq -c 'select(.model_id=="minimax-h3") | {ts,level,tag,message}' "$LOG"

# 容器 stderr
jq -c 'select(.source=="docker" and .stream=="stderr")' "$LOG"

# Web 写操作与耗时
jq -c 'select(.source=="web" and .category=="web.rpc") | {ts,cmd:.extra.cmd,status:.extra.status,ms:.extra.duration_ms}' "$LOG"

# 错误按分类聚合
jq -r 'select(.level=="ERROR") | .category' "$LOG" | sort | uniq -c | sort -rn

# 慢请求（>1s）
jq -c 'select((.extra.duration_ms // 0) > 1000) | {ts,cmd:.extra.cmd,ms:.extra.duration_ms}' "$LOG"
```

## 7. 隐私与限制

- **绝不记录** token、密码、SSH 凭据；RPC 只记录命令名/状态/耗时，不记录请求体。
- 容器日志按行原样记录，可能包含模型路径、prompt 片段等；分享日志前请自行检查。
- 单文件读取上限 2MB / 5000 行（UI 与 `adm-dgxSpark logs`），完整历史以文件本身为准。
