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
| `POST /api/rpc/<cmd>` | 38 个命令，参数 camelCase |
| `GET /api/events?topics=a,b` | SSE 事件流（缺省不含 `model-log`） |
| `GET /test-ui/` | 内置 llama-ui 测试页（同源代理到运行中模型） |
| `POST /api/auth/logout` | 退出登录 |

RPC 成功：`{"ok":true,"data":...}`；失败：`{"ok":false,"code":"...","error":"..."}`（400/401/404/409/499/500）。

## 7. 数据与日志

- 配置：`<data>/config.json`（模型启动参数、多机节点表、代理、语言等）
- 模型：`<data>/models/<model_id>/`（含 `.done`）
- 日志：`<data>/logs/YYYY-MM-DD.jsonl`（一天一个文件，保留 7 天），统一 JSONL：`source=web|cli|docker|core` + `category` / `tag` / `model_id` / `stream` 分类；旧版 `.log` 只读兼容。设置页展示为格式化文本、导出 `.jsonl`；`adm-dgxSpark logs --json` 输出原始 JSONL。格式与 jq 示例见 [`logging.md`](logging.md)。
- 会话：`<data>/sessions.json`；pid：`<data>/adm.pid`

## 8. 排障

| 现象 | 处理 |
|---|---|
| 启动报端口占用 | 已有实例在跑（`adm-dgxSpark status`）；或 `--port` 换端口 |
| 浏览器 401 | token 错误/会话过期：重新登录；`adm-dgxSpark token` 查看；错 5 次会限速 10s |
| 页面能开但数据不刷新 | SSE 被反代缓冲：`proxy_buffering off`、`X-Accel-Buffering: no`；确认 `/api/events` 返回 `text/event-stream` |
| Docker 权限不足 | `adm-dgxSpark doctor` 看提示；设置页「一键修复」或按页面给出的 `usermod/chgrp/chmod` 命令执行后复检 |
| 测试页 503 | 模型未运行或已停止；启动模型后重新打开测试页。直接打开 `/test-ui/` 时服务端会按真实运行态转发（无需先打开控制台测试页）；仍 503 说明后端确实没有运行中的模型 |
| 测试页一直停在加载中 | 现在分别在 `start_test_ui`（10s）、`/test-ui/props`（8s）、iframe 导航（25s）设了超时并显示原因；按提示确认模型已完全启动后点「刷新」，或用「在浏览器中打开」 |
| 多机模型提示「引擎进程正常退出（exit=0）」/「被信号终止」 | 根因是引擎日志转发 `std::thread` 在就绪时调用 `warmup::spawn`，旧实现直接 `tokio::spawn`；该线程没有 Tokio runtime context，必然 panic 并关闭 stdout 管道。之后第一条引擎日志（如测试页 `/v1/models` 的 access log）会让 `docker exec` 收到 SIGPIPE 被杀，连带引擎退出。现已改为：有 runtime 用 `Handle`，无 runtime 自建 current-thread runtime，并加「普通线程调用不 panic」回归测试。前台退出后探测 `/v1/models`、运行中容器不误报正常退出等保护仍保留 |
| 下载/启动请求超时 | 进度以 SSE 为准；反代需 `proxy_read_timeout 3600s` |
| 数据目录属主错乱 | 不要用 root 跑服务；`sudo chown -R $USER <data>` |

## 9. 从桌面版迁移

数据目录完全沿用（`~/.local/share/com.adm.be/`），`config.json`、`models/`、`logs/` 无需迁移。桌面版与 Web 版可共存但不建议同时运行（会争用容器名与端口）。
