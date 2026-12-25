# 模型叠加层（`model_overlay`）

> 实现：`crates/adm-core/src/pages/model_overlay.rs`；下载入口：`model_list::download_model`。
> 适用场景：基座整包已经下载在 `<data>/models/<base_model>/`，另有一个只替换少量张量的「去审查 / abliterated」版本，需要作为**独立 `model_id`** 出现在模型列表中，并且**不重新下载 199 GB 的整包**。

## 1. 背景与目标

以 `DeepSeek-V4.1-Flash-1214-Ablit` 为例：

- 基座 `DeepSeek-V4.1-Flash-1214`（`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`）已下载，占 41 个分片、约 198 GiB。
- 公开整包仓库 `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit`（`d4c6d9e802c506488d9c10170fb90ef1b663979e`）是与基座同布局的 abliterated 版本，逐分片只差 `layers.{10..35}.attn.wo_b.{mul1,suh,svh,trellis}` 这 104 个张量（682,266,728 字节，约 651 MiB）。
- 该版本的 overlay 仓库 `zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit` 是 gated（需要 HF 登录并接受条款），ADM 不保存 HF token，因此本功能不访问它，而是从**公开整包仓库**按张量名取同源数据。
- 新模型 `DeepSeek-V4.1-Flash-1214-Ablit` 使用独立目录、独立 TensorFold prepared/session 缓存与独立容器名；基座模型不受任何修改。两模型各自可下载 / 启动 / 删除。

> 若只想在现有 `DeepSeek-V4.1-Flash-1214` 上原地改写权重（例如 gx10 现场的 `graft_exl3_wo_b.py` 做法），那是手工运维流程，不在本功能内；用本功能生成的是与基座并存的第二个模型。

## 2. 清单字段

```json
{
  "model_id": "DeepSeek-V4.1-Flash-1214-Ablit",
  "model_download_files": [
    "zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit"
  ],
  "model_overlay": {
    "base_model": "DeepSeek-V4.1-Flash-1214",
    "repo": "zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit",
    "revision": "d4c6d9e802c506488d9c10170fb90ef1b663979e",
    "tensor_template": "layers.{layer}.attn.wo_b.{tensor}",
    "tensors": ["mul1", "suh", "svh", "trellis"],
    "layer_min": 10,
    "layer_max": 35
  }
}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `base_model` | 是 | 已下载的基座 `model_id`；必须是单个目录名（不含 `/`、`\`）。运行时会校验 `<data>/models/<base_model>/.done` 与其权重完整性（`local_weights_complete`，含 EXL3 + mul1 校验）。 |
| `repo` | 是 | 公开来源仓库，形如 `org/name`；这是**只读的整包来源**，不会整包下载。gated 仓库会 401/403，不支持。 |
| `revision` | 建议 | 固定到 commit SHA；允许字母、数字、`.`、`_`、`-`，留空用 `main`。 |
| `tensor_template` | 是 | 必须同时含 `{layer}` 与 `{tensor}`；按层号从 `layer_min` 升序、`tensors` 顺序展开。 |
| `tensors` | 是 | 非空、无重复、不能含 `{}` 或空串。 |
| `layer_min` / `layer_max` | 是 | 闭区间，`layer_min ≤ layer_max`；层数 ≤ 4096，展开后张量总数 ≤ 131072。 |

约束：

- 条目仍必须有非空的 `model_download_files`，且为仓库条目（`org/name` 两段；与前端 `isHfRepoId` / `isModelDownloaded` 的既有判定兼容）。**有 `model_overlay` 时该仓库不会交给 hfd 下载**，只用于模型条目的正常展示与显隐；若清单把 `model_download_files` 写成 URL 或第三段通配，会走普通下载路径 / 被前端视作 URL。
- `model_overlay` 不新增 HTTP 命令、不新增 SSE 事件名；下载进度沿用 `download-progress` / `download-complete` / `download-cancelled`，拉镜像沿用 `model-pull-progress`。
- 下载中卡片在「停止下载 N%」下方显示 `download-progress.file` 的当前阶段文案：`规划叠加层 i/26：检查基座分片 …` / `规划叠加层 i/26：读取来源分片头 …`（此时百分比仍为 0%，尚无字节进度）→ `复制叠加分片 i/26：…` → `写入替换张量 k/104：…` → `叠加层写入完成，拉取引擎镜像`；`downloading_phase` 同步记录同一文案，刷新/切页后经 `get_downloading_phases` 恢复显示。
- 启动、准备、看门狗、删除均为现有 `engine=tensorfold` 流程，路径按新的 `model_id` 生成（`<data>/models/<model_id>`、`prepared-<model_id>`、`assets-<model_id>-ctx<CONTEXT>`…）。

## 3. 下载流程

`download_model(modelId, modelFiles, vllmImage)` 的仓库分支命中 `model_overlay` 后：

1. **前置检查**：`base_model` 必须已下载完成（`.done` + `local_weights_complete`），否则返回错误并提示先下载基座；不静默重下 199 GiB。`model_id` 已有 `.done` 时返回「已下载完成，无需重复下载」。
2. **规划**（只读 Range，不下载整包）：
   - 读基座 `model.safetensors.index.json` 的 `weight_map`，把 104 个张量按 index 归到具体分片（当前为 `model-00011-of-00041` … `model-00036-of-00041`，26 片）。
   - 读本地基座分片的 safetensors 头（`8 + header_len` 字节），再对来源仓库同分片发 `Range` 只取远端头；两者都不超过 64 MiB（`MAX_HEADER_BYTES`）。
   - 对每个张量校验：shape、dtype、字节数一致；用基座头里的 `data_offsets` 得到写入 offset，用来源头的 `data_offsets` 得到 Range 起点；单张量 ≤ 128 MiB。任何不匹配直接失败。
3. **磁盘检查**：总计 = 待改写基座分片的完整大小（26 片，约 120.47 GiB）+ 替换张量（约 0.64 GiB）；要求 `disk_free_gib(data_dir) ≥ 总计 + 4 GiB`（`FREE_RESERVE_GIB`），否则拒绝。该检查只覆盖叠加本身；之后 TensorFold `prepare` 的 head / worker 磁盘预检（`prepare_step0_preflight`）仍需通过，见 §5。
4. **暂存**：在 `<data>/.overlay-tmp/<model_id>/` 组装结果：
   - 基座目录里除跳过项（`.done`、`.hfd/`、`model_overlay.json` 等）与 26 个待改写分片外的所有文件**硬链接**进暂存（15 个未涉及分片、index、tokenizer、config、assets…），不占额外空间；极少数文件系统不支持硬链接时退化为复制并计入进度。
   - 26 个待改写分片把基座分片完整复制到暂存（约 120.47 GiB），再对每片逐一发起 `Range` 取 4 个张量、定位到基座 `data_offsets` 并写回。共 104 次 Range（4 B / 10 KB / 16 KB / 25 MiB 四档）。
   - 写 `model_overlay.json` 审计文件（见 §4）。
5. **发布**：`rename` 暂存目录到 `<data>/models/<model_id>/`，再走既有 `finish_model_download`（写 `.done`、发 `download-complete`、按 `engine_image` 拉镜像）。
6. **失败 / 取消**：暂存目录被清理，不发布半成品；基座目录不被改动；状态位与取消标志由 `DownloadCleanupGuard` 清理。取消时发 `download-cancelled`。

**镜像 / 回退**：与普通下载一致由 `build_download_http` 决定——未配置代理时每个请求先 `https://hf-mirror.com/<repo>/resolve/<revision>/…`，失败再 `https://huggingface.co/…`；配置了代理时只用 `huggingface.co`。Range 请求要求 206 且 `Content-Range` 总长与远端头一致，避免把整包或错误数据写进分片。

**不需要 HF token**：模块不读 `HF_TOKEN`；来源仓库必须公开。gated 的 overlay 仓库不会被访问。

## 4. 审计文件 `<data>/models/<model_id>/model_overlay.json`

```json
{
  "schema": 1,
  "model_id": "DeepSeek-V4.1-Flash-1214-Ablit",
  "base_model": "DeepSeek-V4.1-Flash-1214",
  "source_repo": "zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit",
  "source_revision": "d4c6d9e802c506488d9c10170fb90ef1b663979e",
  "tensor_template": "layers.{layer}.attn.wo_b.{tensor}",
  "tensors": ["mul1", "suh", "svh", "trellis"],
  "layer_min": 10,
  "layer_max": 35,
  "rewritten_shards": ["model-00011-of-00041.safetensors", "…"],
  "tensor_count": 104,
  "bytes_replaced": 682266728,
  "bytes_copied": 129356753332,
  "created_at": "2026-12-24T…Z",
  "note": "基座权重副本 + 按张量名从公开整包仓库 Range 取回的替换张量；未重下整包"
}
```

`bytes_copied` 是复制到暂存的 26 个基座分片大小之和；`bytes_replaced` 是 104 个张量的字节数。该文件仅作审计，运行时不读取。

## 5. 磁盘、独立性与运行

- **head 增量**：约 121.1 GiB（26 片复制 120.47 GiB + 替换张量 0.64 GiB；15 个未改写分片与其余文件是基座硬链接）。基座仍占约 198 GiB；下载前 head 至少要有「本次总计 + 4 GiB」的余量。若 256K–1M 上下文所需的 TensorFold prepared 缓存还没生成，准备阶段还需满足原有预检（head 600.5 GiB / worker 300 GiB 的 `disk_free_gib` 门槛，见 `tensorfold.rs::prepare_step0_preflight`）。
- **worker 增量**：TensorFold `prepare` 步骤 2 会把**整个** `<data>/models/<model_id>/` rsync 到 worker 的 `<node.model_dir>/<model_id>`；跨主机不会保留硬链接，因此 worker 还需约 198 GiB 放 Ablit 的完整副本（基座仍在时是两份）。这是当前实现的已知代价；它不影响 head 上「只下载 651 MiB」的目标。
- **独立性**：发布后 Ablit 目录自包含（未改写文件与基座共享 inode）。删除 Ablit 不影响基座；删除基座后 Ablit 的硬链接仍然有效（基座中 26 个原分片会被释放，其余共享文件的数据仍由 Ablit 引用）。若之后要重新下载 Ablit，仍需基座存在。
- **模型目录不可被手工改写**：基座下载后不要对其权重做原地 graft 并期待 Ablit 跟着变——硬链接共享的只是未改写文件，26 个已改写分片是独立副本。
- **运行**：与基座相同，走 TensorFold 双机 TP=2，使用清单的 `engine_image` / `vllm_env`，服务名 `SERVED_NAME` 缺省为 `model_id`（`DeepSeek-V4.1-Flash-1214-Ablit`）；`exclusive_group: dsv41` 仍与基座互斥。prepared 指纹含 `model_dir`，所以两个模型各自准备、切换时重新准备。

## 6. 验证

- `cargo test -p adm-core model_overlay`：7 个非忽略用例，覆盖张量名展开 / 非法配置、safetensors 头解析与 offset 规划、Range 响应解析、基座就绪判定、本地 Range 服务器端到端组装，以及来源张量不匹配时的拒绝。
- 真实数据回归（需联网，`#[ignore]`）：`cargo test -p adm-core plan_against_real_stock_and_source_headers -- --ignored --nocapture`。用环境变量 `ADM_OVERLAY_STOCK_HEADERS`（26 个基座分片头目录）和 `ADM_OVERLAY_STOCK_INDEX`（基座 index）对照 hf-mirror 上 `d4c6d9e…` 的 26 个远端头：26 片全部通过、104 个张量、682,266,728 字节（约 2–5 分钟，主要耗时在 26 次远端头请求）。本次实现已在 gx10 现场取出的真实基座头与真实远端头上验证通过。
- 完整下载 / 启动的端到端验收需在有两节点 DGX Spark 的环境进行：先下载 `DeepSeek-V4.1-Flash-1214`（并准备好 TensorFold），再下载 `DeepSeek-V4.1-Flash-1214-Ablit`，确认 `model_overlay.json`、`.done`、`model-00011…00036` 大小与基座一致、启动后 `/v1/models` 返回独立模型名。上述真实 199 GiB 下载与双机启动未在开发机执行。

## 7. 手工核对清单（现场）

- `DeepSeek-V4.1-Flash-1214-Ablit` 目录含 `ABLIT` 元数据（`model_overlay.json`），`rewritten_shards` 为 26 个；`model-00011`–`model-00036` 的 104 个 `attn.wo_b.*` 与公开来源仓库一致（可用 gx10 现场 `graft_exl3_wo_b.py --dry-run` 或对分片头逐张量比对）。
- 基座 `.done`、index、15 个未改写分片在下载前后不变（硬链接数 +1）。
- 下载后的模型目录 `config.json` / `model.safetensors.index.json` 仍与基座一致（未改量化配置）。
