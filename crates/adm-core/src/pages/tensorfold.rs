//! DeepSeek-V4.1-Flash-1214 双机 TensorFold（EXL3 mul1 · TP=2 · 2× DGX Spark）
//!
//! 实施规格：`doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md`。
//! - 参数来自模型清单 `vllm_env`（缺省 = 上游默认）；设置页「模型启动参数」的
//!   `launch_params.port` / `launch_params.ctx_size` 覆盖端口与上下文长度；
//! - 一次性准备流水线 `tensorfold_prepare`（幂等 0..=5）；
//! - 启停两 rank 容器 + 视觉 sidecar，日志统一写入 JSONL；
//! - 双轨 RoCEv2 链路探测（第二轨不可达自动降级单轨并 WARN）。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::bail;
use crate::common::error::AppError;
use crate::common::ssh::{quote_remote_path, sh_quote, ssh_command_tokio, ssh_run};
use crate::common::types::{LaunchParams, MultiNodeArgs, NodeInfo, RemoteModel};
use crate::common::utils::logger;
use crate::ctx::Ctx;

// ===== 常量（照抄上游配方）=====

const ENGRAM_ID: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
const ENGRAM_REV: &str = "1589ebaad349c28fa53ee02584ff0b48c1728522";
const ENGRAM_REV8: &str = "1589ebaa";
/// ModelScope 社区镜像（国内直连）Engram 仓库修订：与 HF 同名仓库，文件大小/sha256 与
/// `ENGRAM_REV` 一致；ModelScope 未发布同 hash 修订，使用 `master`（内容漂移由分片字节数校验兜底）。
const ENGRAM_MODELSCOPE_REVISION: &str = "master";
const ENGRAM_SHARDS: [(&str, u64); 2] = [
    ("model-00047-of-00048.safetensors", 101535150936),
    ("model-00048-of-00048.safetensors", 101537926640),
];
/// 单个 rank 的 Engram 打包产物预期字节数（两个源分片总量的一半，约 94.6 GiB）；
/// 仅用于打包进度/预计剩余估算，最终完整性仍以 `engram_packed_dir_ok` 为准。
const ENGRAM_PACK_BYTES: u64 = 101536538788;
/// Engram 源分片下载尝试次数（含首次）：下载链路偶发截断/中断，
/// 校验不符时清理损坏分片后自动重下一次。
const ENGRAM_FETCH_MAX_ATTEMPTS: u32 = 2;
const ENGINE_LABEL_FIXED: &str = "ashhart/TensorFold@83b5b7f18657";
const REF_TF_REV: &str = "c4646171139ee8a3c38103eaa1699dad226ec12b";
const REF_RECIPE_REV: &str = "c2ff5c723979b258dd40dbbc8177d19b2911ee45";
const VISION_PORT: u16 = 18950;
const WAIT_TIMEOUT: Duration = Duration::from_secs(2400);
const VISION_WAIT: Duration = Duration::from_secs(300);
const MIN_AVAIL_WAIT_S: u64 = 120;
const WATCHDOG_TICK: Duration = Duration::from_millis(500);
const WATCHDOG_WORKER_POLL: Duration = Duration::from_secs(2);
const WATCHDOG_WORKER_STALE: Duration = Duration::from_secs(10);
/// 连续探测失败上限（SSH / docker）：超过即按探测失败处理，避免吞错空等超时
const PROBE_FAIL_LIMIT: u32 = 3;
const IMAGE_IDENT_FMT: &str =
    "{{.RootFS.Layers}}{{.Config.Env}}{{.Config.Entrypoint}}{{.Config.Cmd}}{{.Config.WorkingDir}}";

const SECCOMP_JSON: &str =
    include_str!("../../../../scripts/docker/dsv41-tensorfold/seccomp-io-uring.json");
const VISION_FILES: &[(&str, &str)] = &[
    (
        "vision_encoder.py",
        include_str!("../../../../scripts/docker/dsv41-tensorfold/vision/vision_encoder.py"),
    ),
    (
        "video_frames.py",
        include_str!("../../../../scripts/docker/dsv41-tensorfold/vision/video_frames.py"),
    ),
    (
        "inference/config.json",
        include_str!("../../../../scripts/docker/dsv41-tensorfold/vision/inference/config.json"),
    ),
    (
        "inference/image_processor.py",
        include_str!(
            "../../../../scripts/docker/dsv41-tensorfold/vision/inference/image_processor.py"
        ),
    ),
    (
        "inference/vision.py",
        include_str!("../../../../scripts/docker/dsv41-tensorfold/vision/inference/vision.py"),
    ),
];

/// 固定基线 env（§3.3；`build_engine_env` 必含，值为字面量）
const BASELINE_ENV: &[&str] = &[
    "TF_EXPERIMENTAL=deepseek",
    "TF_TP_WORLD=2",
    "TF_COMM_BACKEND=roce",
    "TF_DSV41_ASSETS=/assets",
    "TF_DSV41_ENGRAM_DIR=/engram",
    "TF_DSV41_PREPARED=/prepared",
    "TF_DSV41_PREPARED_WRITE=1",
    "TF_DSV41_GRAPHS=1",
    "TF_DSV41_R1=1",
    "TF_DSV41_OWN_PREFILL=1",
    "TF_DSV41_SAMPLING=1",
    "TF_DSV41_KV_SPLIT_COMPACT=1",
    "TF_DSV41_KV_SPLIT_DEDUP=1",
    "TF_DSV41_KV_SPLIT_EARLY=1",
    "TF_DSV41_KV_SPLIT_HISTORY=1",
    "TF_DSV41_FORMS_INPLACE=1",
    "TF_DSV41_FLOAT_LINEAR=1",
    "TF_DSV41_IMAGES=native",
    "TF_DSV41_BIAS_VL=1",
    "TF_DSV41_GRAMMAR=1",
    "TENSORFOLD_TOOL_GRAMMAR=0",
    "TF_DSV41_SESSIONS=1",
    "TF_DSV41_SESSION_SLOTS=1",
    "TF_DSV41_SESSION_RAM_MIB=256",
    "TF_DSV41_SESSION_DISK=/sessions",
    "TF_DSV41_SESSION_DISK_GIB=64",
    "TF_DSV41_SESSION_DISK_MIN=1024",
    "TF_DSV41_PREFILL_PIECES=1",
    "TF_DSV41_PREFILL_DECODE_ROWS=512",
    "TF_SSE_PACE=1",
    "TF_DSV41_ENGRAM_GATE=1",
    "TF_DSV41_ENGRAM_WARM=1",
    "TF_DSV41_ENGRAM_REAP_BATCH=1",
    "TF_DSV41_ENGRAM_CACHE=524288",
    "TF_DSV41_L2PF=1",
    "TF_DSV41_L2PF_MB=12",
    "TF_DSV41_L2PF_PACE_GBPS=150",
    "TF_DSV41_PREFETCH_AHEAD=1",
    "TF_DSV41_PREFILL=replay",
    "TF_DSV41_PF_DENSE=fused",
    "TF_DSV41_GM_V2=1",
    "TF_DSV41_GM_V3=1",
    "TF_DSV41_PF_OVERLAP=0",
    "TF_DSV41_PF_OVERLAP_SITE=0",
    "TF_DSV41_INDEX_BUDGET_MIB=64",
    "TF_DSV41_INDEX_BOUND=1",
    "TF_DSV41_SHORT_IDX_SKIP=1",
    "TF_DSV41_STREAM_RB=2",
    "TF_DSV41_KV_NORM_STORE=1",
    "TF_DSV41_KV_SKIP_CLEAN_SYNC=1",
    "TF_DSV41_ROUTER_GROUP_ROT=1",
    "TF_DSV41_X3LD_EPI=1",
    "TF_DSV41_MHC_PFDEC=0",
    "TF_DSV41_COEF_LATE=0",
    "TF_DSV41_LIN2=1",
    "TF_DSV41_LIN2_CLUSTER=0",
    "TF_DSV41_ROUND_GRAPH=1",
    "TF_DSV41_CALIB=zig",
    "TF_DSV41_CALIB_DIR=/cache/calib",
    "TF_DSV41_SAMPLED_CAL=1",
    "TF_DSV41_SAMP_BATCH=1",
    "TF_DSV41_DRAFT_BATCH_PROJ=1",
    "TF_DSV41_DRAFT_OVERLAP=1",
    "TF_DSV41_SPEC_NUCLEUS=1",
    "TF_DSV41_DRAFT_TEMP_ADAPT=0",
    "TF_DSV41_HYBRID_SPARK=0",
    "TF_DSV41_MARKOV_FP8=1",
    "TF_DSV41_MARKOV_FULL=2",
    "TF_DSV41_COPY_DRAFTER=1",
    "TF_DSV41_COPY_FIRST=1",
    "TF_DSV41_LOOKUP=1",
    "TF_DSV41_LOOKUP_MIN=4",
    "TF_DSV41_PREDICTION=1",
    "TF_DSV41_PREDICTION_MAX=65536",
    "TF_DSV41_ROWS_CAP=64",
    "TF_DSV41_BRANCHES=1",
    "TF_DSV41_BRANCHES_PRIO=side",
    "TF_DSV41_MHC_DEFER=1",
    "TF_DSV41_GREEDY_GPU=1",
    "TF_DSV41_SCHEMA_PROMPT=1",
    "TF_DSV41_PF_DENSE_FP8=1",
    "TF_DSV41_DENSE_GB10=1",
    "TF_DSV41_ATTN_SPLIT_P2=1",
    "TF_DSV41_MHC_SITE_ROWS=512",
    "TF_DSV41_DSPARK_WIDTH=5",
    "TF_DSV41_DSPARK_NARROW=3",
    "TF_DSV41_DSPARK_W2=0",
    "TF_DSV41_DS_L2PF_MASK=15",
    "TF_DSV41_DS_DRAFT_NUC=1",
    "TF_DSV41_DS_COMPACT=1",
    "TF_DSV41_DS_NUC_GAMMA=0.5",
    "TF_DSV41_EMC=0",
    "TF_DSV41_DEPTH_JOINT=2",
    "TF_DSV41_DEPTH_HOST_MS=0.5",
    "TF_DSV41_DEPTH_FAIR=0.0",
    "TF_DSV41_MARGIN_CAL=1",
    "TF_DSV41_NUCLEUS=64",
    "TF_DSV41_DRAFT_CAPTURE=1",
    "TF_DSV41_L2PF_F2=1",
    "TF_DSV41_L2PF_O_MB=16",
    "TF_DSV41_L2PF_F_MB=11",
    "TF_DSV41_L2PF_X_MB=16",
    "TF_DSV41_L2PF_HEAD_MB=16",
    "TF_DSV41_L2PF_ENGRAM_LATE=1",
    "TF_DSV41_ENGRAM_WKV_SHARD=1",
    "TF_DSV41_ENGRAM_KEEPALIVE_MS=25",
    "TF_DSV41_BUCKET_VERIFY=1",
    "TF_DSV41_MHC_PROJ_DEFER=14",
    "TF_DSV41_MHC_PROJ_MIN_ROWS=6",
    "TF_DSV41_STALL_EXIT_S=300",
    "TF_TP_MAILBOX_MAX_KB=1024",
    "TF_TP_PLAN_LINK=rdma",
    "TF_TP_PLAN_PIN=auto",
    "TF_TP_PLAN_TIMEOUT=1800",
    "TF_TP_ROCE_FAST=1",
    "TF_TP_ROCE_POLLERS=1",
    "TF_TP_ROCE_STAGGER_NS=150",
    "TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin",
    "TF_DRAIN_S=20",
    "TF_SSE_KEEPALIVE_S=15",
    "NCCL_CUMEM_ENABLE=0",
    "NCCL_CUMEM_HOST_ENABLE=0",
    "HF_HUB_OFFLINE=1",
];

/// 由白名单参数派生 / 内置生成的环境变量名（透传 KEY 与之重名 = 冲突）
const GENERATED_ENV_NAMES: &[&str] = &[
    "TF_DSV41_CONTEXT",
    "TF_DSV41_POOL_TOKENS",
    "TF_DSV41_SLOTS",
    "TF_DSV41_DRAFTS",
    "TF_DSV41_SLOT_DRAFTS",
    "TF_DSV41_SPEC_DRAFT",
    "TF_DSV41_DRAFT_GRAPHS",
    "TF_DSV41_KV_SPLIT",
    "TF_DSV41_EXPERT_TOPP",
    "TF_DSV41_FLOOR_GIB",
    "TF_DSV41_FLOOR_HARD_GIB",
    "TF_DSV41_SERVE_DIP_GIB",
    "TF_DSV41_DRAFT_CHAIN",
    "TF_DSV41_DRAFT_CHAIN_CUDA",
    "TF_DSV41_ADAPT_BYPASS",
    "TF_DSV41_VISION_ADDR",
    "TF_DSV41_VISION_MAX_IMAGES",
    "TF_DSV41_VISION_MAX_ROWS",
];

// ===== 参数（模型清单 vllm_env 白名单）=====

#[derive(Debug, Clone, PartialEq)]
pub struct TensorfoldParams {
    pub context: u64,
    pub pool_tokens: u64,
    pub parallel: u32,
    pub max_tokens: u64,
    pub thinking: bool,
    pub reasoning_effort: String,
    pub drafts: bool,
    pub kv_split: bool,
    pub expert_topp: String,
    pub vision: bool,
    pub vision_on_worker: bool,
    pub vision_max_images: u64,
    pub vision_max_rows: u64,
    pub port: u16,
    pub served_name: String,
    pub fabric_peer: String,
    pub min_avail_gib: f64,
    pub memguard_gib: f64,
    pub memguard_hold_s: u64,
    pub memguard_hard_gib: f64,
    pub floor_gib: f64,
    pub floor_hard_gib: f64,
    pub serve_dip_gib: f64,
    pub passthrough: Vec<String>,
}

impl Default for TensorfoldParams {
    fn default() -> Self {
        Self {
            context: 1048576,
            pool_tokens: 1572864,
            parallel: 4,
            max_tokens: 32768,
            thinking: true,
            reasoning_effort: "high".to_string(),
            drafts: true,
            kv_split: false,
            expert_topp: "0.85".to_string(),
            vision: true,
            vision_on_worker: false,
            vision_max_images: 50,
            vision_max_rows: 40000,
            port: 8888,
            served_name: String::new(),
            fabric_peer: String::new(),
            min_avail_gib: 110.0,
            memguard_gib: 0.5,
            memguard_hold_s: 4,
            memguard_hard_gib: 0.25,
            floor_gib: 3.5,
            floor_hard_gib: 2.0,
            serve_dip_gib: 2.0,
            passthrough: Vec::new(),
        }
    }
}

impl TensorfoldParams {
    /// 应用设置页「模型启动参数」：端口与上下文长度以设置页为准（覆盖清单 `PORT` / `CONTEXT`）。
    /// - `port`：`Some(p)` 且 `p > 0` 生效，缺省/非法回落 vLLM 同款默认 8000；
    /// - `ctx_size`：`Some(c)` 且 `c > 0` 生效（上限 1048576，超限报错；须为 256 的整数倍，
    ///   `KV_SPLIT=1` 时须为 512 的整数倍）；`0`/`None` 保留清单 `CONTEXT`。
    pub fn apply_launch_params(&mut self, launch: &LaunchParams) -> Result<(), AppError> {
        self.port = launch.port.filter(|p| *p > 0).unwrap_or(8000);
        if let Some(ctx) = launch.ctx_size.filter(|c| *c > 0) {
            if ctx > 1_048_576 {
                bail!(
                    "设置页「最大上下文长度」({}) 超过上限 1048576",
                    ctx
                );
            }
            validate_context(ctx as u64, self.kv_split, "设置页「最大上下文长度」")?;
            self.context = ctx as u64;
        }
        Ok(())
    }

    pub fn served_name(&self, model_id: &str) -> String {
        let s = self.served_name.trim();
        if s.is_empty() {
            model_id.to_string()
        } else {
            s.to_string()
        }
    }
}

/// TensorFold KV 池按 256 token 分页，上游 `tf-dsv41-assets` 对 `TF_DSV41_CONTEXT` 做 `@divExact(limit, 256)`
/// （`KV_SPLIT=1` 时再 `@divExact(pages, 2)`），非整数倍会触发 Zig panic（`exact division produced remainder`）。
const TF_CONTEXT_PAGE: u64 = 256;

fn validate_context(context: u64, kv_split: bool, label: &str) -> Result<(), AppError> {
    let align = if kv_split {
        TF_CONTEXT_PAGE * 2
    } else {
        TF_CONTEXT_PAGE
    };
    if context % align != 0 {
        let extra = if kv_split {
            "（KV_SPLIT=1 时须为 512 的整数倍）"
        } else {
            ""
        };
        bail!(
            "{} ({}) 必须为 {} 的整数倍{}（TensorFold KV 池每页 {} token，如 256000、1048576）",
            label,
            context,
            align,
            extra,
            TF_CONTEXT_PAGE
        );
    }
    Ok(())
}

fn parse_positive_u64(key: &str, val: &str, max: Option<u64>) -> Result<u64, AppError> {
    let n: u64 = val.trim().parse().map_err(|_| {
        AppError::msg(format!(
            "vllm_env 参数 {} 非法值「{}」（要求：正整数）",
            key, val
        ))
    })?;
    if n == 0 {
        return Err(AppError::msg(format!(
            "vllm_env 参数 {} 非法值「{}」（要求：正整数）",
            key, val
        )));
    }
    if let Some(m) = max {
        if n > m {
            return Err(AppError::msg(format!(
                "vllm_env 参数 {} 非法值「{}」（要求：≤ {}）",
                key, val, m
            )));
        }
    }
    Ok(n)
}

fn parse_f64_param(key: &str, val: &str) -> Result<f64, AppError> {
    val.trim().parse::<f64>().map_err(|_| {
        AppError::msg(format!(
            "vllm_env 参数 {} 非法值「{}」（要求：数值）",
            key, val
        ))
    })
}

fn parse_bool_01(key: &str, val: &str) -> Result<bool, AppError> {
    match val.trim() {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(AppError::msg(format!(
            "vllm_env 参数 {} 非法值「{}」（要求：0 或 1）",
            key, val
        ))),
    }
}

/// 解析模型清单 `vllm_env`：
/// 1. 每行 `KEY=VALUE`；重复 KEY 取最后一条并记 WARN；
/// 2. 白名单 KEY 校验（失败返回含 KEY 与约束的错误），未出现用默认值；
/// 3. `TF_DSV41_*` / `TF_TP_*` / `NCCL_*` 原样透传，但不得与白名单派生 env 名冲突；
/// 4. 其余未知 KEY 报错「未知 vllm_env 参数: <KEY>」。
pub fn parse_params(lines: &[String]) -> Result<TensorfoldParams, AppError> {
    let mut ordered: Vec<(String, String)> = Vec::new();
    for raw in lines {
        let raw = raw.trim();
        if raw.is_empty() {
            continue;
        }
        let Some((k, v)) = raw.split_once('=') else {
            bail!("vllm_env 行必须为 KEY=VALUE 形式：{}", raw);
        };
        let k = k.trim().to_string();
        let v = v.trim().to_string();
        if k.is_empty() {
            bail!("vllm_env 行缺少 KEY：{}", raw);
        }
        if let Some(pos) = ordered.iter().position(|(ek, _)| *ek == k) {
            ordered.remove(pos);
            logger::write_log(
                "WARN",
                "TENSORFOLD",
                &format!("[vllm_env] 重复 KEY {}，取最后一条（{}）", k, v),
            );
        }
        ordered.push((k, v));
    }

    let mut p = TensorfoldParams::default();
    for (k, v) in ordered {
        match k.as_str() {
            "CONTEXT" => p.context = parse_positive_u64(&k, &v, Some(1048576))?,
            "POOL_TOKENS" => p.pool_tokens = parse_positive_u64(&k, &v, None)?,
            "PARALLEL" => {
                let n = parse_positive_u64(&k, &v, None)?;
                if !(1..=16).contains(&n) {
                    bail!("vllm_env 参数 PARALLEL 非法值「{}」（要求：1–16）", v);
                }
                p.parallel = n as u32;
            }
            "MAX_TOKENS" => p.max_tokens = parse_positive_u64(&k, &v, None)?,
            "THINKING" => p.thinking = parse_bool_01(&k, &v)?,
            "REASONING_EFFORT" => {
                let t = v.trim();
                if !matches!(t, "" | "low" | "medium" | "high" | "xhigh" | "max") {
                    bail!(
                        "vllm_env 参数 REASONING_EFFORT 非法值「{}」（要求：low|medium|high|xhigh|max 或空）",
                        v
                    );
                }
                p.reasoning_effort = t.to_string();
            }
            "DRAFTS" => p.drafts = parse_bool_01(&k, &v)?,
            "KV_SPLIT" => p.kv_split = parse_bool_01(&k, &v)?,
            "EXPERT_TOPP" => {
                let t = v.trim();
                if !t.is_empty() {
                    let f: f64 = t.parse().map_err(|_| {
                        AppError::msg(format!(
                            "vllm_env 参数 EXPERT_TOPP 非法值「{}」（要求：0–1 小数或空）",
                            v
                        ))
                    })?;
                    if !(0.0..=1.0).contains(&f) {
                        bail!("vllm_env 参数 EXPERT_TOPP 非法值「{}」（要求：0–1 小数或空）", v);
                    }
                }
                p.expert_topp = t.to_string();
            }
            "VISION" => p.vision = parse_bool_01(&k, &v)?,
            "VISION_ON_WORKER" => p.vision_on_worker = parse_bool_01(&k, &v)?,
            "VISION_MAX_IMAGES" => p.vision_max_images = parse_positive_u64(&k, &v, None)?,
            "VISION_MAX_ROWS" => p.vision_max_rows = parse_positive_u64(&k, &v, None)?,
            "PORT" => {
                let n = parse_positive_u64(&k, &v, Some(65535))?;
                p.port = n as u16;
            }
            "SERVED_NAME" => {
                if v.trim().is_empty() {
                    bail!("vllm_env 参数 SERVED_NAME 非法值「{}」（要求：非空字符串）", v);
                }
                p.served_name = v.trim().to_string();
            }
            "FABRIC_PEER" => p.fabric_peer = v.trim().to_string(),
            "MIN_AVAIL_GIB" => p.min_avail_gib = parse_f64_param(&k, &v)?,
            "MEMGUARD_GIB" => p.memguard_gib = parse_f64_param(&k, &v)?,
            "MEMGUARD_HOLD_S" => {
                p.memguard_hold_s = v.trim().parse::<u64>().map_err(|_| {
                    AppError::msg(format!(
                        "vllm_env 参数 MEMGUARD_HOLD_S 非法值「{}」（要求：非负整数秒）",
                        v
                    ))
                })?;
            }
            "MEMGUARD_HARD_GIB" => p.memguard_hard_gib = parse_f64_param(&k, &v)?,
            "FLOOR_GIB" => p.floor_gib = parse_f64_param(&k, &v)?,
            "FLOOR_HARD_GIB" => p.floor_hard_gib = parse_f64_param(&k, &v)?,
            "SERVE_DIP_GIB" => p.serve_dip_gib = parse_f64_param(&k, &v)?,
            other => {
                if other.starts_with("TF_DSV41_")
                    || other.starts_with("TF_TP_")
                    || other.starts_with("NCCL_")
                {
                    if GENERATED_ENV_NAMES.contains(&other) {
                        bail!(
                            "vllm_env 透传 KEY {} 与白名单参数派生的内置环境变量重名（冲突）：请改用对应白名单参数",
                            other
                        );
                    }
                    if v.is_empty() {
                        bail!("vllm_env 透传 KEY {} 的值为空（要求：KEY=VALUE 非空值）", other);
                    }
                    p.passthrough.push(format!("{}={}", other, v));
                } else {
                    bail!("未知 vllm_env 参数: {}", other);
                }
            }
        }
    }
    validate_context(p.context, p.kv_split, "vllm_env 参数 CONTEXT")?;
    Ok(p)
}

fn fmt_f64(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{:.1}", v)
    } else {
        format!("{}", v)
    }
}

/// 解析设置页 `extra_env`（每行 KEY=VALUE；忽略空行 / # 注释；键须 [A-Z0-9_] 且长 > 1、值非空，
/// 否则忽略并记 WARN）。
fn parse_extra_env(extra_env: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for raw in extra_env.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            logger::write_log(
                "WARN",
                "TENSORFOLD",
                &format!("[extra_env] 忽略非法行（缺少 KEY=VALUE）：{}", line),
            );
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        let key_ok = k.len() > 1
            && k.chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
        if !key_ok || v.is_empty() {
            logger::write_log(
                "WARN",
                "TENSORFOLD",
                &format!("[extra_env] 忽略非法条目（键须 [A-Z0-9_] 且长>1、值非空）：{}", line),
            );
            continue;
        }
        if let Some(pos) = out.iter().position(|(ek, _)| ek == k) {
            out.remove(pos);
        }
        out.push((k.to_string(), v.to_string()));
    }
    out
}

/// 组装容器环境变量（`KEY=VALUE` 列表）：
/// extra_env（低优先级）→ 固定基线 → 派生 → vision（仅 VISION=1）→ 透传。
/// 同名键后者生效；被覆盖的 extra_env 键记 WARN。
pub fn build_engine_env(
    params: &TensorfoldParams,
    vision_addr: Option<&str>,
    passthrough: &[String],
    extra_env: &str,
) -> Vec<String> {
    let extra = parse_extra_env(extra_env);
    let mut extra_keys: Vec<String> = extra.iter().map(|(k, _)| k.clone()).collect();

    let mut out: Vec<String> = Vec::new();
    let push = |kv: String, out: &mut Vec<String>, extra_keys: &mut Vec<String>| {
        let key = kv.split('=').next().unwrap_or("").to_string();
        if let Some(pos) = extra_keys.iter().position(|k| *k == key) {
            extra_keys.remove(pos);
            logger::write_log(
                "WARN",
                "TENSORFOLD",
                &format!("[extra_env] 同名键 {} 被内置基线/派生环境变量覆盖（忽略 extra_env 值）", key),
            );
        }
        out.push(kv);
    };

    for kv in BASELINE_ENV {
        push((*kv).to_string(), &mut out, &mut extra_keys);
    }

    let bool01 = |b: bool| if b { "1" } else { "0" };
    let draft_chain = if params.parallel <= 1 { 0 } else { 1 };
    let adapt_bypass = if params.expert_topp.is_empty() { 4 } else { 0 };
    let derived: Vec<String> = vec![
        format!("TF_DSV41_CONTEXT={}", params.context),
        format!("TF_DSV41_POOL_TOKENS={}", params.pool_tokens),
        format!("TF_DSV41_SLOTS={}", params.parallel),
        format!("TF_DSV41_DRAFTS={}", bool01(params.drafts)),
        format!("TF_DSV41_SLOT_DRAFTS={}", bool01(params.drafts)),
        format!("TF_DSV41_SPEC_DRAFT={}", bool01(params.drafts)),
        format!("TF_DSV41_DRAFT_GRAPHS={}", bool01(params.drafts)),
        format!("TF_DSV41_KV_SPLIT={}", bool01(params.kv_split)),
        format!("TF_DSV41_FLOOR_GIB={}", fmt_f64(params.floor_gib)),
        format!("TF_DSV41_FLOOR_HARD_GIB={}", fmt_f64(params.floor_hard_gib)),
        format!("TF_DSV41_SERVE_DIP_GIB={}", fmt_f64(params.serve_dip_gib)),
        format!("TF_DSV41_DRAFT_CHAIN={}", draft_chain),
        format!("TF_DSV41_DRAFT_CHAIN_CUDA={}", draft_chain),
        format!("TF_DSV41_ADAPT_BYPASS={}", adapt_bypass),
    ];
    for kv in derived {
        push(kv, &mut out, &mut extra_keys);
    }
    if !params.expert_topp.is_empty() {
        push(
            format!("TF_DSV41_EXPERT_TOPP={}", params.expert_topp),
            &mut out,
            &mut extra_keys,
        );
    }
    if params.vision {
        if let Some(addr) = vision_addr.filter(|s| !s.trim().is_empty()) {
            push(
                format!("TF_DSV41_VISION_ADDR={}", addr.trim()),
                &mut out,
                &mut extra_keys,
            );
        }
        push(
            format!("TF_DSV41_VISION_MAX_IMAGES={}", params.vision_max_images),
            &mut out,
            &mut extra_keys,
        );
        push(
            format!("TF_DSV41_VISION_MAX_ROWS={}", params.vision_max_rows),
            &mut out,
            &mut extra_keys,
        );
    }
    for kv in passthrough {
        push(kv.clone(), &mut out, &mut extra_keys);
    }
    for kv in extra {
        if extra_keys.contains(&kv.0) {
            out.push(format!("{}={}", kv.0, kv.1));
        }
    }
    out
}

// ===== 指纹 =====

pub struct FingerprintInput {
    pub image_ident: String,
    pub model_dir: String,
    pub model_fingerprint: String,
    pub worker_model_dir: String,
    pub assets_dir: String,
    pub context: u64,
    pub pool_tokens: u64,
    pub kv_split: bool,
    pub parallel: u32,
    pub drafts: bool,
    pub worker_ip: String,
}

pub fn prepared_fingerprint(inp: &FingerprintInput) -> String {
    let raw = format!(
        "engine={}\nbundle={}\nimage={}\nmodel={}@{}\nwmodel={}\nengram={}@{}\nassets={}\ncontext={}\npool={}\nkv_split={}\nparallel={}\ndrafts={}\nworker={}\n",
        ENGINE_LABEL_FIXED,
        ref_bundle_manifest_hash(),
        inp.image_ident,
        inp.model_dir,
        inp.model_fingerprint,
        inp.worker_model_dir,
        ENGRAM_ID,
        ENGRAM_REV,
        inp.assets_dir,
        inp.context,
        inp.pool_tokens,
        if inp.kv_split { 1 } else { 0 },
        inp.parallel,
        if inp.drafts { 1 } else { 0 },
        inp.worker_ip,
    );
    sha256_hex(raw.as_bytes())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    out.iter().map(|b| format!("{:02x}", b)).collect()
}

fn model_fingerprint(model_dir: &Path) -> String {
    let Ok(cfg) = std::fs::read(model_dir.join("config.json")) else {
        return "missing".to_string();
    };
    let Ok(idx) = std::fs::read(model_dir.join("model.safetensors.index.json")) else {
        return "missing".to_string();
    };
    let mut h = Sha256::new();
    h.update(&cfg);
    h.update(&idx);
    let out = h.finalize();
    out.iter()
        .take(8)
        .map(|b| format!("{:02x}", b))
        .collect::<String>()
}

// ===== 目录布局 =====

struct TensorfoldLayout {
    data_dir: PathBuf,
    model_dir: PathBuf,
    cache_root: PathBuf,
    state_dir: PathBuf,
    refs_dir: PathBuf,
    vision_dir: PathBuf,
    engram_src_dir: PathBuf,
    engram_r0_dir: PathBuf,
    engram_r1_stage_dir: PathBuf,
    assets_dir: PathBuf,
    prepared_dir: PathBuf,
    sessions_dir: PathBuf,
    cache_dir: PathBuf,
    prepared_state: PathBuf,
    rank_secret_path: PathBuf,
    seccomp_path: PathBuf,
}

impl TensorfoldLayout {
    fn new(data_dir: &Path, model_id: &str, context: u64) -> Self {
        let tf = data_dir.join("tensorfold");
        let cache_root = tf.join("cache");
        let state_dir = tf.join("state");
        Self {
            data_dir: data_dir.to_path_buf(),
            model_dir: data_dir.join("models").join(model_id),
            refs_dir: tf.join("refs"),
            vision_dir: tf.join("vision"),
            engram_src_dir: cache_root.join(format!("engram-src-{}", ENGRAM_REV8)),
            engram_r0_dir: cache_root.join(format!("engram-{}-r0", ENGRAM_REV8)),
            engram_r1_stage_dir: cache_root.join(format!("engram-{}-r1-stage", ENGRAM_REV8)),
            assets_dir: cache_root.join(format!("assets-{}-ctx{}", model_id, context)),
            prepared_dir: cache_root.join(format!("prepared-{}", model_id)),
            sessions_dir: cache_root.join(format!("sessions-{}", model_id)),
            cache_dir: cache_root.join(format!("cache-{}", model_id)),
            cache_root,
            state_dir: state_dir.clone(),
            prepared_state: state_dir.join("prepared"),
            rank_secret_path: state_dir.join("rank-secret"),
            seccomp_path: state_dir.join("seccomp-io-uring.json"),
        }
    }

    fn tf_ref_dir(&self) -> PathBuf {
        self.refs_dir.join(format!("tf-{}", &REF_TF_REV[..8]))
    }

    fn tools_ref_dir(&self) -> PathBuf {
        self.refs_dir.join(format!("tools-{}", &REF_RECIPE_REV[..8]))
    }
}

fn r_home(node: &NodeInfo) -> String {
    let u = node.ssh_user.trim();
    if u.is_empty() {
        "~".to_string()
    } else {
        format!("/home/{}", u)
    }
}

fn r_cache(node: &NodeInfo) -> String {
    format!("{}/.cache/dsv41-tensorfold", r_home(node))
}

fn r_state(node: &NodeInfo) -> String {
    format!("{}/.local/state/dsv41-tensorfold", r_home(node))
}

fn r_model_dir(node: &NodeInfo, model_id: &str) -> String {
    let t = node.model_dir.trim();
    if t.is_empty() {
        let u = node.ssh_user.trim();
        if u.is_empty() {
            format!("~/models/{}", model_id)
        } else {
            format!("/home/{}/models/{}", u, model_id)
        }
    } else {
        format!("{}/{}", t, model_id)
    }
}

fn r_engram_r1_dir(node: &NodeInfo) -> String {
    format!("{}/engram-{}-r1", r_cache(node), ENGRAM_REV8)
}

fn r_assets_dir(node: &NodeInfo, model_id: &str, context: u64) -> String {
    format!("{}/assets-{}-ctx{}", r_cache(node), model_id, context)
}

// ===== 状态结构（RPC tensorfold_setup_status 返回，全部 camelCase）=====

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LinkStatus {
    pub ok: bool,
    pub head_addr: String,
    pub worker_addr: String,
    pub head_dev: String,
    pub worker_dev: String,
    pub head_rails: Vec<String>,
    pub worker_rails: Vec<String>,
    pub gid_index: u32,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ImageStatus {
    pub name: String,
    pub local: bool,
    pub worker: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct WeightsStatus {
    pub local_ready: bool,
    pub worker_ready: bool,
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct EngramStatus {
    pub src_ready: bool,
    pub packed_r0: bool,
    pub packed_r1: bool,
    pub revision: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AssetsStatus {
    pub ready: bool,
    pub context: u64,
    pub dir: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PreparedStatus {
    pub ready: bool,
    pub fingerprint_match: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct NodesStatus {
    pub configured: bool,
    pub worker_ok: bool,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct MemoryStatus {
    pub head_avail_gib: f64,
    pub worker_avail_gib: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DiskStatus {
    pub head_free_gib: f64,
    pub worker_free_gib: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TensorfoldSetupStatus {
    pub image: ImageStatus,
    pub weights: WeightsStatus,
    pub engram: EngramStatus,
    pub assets: AssetsStatus,
    pub prepared: PreparedStatus,
    pub nodes: NodesStatus,
    pub link: LinkStatus,
    pub memory: MemoryStatus,
    pub disk: DiskStatus,
    pub running: bool,
}

// ===== 通用命令辅助 =====

async fn run_cmd_timeout(
    cmd: &mut tokio::process::Command,
    timeout: Duration,
) -> Result<(bool, String, String), AppError> {
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    match tokio::time::timeout(timeout, cmd.output()).await {
        Ok(Ok(o)) => Ok((
            o.status.success(),
            String::from_utf8_lossy(&o.stdout).trim().to_string(),
            String::from_utf8_lossy(&o.stderr).trim().to_string(),
        )),
        Ok(Err(e)) => Err(AppError::msg(format!("执行命令失败: {}", e))),
        Err(_) => Err(AppError::msg(format!("命令执行超时（{}s）", timeout.as_secs()))),
    }
}

async fn run_sh_local(cmd: &str, timeout: Duration) -> Result<(bool, String, String), AppError> {
    let mut c = tokio::process::Command::new("sh");
    c.arg("-c").arg(cmd);
    run_cmd_timeout(&mut c, timeout).await
}

async fn docker_local(
    args: &[&str],
    timeout: Duration,
) -> Result<(bool, String, String), AppError> {
    let mut c = crate::common::utils::platform::docker_cmd_tokio();
    c.args(args);
    run_cmd_timeout(&mut c, timeout).await
}

async fn remote_sudo_docker_prefix(
    node: &NodeInfo,
    key: Option<&str>,
    timeout: Duration,
) -> String {
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        "sudo -n true 2>/dev/null && echo SUDO_OK || echo SUDO_NO",
        timeout,
    )
    .await
    {
        Ok((_, out, _)) if out.contains("SUDO_OK") => "sudo -n docker".to_string(),
        _ => "docker".to_string(),
    }
}

fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

async fn ssh_write_file(
    node: &NodeInfo,
    key: Option<&str>,
    remote_path: &str,
    content: &[u8],
    mode: &str,
) -> Result<(), AppError> {
    use tokio::io::AsyncWriteExt;
    let cmd = format!(
        "umask 077 && cat > {p} && chmod {m} {p}",
        p = quote_remote_path(remote_path),
        m = mode
    );
    let mut c = ssh_command_tokio(&node.ip, &node.ssh_user, node.ssh_port, key, &cmd);
    c.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = c
        .spawn()
        .map_err(|e| AppError::msg(format!("ssh 写入文件启动失败: {}", e)))?;
    if let Some(mut si) = child.stdin.take() {
        si.write_all(content)
            .await
            .map_err(|e| AppError::msg(format!("ssh 写入 {} 失败: {}", remote_path, e)))?;
        let _ = si.shutdown().await;
    }
    let out = tokio::time::timeout(Duration::from_secs(60), child.wait_with_output())
        .await
        .map_err(|_| AppError::msg(format!("ssh 写入 {} 超时", remote_path)))?
        .map_err(|e| AppError::msg(format!("ssh 写入 {} 等待失败: {}", remote_path, e)))?;
    if !out.status.success() {
        return Err(AppError::msg(format!(
            "远端写入 {} 失败: {}",
            remote_path,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(())
}

async fn ssh_mkdir(node: &NodeInfo, key: Option<&str>, paths: &[String]) -> Result<(), AppError> {
    if paths.is_empty() {
        return Ok(());
    }
    let joined = paths
        .iter()
        .map(|p| quote_remote_path(p))
        .collect::<Vec<_>>()
        .join(" ");
    let cmd = format!("mkdir -p {}", joined);
    let (ok, _, err) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await?;
    if !ok {
        bail!("远端创建目录失败: {}", err);
    }
    Ok(())
}

fn set_mode(path: &Path, mode: u32) -> Result<(), AppError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
            .map_err(|e| AppError::msg(format!("设置权限失败 {}: {}", path.display(), e)))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
    }
    Ok(())
}

fn write_local_file(path: &Path, content: &[u8], mode: u32) -> Result<(), AppError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| AppError::msg(format!("创建目录失败 {}: {}", parent.display(), e)))?;
    }
    std::fs::write(path, content)
        .map_err(|e| AppError::msg(format!("写入文件失败 {}: {}", path.display(), e)))?;
    set_mode(path, mode)?;
    Ok(())
}

fn atomic_write_file(path: &Path, content: &[u8], mode: u32) -> Result<(), AppError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| AppError::msg(format!("创建目录失败 {}: {}", parent.display(), e)))?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
        std::process::id()
    ));
    std::fs::write(&tmp, content)
        .map_err(|e| AppError::msg(format!("写入临时文件失败 {}: {}", tmp.display(), e)))?;
    set_mode(&tmp, mode)?;
    std::fs::rename(&tmp, path)
        .map_err(|e| AppError::msg(format!("重命名临时文件失败 {}: {}", path.display(), e)))?;
    Ok(())
}

fn emit_sync_progress(ctx: &Arc<Ctx>, ip: &str, phase: &str, percent: u8, detail: &str) {
    let _ = ctx.emit(
        "model-sync-progress",
        serde_json::json!({
            "ip": ip,
            "phase": phase,
            "percent": percent,
            "detail": detail,
        }),
    );
}

fn emit_image_push(ctx: &Arc<Ctx>, ip: &str, phase: &str, percent: u8, detail: &str) {
    let _ = ctx.emit(
        "image-push-progress",
        serde_json::json!({
            "ip": ip,
            "phase": phase,
            "percent": percent,
            "detail": detail,
        }),
    );
}

fn emit_prepare(
    ctx: &Arc<Ctx>,
    model_id: &str,
    step: u8,
    phase: &str,
    detail: &str,
    percent: Option<u8>,
) {
    let mut v = serde_json::json!({
        "model_id": model_id,
        "step": step,
        "phase": phase,
        "detail": detail,
    });
    if let Some(p) = percent {
        v["percent"] = serde_json::json!(p);
    }
    let _ = ctx.emit("tensorfold-prepare", v);
}

/// `tensorfold-prepare` 的 `run` 阶段细化上报：`detail` 为当前正在执行的具体动作；
/// `percent` / `eta_secs` 可选（能估算时给出，前端据此显示进度与预计剩余时间）。
/// `step` 0..=5 为准备步骤，6 为启动阶段（`start_model` 期间的上报）。
fn emit_prepare_run(
    ctx: &Arc<Ctx>,
    model_id: &str,
    step: u8,
    detail: &str,
    percent: Option<u8>,
    eta_secs: Option<u64>,
) {
    let mut v = serde_json::json!({
        "model_id": model_id,
        "step": step,
        "phase": "run",
        "detail": detail,
    });
    if let Some(p) = percent {
        v["percent"] = serde_json::json!(p);
    }
    if let Some(e) = eta_secs {
        v["eta_secs"] = serde_json::json!(e);
    }
    let _ = ctx.emit("tensorfold-prepare", v);
}

/// 已用时间 + 当前百分比 → 预计剩余秒数（百分比为 0 或不推进时返回 None）。
fn eta_from_percent(started: std::time::Instant, percent: u8) -> Option<u64> {
    if percent == 0 || percent >= 100 {
        return None;
    }
    let elapsed = started.elapsed().as_secs_f64();
    if elapsed < 1.0 {
        return None;
    }
    let eta = elapsed * (100.0 - percent as f64) / percent as f64;
    Some(eta.round().max(1.0) as u64)
}

/// 目录顶层文件总字节数（Engram 打包输出为顶层两个 .bin 文件，轮询它估算进度）。
fn dir_top_files_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.metadata().ok())
                .filter(|m| m.is_file())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn tf_log(ctx: &Arc<Ctx>, model_id: &str, level: &str, line: &str) {
    let source = if level == "ERROR" || level == "WARN" {
        "stderr"
    } else {
        "stdout"
    };
    logger::model_log(ctx, model_id, level, "TENSORFOLD", line, source);
}

fn truncate_lines(s: &str, n: usize) -> String {
    let t = tail_lines(s.trim(), n);
    let count = t.chars().count();
    if count <= 2000 {
        return t;
    }
    let mut out = String::from("…");
    for ch in t.chars().skip(count - 1999) {
        out.push(ch);
    }
    out
}

// ===== 链路探测（双轨 RoCEv2：移植上游 nodes.sh link_info / rails / rail_info / probe_rails）=====

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LinkSide {
    pub addr: String,
    pub dev: String,
    pub hca: String,
    pub gid_index: Option<u32>,
}

pub fn parse_route_get(out: &str) -> Option<(String, String)> {
    let toks: Vec<&str> = out.split_whitespace().collect();
    let mut dev: Option<String> = None;
    let mut src: Option<String> = None;
    for i in 0..toks.len() {
        if toks[i] == "dev" && i + 1 < toks.len() && dev.is_none() {
            dev = Some(toks[i + 1].to_string());
        } else if toks[i] == "src" && i + 1 < toks.len() && src.is_none() {
            src = Some(toks[i + 1].to_string());
        }
    }
    match (dev, src) {
        (Some(d), Some(s)) if !d.is_empty() && !s.is_empty() => Some((d, s)),
        _ => None,
    }
}

pub fn ipv4_to_mapped_gid(src: &str) -> Option<String> {
    let ip: std::net::Ipv4Addr = src.trim().parse().ok()?;
    let o = ip.octets();
    Some(format!(
        "0000:0000:0000:0000:0000:ffff:{:02x}{:02x}:{:02x}{:02x}",
        o[0], o[1], o[2], o[3]
    ))
}

/// 在 `(idx, gid, type)` 列表里找 IPv4-mapped GID 且类型含 v2 的 GID index
pub fn find_gid_index(src: &str, entries: &[(String, String, String)]) -> Option<u32> {
    let want = ipv4_to_mapped_gid(src)?;
    for (idx, gid, ty) in entries {
        if gid.trim().eq_ignore_ascii_case(&want) && ty.to_ascii_lowercase().contains("v2") {
            if let Ok(n) = idx.trim().parse::<u32>() {
                return Some(n);
            }
        }
    }
    None
}

pub fn parse_link_info(out: &str) -> Option<LinkSide> {
    let line = out
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("ERR"))?;
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 4 {
        return None;
    }
    let dash_to_empty = |s: &str| if s == "-" { String::new() } else { s.to_string() };
    let gid = if toks[3] == "-" {
        None
    } else {
        toks[3].parse::<u32>().ok()
    };
    Some(LinkSide {
        addr: dash_to_empty(toks[0]),
        dev: dash_to_empty(toks[1]),
        hca: dash_to_empty(toks[2]),
        gid_index: gid,
    })
}

pub fn parse_rails(out: &str) -> Vec<String> {
    let mut res: Vec<String> = Vec::new();
    for part in out.trim().split(',') {
        let p = part.trim();
        if !p.is_empty() && !res.iter().any(|x| x == p) {
            res.push(p.to_string());
        }
    }
    res
}

/// 提取网卡名尾段 `f<N>np<M>`（Spark 风格命名；非该形态返回 None）
pub fn iface_tail(iface: &str) -> Option<&str> {
    let idx = iface.rfind('f')?;
    let tail = &iface[idx..];
    let rest = tail.strip_prefix('f')?;
    let np = rest.find("np")?;
    let n = &rest[..np];
    let m = &rest[np + 2..];
    if n.is_empty()
        || m.is_empty()
        || !n.bytes().all(|b| b.is_ascii_digit())
        || !m.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some(tail)
}

pub fn twin_of(iface: &str, all: &[String]) -> Option<String> {
    let tail = iface_tail(iface)?;
    let mut found: Option<String> = None;
    for other in all {
        if other == iface {
            continue;
        }
        if iface_tail(other) == Some(tail) {
            if found.is_some() {
                return None;
            }
            found = Some(other.clone());
        }
    }
    found
}

/// 单张网卡的 sysfs/地址快照（供 `compute_rails` 纯逻辑单测）
#[derive(Debug, Clone)]
pub struct NetProbe {
    pub name: String,
    pub is_roce: bool,
    pub up: bool,
    pub ipv4_cidr: Option<String>,
    pub hca: String,
    pub gid_v2: bool,
}

fn same_24(a_cidr: &str, b_cidr: &str) -> bool {
    let a = a_cidr.split('/').next().unwrap_or(a_cidr);
    let b = b_cidr.split('/').next().unwrap_or(b_cidr);
    match (a.parse::<std::net::Ipv4Addr>(), b.parse::<std::net::Ipv4Addr>()) {
        (Ok(ia), Ok(ib)) => ia.octets()[..3] == ib.octets()[..3],
        _ => false,
    }
}

/// 计算 rails（HCA 列表，主轨在首位）：
/// 1) 同子网其他 up RoCE v2 网卡；2) `fNnpM` 尾段相同的 PCIe twin；去重。
pub fn compute_rails(dev: &str, nets: &[NetProbe]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let Some(primary) = nets.iter().find(|n| n.name == dev) else {
        return out;
    };
    if !primary.hca.is_empty() {
        out.push(primary.hca.clone());
    }
    let Some(dev_cidr) = primary.ipv4_cidr.as_deref() else {
        return out;
    };
    for n in nets {
        if n.name == dev || !n.is_roce || !n.up || !n.gid_v2 || n.hca.is_empty() {
            continue;
        }
        if let Some(ip) = n.ipv4_cidr.as_deref() {
            if same_24(dev_cidr, ip) && !out.iter().any(|x| x == &n.hca) {
                out.push(n.hca.clone());
            }
        }
    }
    if let Some(tail) = iface_tail(dev) {
        for n in nets {
            if n.name == dev || !n.is_roce || !n.up || !n.gid_v2 || n.hca.is_empty() {
                continue;
            }
            if iface_tail(&n.name) == Some(tail) && !out.iter().any(|x| x == &n.hca) {
                out.push(n.hca.clone());
            }
        }
    }
    out
}

pub fn parse_rail_info(out: &str) -> Option<(String, String, u32)> {
    let line = out.lines().map(str::trim).find(|l| !l.is_empty())?;
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 3 || toks[0] == "-" || toks[1] == "-" {
        return None;
    }
    if toks[1].parse::<std::net::Ipv4Addr>().is_err() {
        return None;
    }
    let mtu = toks[2].parse::<u32>().ok()?;
    Some((toks[0].to_string(), toks[1].to_string(), mtu))
}

const LINK_INFO_FN: &str = r#"link_info() {
  route=$(ip -o -4 route get "$1" 2>/dev/null) || { echo "ERR no-route"; return 0; }
  dev=$(printf '%s\n' "$route" | sed -n 's/.* dev \([^ ]*\).*/\1/p')
  src=$(printf '%s\n' "$route" | sed -n 's/.* src \([^ ]*\).*/\1/p')
  hca=$(ls /sys/class/net/"$dev"/device/infiniband 2>/dev/null | head -1)
  idx="-"
  if [ -n "$src" ] && [ -n "$hca" ]; then
    want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(echo "$src" | tr '.' ' '))
    for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
      [ -e "$f" ] || continue
      gid=$(cat "$f" 2>/dev/null) || continue
      [ "$gid" = "$want" ] || continue
      type=$(cat /sys/class/infiniband/"$hca"/ports/1/gid_attrs/types/"${f##*/}" 2>/dev/null)
      case "$type" in *v2*) idx="${f##*/}"; break;; esac
    done
  fi
  echo "$src ${dev:--} ${hca:--} $idx"
}"#;

const RAILS_FN: &str = r#"rails() {
  dev=$1; gid=$2
  cidr=$(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}' | head -1)
  net=${cidr%/*}; net=${net%.*}; net="${net}."
  hcas=$(ls /sys/class/net/"$dev"/device/infiniband 2>/dev/null | head -1)
  [ -n "$hcas" ] || { echo ""; return 0; }
  for n in /sys/class/net/*; do
    other=${n##*/}
    [ "$other" = "$dev" ] && continue
    [ -d "$n/device/infiniband" ] || continue
    [ "$(cat "$n/operstate" 2>/dev/null)" = up ] || continue
    ip=$(ip -o -4 addr show dev "$other" 2>/dev/null | awk '{print $4}' | head -1)
    [ -n "$ip" ] || continue
    oip=${ip%%/*}; oip=${oip%.*}; oip="${oip}."
    [ "$oip" = "$net" ] || continue
    idx=$(ls "$n/device/infiniband" 2>/dev/null | head -1)
    [ -n "$idx" ] || continue
    case ",$hcas," in *",$idx,"*) ;; *) case "$(cat /sys/class/infiniband/$idx/ports/1/gid_attrs/types/$gid 2>/dev/null)" in *v2*) hcas="$hcas,$idx";; esac;; esac
  done
  tail=$(printf '%s\n' "$dev" | sed -n 's/.*f\([0-9][0-9]*np[0-9][0-9]*\)$/\1/p')
  [ -n "$tail" ] || { echo "$hcas"; return 0; }
  for n in /sys/class/net/*; do
    other=${n##*/}
    [ "$other" = "$dev" ] && continue
    case "$other" in *f"$tail") ;; *) continue ;; esac
    [ "$other" = "f$tail" ] && continue
    [ -d "$n/device/infiniband" ] || continue
    [ "$(cat "$n/operstate" 2>/dev/null)" = up ] || continue
    ib2=$(ls "$n/device/infiniband" 2>/dev/null | head -1)
    [ -n "$ib2" ] || continue
    case ",$hcas," in *",$ib2,"*) continue ;; esac
    case "$(cat /sys/class/infiniband/$ib2/ports/1/gid_attrs/types/$gid 2>/dev/null)" in *v2*) hcas="$hcas,$ib2";; esac
  done
  echo "$hcas"
}"#;

const RAIL_INFO_FN: &str = r#"rail_info() {
  for n in /sys/class/infiniband/"$1"/device/net/*; do
    [ -d "$n" ] || continue
    nb=${n##*/}
    ip=$(ip -o -4 addr show dev "$nb" 2>/dev/null | awk '{print $4}' | head -1 | cut -d/ -f1)
    mtu=$(cat "$n/mtu" 2>/dev/null || echo 1500)
    echo "$nb $ip $mtu"
    return 0
  done
  echo "- - -"
}"#;

async fn link_info_local(peer: &str) -> Result<Option<LinkSide>, AppError> {
    let (ok, out, _) = run_sh_local(
        &format!("{}\nlink_info {}", LINK_INFO_FN, sh_quote(peer)),
        Duration::from_secs(15),
    )
    .await?;
    if !ok {
        return Ok(None);
    }
    Ok(parse_link_info(&out))
}

async fn link_info_remote(
    node: &NodeInfo,
    key: Option<&str>,
    peer: &str,
) -> Result<Option<LinkSide>, AppError> {
    let cmd = format!("{}\nlink_info {}", LINK_INFO_FN, sh_quote(peer));
    let (ok, out, _) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await?;
    if !ok {
        return Ok(None);
    }
    if out.trim().starts_with("ERR") {
        return Ok(None);
    }
    Ok(parse_link_info(&out))
}

async fn rails_local(dev: &str, gid: u32) -> Vec<String> {
    let (ok, out, _) = match run_sh_local(
        &format!("{}\nrails {} {}", RAILS_FN, sh_quote(dev), gid),
        Duration::from_secs(15),
    )
    .await
    {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    if !ok {
        return Vec::new();
    }
    parse_rails(&out)
}

async fn rails_remote(node: &NodeInfo, key: Option<&str>, dev: &str, gid: u32) -> Vec<String> {
    let cmd = format!("{}\nrails {} {}", RAILS_FN, sh_quote(dev), gid);
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await
    {
        Ok((true, out, _)) => parse_rails(&out),
        _ => Vec::new(),
    }
}

async fn rail_info_local(hca: &str) -> Option<(String, String, u32)> {
    let (ok, out, _) = run_sh_local(
        &format!("{}\nrail_info {}", RAIL_INFO_FN, sh_quote(hca)),
        Duration::from_secs(15),
    )
    .await
    .ok()?;
    if !ok {
        return None;
    }
    parse_rail_info(&out)
}

async fn rail_info_remote(
    node: &NodeInfo,
    key: Option<&str>,
    hca: &str,
) -> Option<(String, String, u32)> {
    let cmd = format!("{}\nrail_info {}", RAIL_INFO_FN, sh_quote(hca));
    let (ok, out, _) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await
    .ok()?;
    if !ok {
        return None;
    }
    parse_rail_info(&out)
}

async fn rail_ping_local(dev: &str, peer: &str, mtu: u32) -> bool {
    let size = mtu.saturating_sub(28);
    match run_sh_local(
        &format!(
            "ping -c 2 -W 2 -I {} -M do -s {} {} >/dev/null 2>&1",
            sh_quote(dev),
            size,
            sh_quote(peer)
        ),
        Duration::from_secs(15),
    )
    .await
    {
        Ok((ok, _, _)) => ok,
        Err(_) => false,
    }
}

async fn rail_ping_remote(
    node: &NodeInfo,
    key: Option<&str>,
    dev: &str,
    peer: &str,
    mtu: u32,
) -> bool {
    let size = mtu.saturating_sub(28);
    let cmd = format!(
        "ping -c 2 -W 2 -I {} -M do -s {} {} >/dev/null 2>&1",
        sh_quote(dev),
        size,
        sh_quote(peer)
    );
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await
    {
        Ok((ok, _, _)) => ok,
        Err(_) => false,
    }
}

fn is_ipv4_str(s: &str) -> bool {
    s.trim().parse::<std::net::Ipv4Addr>().is_ok()
}

/// worker CX7 地址（当 x 对端经 LAN 地址到达时替换为可直达的 CX7 地址，等价上游 `cx7_peer`）
async fn cx7_peer_remote(node: &NodeInfo, key: Option<&str>) -> Option<String> {
    let cmd = "for d in /sys/class/net/*; do [ -d \"$d/device/infiniband\" ] && ip -o -4 addr show dev \"${d##*/}\" 2>/dev/null; done | awk '{print $4}' | cut -d/ -f1";
    let (ok, out, _) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        cmd,
        Duration::from_secs(15),
    )
    .await
    .ok()?;
    if !ok {
        return None;
    }
    for a in out.lines().map(str::trim).filter(|l| is_ipv4_str(l)) {
        let (rok, rout, _) = run_sh_local(
            &format!("ip -o -4 route get {}", sh_quote(a)),
            Duration::from_secs(10),
        )
        .await
        .ok()?;
        if !rok || rout.contains(" via ") {
            continue;
        }
        let Some((dev, _)) = parse_route_get(&rout) else {
            continue;
        };
        if Path::new(&format!("/sys/class/net/{}/device/infiniband", dev)).exists() {
            return Some(a.to_string());
        }
    }
    None
}

fn normalize_rails(mut rails: Vec<String>, primary: &str) -> Vec<String> {
    rails.retain(|r| !r.is_empty() && r != primary);
    let mut out = vec![primary.to_string()];
    for r in rails {
        if !out.iter().any(|x| x == &r) {
            out.push(r);
        }
    }
    out
}

/// 链路探测（§5.5）：返回 Ok(LinkInfo) 时 `link.ok=true`；第二轨不可达/缺失只降级并 WARN，
/// 主轨探测失败返回 Err。
pub(crate) async fn detect_link(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    fabric_peer: &str,
    dual_rail: bool,
    log_model: bool,
) -> Result<LinkStatus, AppError> {
    let node = mn
        .nodes
        .get(1)
        .ok_or_else(|| AppError::msg("缺少 worker 节点（nodes[1]）".to_string()))?;
    if node.is_self {
        bail!("节点清单第 2 条（rank 1）不能勾选「本机」");
    }
    let owner: Option<Arc<Ctx>> = if log_model { Some(ctx.clone()) } else { None };
    let warn = |msg: &str| {
        logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
        if let Some(c) = &owner {
            logger::model_log(c, model_id, "WARN", "TENSORFOLD", msg, "stderr");
        }
    };
    let info_log = |msg: &str| {
        logger::write_log("INFO", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
        if let Some(c) = &owner {
            logger::model_log(c, model_id, "INFO", "TENSORFOLD", msg, "stdout");
        }
    };

    let mut peer = if !fabric_peer.trim().is_empty() {
        fabric_peer.trim().to_string()
    } else {
        node.ip.trim().to_string()
    };
    if !is_ipv4_str(&peer) {
        let (ok, out, _) = run_sh_local(
            &format!(
                "getent ahostsv4 {} | awk 'NR==1{{print $1}}'",
                sh_quote(&peer)
            ),
            Duration::from_secs(10),
        )
        .await
        .unwrap_or((false, String::new(), String::new()));
        let resolved = out.lines().next().unwrap_or("").trim().to_string();
        if !ok || !is_ipv4_str(&resolved) {
            bail!(
                "链路探测失败：无法解析对端 {} 为 IPv4 地址（请检查 FABRIC_PEER / worker 节点 IP）",
                peer
            );
        }
        peer = resolved;
    }

    let mut head = link_info_local(&peer).await?.ok_or_else(|| {
        AppError::msg(format!(
            "链路探测失败：本机到 {} 无路由（请检查 CX7 线 / 光口 IP / FABRIC_PEER）",
            peer
        ))
    })?;
    if head.addr.is_empty() || head.dev.is_empty() {
        bail!(
            "链路探测失败：本机到 {} 无可用路由源地址（dev={} src={}）；请检查 CX7 线 / 光口 IP / FABRIC_PEER",
            peer,
            head.dev,
            head.addr
        );
    }
    // 对端经 LAN 路由（无 RoCE 网卡）且未指定 FABRIC_PEER：改走 worker 的 CX7 地址
    if (head.hca.is_empty() || head.gid_index.is_none()) && fabric_peer.trim().is_empty() {
        if let Some(cx7) = cx7_peer_remote(node, key).await {
            info_log(&format!(
                "{} 经 {} 到达（非 CX7 口）：改用 worker 的 CX7 地址 {} 作为链路对端",
                peer, head.dev, cx7
            ));
            peer = cx7;
            head = link_info_local(&peer).await?.ok_or_else(|| {
                AppError::msg(format!(
                    "链路探测失败：本机到 {} 无路由（请检查 CX7 线 / 光口 IP / FABRIC_PEER）",
                    peer
                ))
            })?;
        }
    }
    if head.dev.is_empty() || head.hca.is_empty() || head.gid_index.is_none() {
        bail!(
            "链路探测失败：本机到 {} 无可用 RoCE 网卡或 RoCEv2 GID（dev={} hca={} gid={}）；请检查 CX7 线 / 光口 IP / FABRIC_PEER",
            peer,
            if head.dev.is_empty() { "-" } else { &head.dev },
            if head.hca.is_empty() { "-" } else { &head.hca },
            head.gid_index.map(|g| g.to_string()).unwrap_or_else(|| "-".to_string())
        );
    }
    let gid = head.gid_index.unwrap();

    let worker = link_info_remote(node, key, &head.addr).await?.ok_or_else(|| {
        AppError::msg(format!(
            "链路探测失败：worker 节点 {} 到本机 {} 无路由（请检查 CX7 线 / 光口 IP）",
            node.ip, head.addr
        ))
    })?;
    if worker.addr.is_empty() || worker.dev.is_empty() || worker.hca.is_empty() {
        bail!(
            "链路探测失败：worker 到 {} 无可用 RoCE 网卡或 RoCEv2 GID（dev={} hca={} gid={}）；请检查 CX7 线 / 光口 IP",
            head.addr,
            if worker.dev.is_empty() { "-" } else { &worker.dev },
            if worker.hca.is_empty() { "-" } else { &worker.hca },
            worker.gid_index.map(|g| g.to_string()).unwrap_or_else(|| "-".to_string())
        );
    }
    let worker_gid = worker.gid_index.ok_or_else(|| {
        AppError::msg(format!(
            "链路探测失败：worker 未找到 RoCEv2 IPv4-mapped GID（dev={} hca={}）",
            worker.dev, worker.hca
        ))
    })?;
    if worker_gid != gid {
        bail!(
            "链路探测失败：worker 的 RoCEv2 GID index（{}）与本机（{}）不一致",
            worker_gid,
            gid
        );
    }

    let mut head_rails;
    let mut worker_rails;
    if dual_rail {
        head_rails = normalize_rails(rails_local(&head.dev, gid).await, &head.hca);
        worker_rails = normalize_rails(rails_remote(node, key, &worker.dev, gid).await, &worker.hca);
    } else {
        head_rails = vec![head.hca.clone()];
        worker_rails = vec![worker.hca.clone()];
    }

    let mut details: Vec<String> = Vec::new();
    if dual_rail && head_rails.len() > 1 && head_rails.len() == worker_rails.len() {
        let mut keep_h = vec![head_rails[0].clone()];
        let mut keep_w = vec![worker_rails[0].clone()];
        for k in 1..head_rails.len() {
            let h = &head_rails[k];
            let w = &worker_rails[k];
            let hi = rail_info_local(h).await;
            let wi = rail_info_remote(node, key, w).await;
            let mut ok = false;
            let mut mtu_min = 0u32;
            if let (Some((hdev, hip, hmtu)), Some((wdev, wip, wmtu))) = (&hi, &wi) {
                mtu_min = (*hmtu).min(*wmtu);
                if is_ipv4_str(hip) && is_ipv4_str(wip) {
                    let p1 = rail_ping_local(hdev, wip, mtu_min).await;
                    let p2 = if p1 {
                        rail_ping_remote(node, key, wdev, hip, mtu_min).await
                    } else {
                        false
                    };
                    ok = p1 && p2;
                }
            }
            if ok {
                keep_h.push(h.clone());
                keep_w.push(w.clone());
                info_log(&format!(
                    "Rail {} <-> {}: <-> 可达（MTU {}）：启用",
                    h, w, mtu_min
                ));
            } else {
                let (hip, hmtu_txt) = match &hi {
                    Some((_, ip, m)) => (ip.clone(), m.to_string()),
                    None => ("-".to_string(), "-".to_string()),
                };
                let (wip, wmtu_txt) = match &wi {
                    Some((_, ip, m)) => (ip.clone(), m.to_string()),
                    None => ("-".to_string(), "-".to_string()),
                };
                let msg = format!(
                    "second rail {} ({}, MTU {}) <-> {} ({}, MTU {}) does not reach the peer: NOT used, running on fewer rails",
                    h, hip, hmtu_txt, w, wip, wmtu_txt
                );
                details.push(msg.clone());
                warn(&msg);
            }
        }
        if keep_h.len() == keep_w.len() {
            head_rails = keep_h;
            worker_rails = keep_w;
        } else {
            head_rails = vec![head_rails[0].clone()];
            worker_rails = vec![worker_rails[0].clone()];
            let msg = format!(
                "second rail probe mismatch (head={} worker={}): falling back to single rail",
                head_rails.len(),
                worker_rails.len()
            );
            details.push(msg.clone());
            warn(&msg);
        }
    } else if dual_rail && head_rails.len() != worker_rails.len() {
        head_rails = vec![head_rails[0].clone()];
        worker_rails = vec![worker_rails[0].clone()];
        let msg = "rails count differs between head and worker: falling back to single rail".to_string();
        details.push(msg.clone());
        warn(&msg);
    } else if !dual_rail {
        details.push("单轨模式（dual_rail=false）".to_string());
    }

    if dual_rail && head_rails.len() < 2 {
        let msg = "未检测到可用的第二轨（PCIe twin）：已降级单轨运行（约 112Gb/s；功能不受影响）".to_string();
        details.push(msg.clone());
        warn(&msg);
    }
    if head_rails.len() >= 2 && details.is_empty() {
        details.push(format!(
            "双轨 RoCEv2：{} <-> {}",
            head_rails.join(","),
            worker_rails.join(",")
        ));
    }
    Ok(LinkStatus {
        ok: true,
        head_addr: head.addr,
        worker_addr: worker.addr,
        head_dev: head.dev,
        worker_dev: worker.dev,
        head_rails,
        worker_rails,
        gid_index: gid,
        detail: details.join("; "),
    })
}

// ===== 状态查询 / 准备 / 启动 =====

fn non_empty_key(mn: &MultiNodeArgs) -> Option<String> {
    let k = mn.ssh_key_path.trim();
    if k.is_empty() {
        None
    } else {
        Some(k.to_string())
    }
}

fn resolve_model_image(model: &RemoteModel) -> String {
    let e = model.engine_image.trim();
    if !e.is_empty() {
        e.to_string()
    } else {
        model.vllm_image.trim().to_string()
    }
}

fn worker_node(mn: &MultiNodeArgs) -> Result<&NodeInfo, AppError> {
    if mn.nodes.len() != 2
        || !mn.nodes[0].is_self
        || mn.nodes[1].is_self
        || mn.nodes[1].ip.trim().is_empty()
    {
        bail!("请在设置页配置 2 台 DGX Spark（可用 DGX 直连一键部署）");
    }
    Ok(&mn.nodes[1])
}

fn file_non_empty(p: &Path) -> bool {
    std::fs::metadata(p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

fn dir_stats(dir: &Path) -> (u64, u64) {
    let mut files = 0u64;
    let mut bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                let (f, b) = dir_stats(&p);
                files += f;
                bytes += b;
            } else if p.is_file() {
                files += 1;
                bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    (files, bytes)
}

fn weight_required_files(model_dir: &Path) -> Vec<String> {
    let mut files: Vec<String> = vec![
        "config.json".to_string(),
        "tokenizer.json".to_string(),
        "model.safetensors.index.json".to_string(),
    ];
    if let Ok(text) = std::fs::read_to_string(model_dir.join("model.safetensors.index.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(map) = v.get("weight_map").and_then(|m| m.as_object()) {
                let mut shards: Vec<String> = map
                    .values()
                    .filter_map(|x| x.as_str())
                    .map(|s| s.to_string())
                    .collect();
                shards.sort();
                shards.dedup();
                for s in shards {
                    if !files.contains(&s) {
                        files.push(s);
                    }
                }
            }
        }
    }
    files
}

fn weight_missing(model_dir: &Path) -> Vec<String> {
    let mut missing = Vec::new();
    for f in weight_required_files(model_dir) {
        if !model_dir.join(&f).is_file() {
            missing.push(f);
        }
    }
    missing
}

fn validate_weight_config(config_text: &str) -> Result<(), String> {
    let v: serde_json::Value =
        serde_json::from_str(config_text).map_err(|e| format!("config.json 解析失败: {}", e))?;
    let q = v
        .get("quantization_config")
        .ok_or_else(|| "config.json 缺少 quantization_config".to_string())?;
    let qm = q.get("quant_method").and_then(|x| x.as_str()).unwrap_or("");
    let cb = q.get("codebook").and_then(|x| x.as_str()).unwrap_or("");
    if qm != "exl3" {
        return Err(format!(
            "quantization_config.quant_method = {:?}（期望 exl3）",
            qm
        ));
    }
    if cb != "mul1" {
        return Err(format!(
            "quantization_config.codebook = {:?}（期望 mul1）",
            cb
        ));
    }
    Ok(())
}

pub(crate) fn local_weights_complete(model_dir: &Path) -> bool {
    if !weight_missing(model_dir).is_empty() {
        return false;
    }
    match std::fs::read_to_string(model_dir.join("config.json")) {
        Ok(t) => validate_weight_config(&t).is_ok(),
        Err(_) => false,
    }
}

fn rope_expected_bytes(context: u64) -> u64 {
    16 + 2 * (context + 2048) * 64 * 4
}

fn engram_src_ready(dir: &Path) -> bool {
    if !file_non_empty(&dir.join("config.json"))
        || !file_non_empty(&dir.join("model.safetensors.index.json"))
    {
        return false;
    }
    ENGRAM_SHARDS.iter().all(|(name, want)| {
        std::fs::metadata(dir.join(name))
            .map(|m| m.len() == *want)
            .unwrap_or(false)
    })
}

/// Engram 源缓存巡检结果（`check_and_heal_engram_src`）。
#[derive(Debug, Default, PartialEq, Eq)]
struct EngramSrcCheck {
    ready: bool,
    /// 需写入 model-log 的 WARN 说明（大小不符、自动清理或保留续传）。
    notes: Vec<String>,
}

/// 巡检 `<data>/tensorfold/cache/engram-src-<rev8>/` 并自愈损坏残留，使准备流程幂等可恢复：
/// - 大小正确的分片与元数据保留（顺带清理残留 `.part` / 旧 `.aria2`）；
/// - 大小不符（或 0 字节）的已落盘分片 → 删除（半成品无法安全续传）；
/// - 存在 `<分片>.part` 且不超过预期大小 → 保留，交给下载器 Range 断点续传；
/// - 超出预期大小的 `.part` / 旧 hfd `.aria2` 控制文件 → 删除。
/// 返回 `ready=false` 时调用方需重新下载。
fn check_and_heal_engram_src(dir: &Path) -> EngramSrcCheck {
    check_and_heal_engram_src_with(dir, &ENGRAM_SHARDS)
}

fn check_and_heal_engram_src_with(dir: &Path, specs: &[(&str, u64)]) -> EngramSrcCheck {
    let index_ok = file_non_empty(&dir.join("config.json"))
        && file_non_empty(&dir.join("model.safetensors.index.json"));
    let mut shards_ok = true;
    let mut notes = Vec::new();
    for &(name, want) in specs {
        let p = dir.join(name);
        let part = dir.join(format!("{}.part", name));
        let aria2 = dir.join(format!("{}.aria2", name));
        let got = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        if got == want {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(&aria2);
            continue;
        }
        shards_ok = false;
        if got > 0 {
            let _ = std::fs::remove_file(&p);
            notes.push(format!(
                "Engram 分片 {} 大小不符（期望 {} 字节，实际 {} 字节），已自动清理残留，将重新下载",
                name, want, got
            ));
        } else if p.exists() {
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_file(&aria2);
        if let Ok(m) = std::fs::metadata(&part) {
            if m.len() > want {
                let _ = std::fs::remove_file(&part);
                notes.push(format!(
                    "Engram 续传文件 {} 超出预期大小（{} > {} 字节），已清理",
                    part.display(),
                    m.len(),
                    want
                ));
            } else if m.len() > 0 {
                notes.push(format!(
                    "Engram 分片 {} 检测到未完成的续传文件（{} / {} 字节），保留断点续传",
                    name,
                    m.len(),
                    want
                ));
            }
        }
    }
    EngramSrcCheck {
        ready: index_ok && shards_ok,
        notes,
    }
}

fn engram_packed_dir_ok(dir: &Path, rank: u32) -> bool {
    file_non_empty(&dir.join(format!("engram-l1-r{}of2.bin", rank)))
        && file_non_empty(&dir.join(format!("engram-l14-r{}of2.bin", rank)))
}

fn assets_local_ok(dir: &Path, context: u64) -> bool {
    let stamp_ok = std::fs::read_to_string(dir.join("ref-bundle.stamp"))
        .map(|s| s.trim() == ref_bundle_manifest_hash())
        .unwrap_or(false);
    stamp_ok
        && file_non_empty(&dir.join("engram-token-map.bin"))
        && std::fs::metadata(dir.join("rope.bin"))
            .map(|m| m.len() == rope_expected_bytes(context))
            .unwrap_or(false)
        && file_non_empty(&dir.join("sigs.json"))
        && file_non_empty(&dir.join("aot").join("aot.json"))
}

fn parse_mem_available_gib(meminfo: &str) -> Option<f64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1048576.0);
        }
    }
    None
}

fn head_mem_available_gib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_gib(&text)
}

async fn worker_mem_available_gib(node: &NodeInfo, key: Option<&str>) -> Result<f64, AppError> {
    let cmd = "awk '/^MemAvailable:/ {printf \"%.1f\", $2/1048576}' /proc/meminfo";
    let (ok, out, err) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        cmd,
        Duration::from_secs(5),
    )
    .await?;
    if !ok {
        bail!("读取 worker MemAvailable 失败: {}", err);
    }
    out.trim()
        .parse::<f64>()
        .map_err(|_| AppError::msg(format!("解析 worker MemAvailable 失败: '{}'", out)))
}

fn parse_df_avail_gib(out: &str) -> Option<f64> {
    out.lines()
        .last()
        .and_then(|l| l.trim().split_whitespace().last())
        .and_then(|v| v.parse::<f64>().ok())
}

pub(crate) fn disk_free_gib(path: &Path) -> f64 {
    let cmd = format!(
        "df -Pk {} 2>/dev/null | awk 'NR==2 {{printf \"%.1f\", $4/1048576}}'",
        sh_quote(&path.to_string_lossy())
    );
    // 本地同步命令（仅 Linux 运行期调用）
    match std::process::Command::new("sh").args(["-c", &cmd]).output() {
        Ok(o) => parse_df_avail_gib(&String::from_utf8_lossy(&o.stdout)).unwrap_or(0.0),
        Err(_) => 0.0,
    }
}

async fn worker_disk_free_gib(node: &NodeInfo, key: Option<&str>) -> Result<f64, AppError> {
    let (ok, out, err) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        "df -Pk \"$HOME\" 2>/dev/null | awk 'NR==2 {printf \"%.1f\", $4/1048576}'",
        Duration::from_secs(10),
    )
    .await?;
    if !ok {
        bail!("读取 worker 磁盘可用空间失败: {}", err);
    }
    parse_df_avail_gib(&out)
        .ok_or_else(|| AppError::msg(format!("解析 worker 磁盘可用空间失败: '{}'", out)))
}

async fn ssh_probe_ok(node: &NodeInfo, key: Option<&str>) -> bool {
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        "echo OK",
        Duration::from_secs(8),
    )
    .await
    {
        Ok((ok, out, _)) => ok && out.contains("OK"),
        Err(_) => false,
    }
}

async fn image_ident_local(image: &str) -> String {
    match docker_local(
        &["image", "inspect", "-f", IMAGE_IDENT_FMT, image],
        Duration::from_secs(20),
    )
    .await
    {
        Ok((true, out, _)) if !out.trim().is_empty() => sha256_hex(out.trim().as_bytes()),
        _ => "missing".to_string(),
    }
}

async fn image_ident_worker(
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    image: &str,
) -> String {
    let cmd = format!(
        "{} image inspect -f {} {} 2>/dev/null",
        dk,
        sh_quote(IMAGE_IDENT_FMT),
        sh_quote(image)
    );
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(20),
    )
    .await
    {
        Ok((true, out, _)) if !out.trim().is_empty() => sha256_hex(out.trim().as_bytes()),
        _ => "missing".to_string(),
    }
}

async fn worker_weights_ready(
    node: &NodeInfo,
    key: Option<&str>,
    remote_dir: &str,
    local_dir: &Path,
) -> bool {
    let (lf, lb) = dir_stats(local_dir);
    if lf == 0 {
        return false;
    }
    let dq = sh_quote(remote_dir);
    let script = format!(
        "d={dq}; if [ -f \"$d/.done\" ]; then find \"$d\" -type f -printf '%s\\n' 2>/dev/null | awk '{{s+=$1}} END {{printf \"DONE 1 %d %.0f\\n\", NR, s}}'; else echo \"DONE 0 0 0\"; fi",
        dq = dq
    );
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &script,
        Duration::from_secs(20),
    )
    .await
    {
        Ok((true, out, _)) => {
            let line = out.lines().last().unwrap_or("").trim();
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 4 || parts[0] != "DONE" || parts[1] != "1" {
                return false;
            }
            let cnt = parts[2].parse::<u64>().unwrap_or(u64::MAX);
            let bytes = parts[3].parse::<u64>().unwrap_or(u64::MAX);
            cnt == lf && bytes == lb
        }
        _ => false,
    }
}

async fn remote_engram_packed_ok(
    node: &NodeInfo,
    key: Option<&str>,
    remote_dir: &str,
    rank: u32,
) -> bool {
    let script = format!(
        "test -s {}/engram-l1-r{}of2.bin && test -s {}/engram-l14-r{}of2.bin && echo OK || echo NO",
        sh_quote(remote_dir),
        rank,
        sh_quote(remote_dir),
        rank
    );
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &script,
        Duration::from_secs(15),
    )
    .await
    {
        Ok((_, out, _)) => out.contains("OK"),
        Err(_) => false,
    }
}

async fn assets_remote_match(
    node: &NodeInfo,
    key: Option<&str>,
    remote_dir: &str,
    local_dir: &Path,
) -> bool {
    // 必需产物在本地非空（避免空目录/半成品也被判匹配）
    for rel in ["engram-token-map.bin", "rope.bin", "sigs.json", "aot/aot.json"] {
        if !file_non_empty(&local_dir.join(rel)) {
            return false;
        }
    }
    let (lf, lb) = dir_stats(local_dir);
    if lf == 0 {
        return false;
    }
    // 远端统计整个目录（文件数 + 总字节），配合 rsync --delete 确认无缺漏
    let dq = sh_quote(remote_dir);
    let script = format!(
        "d={dq}; find \"$d\" -type f -printf '%s\\n' 2>/dev/null | awk '{{s+=$1}} END {{printf \"%d %.0f\\n\", NR, s}}'",
        dq = dq
    );
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &script,
        Duration::from_secs(20),
    )
    .await
    {
        Ok((true, out, _)) => {
            let line = out.lines().last().unwrap_or("").trim();
            let mut it = line.split_whitespace();
            let rf = it.next().and_then(|s| s.parse::<u64>().ok());
            let rb = it.next().and_then(|s| s.parse::<u64>().ok());
            matches!((rf, rb), (Some(rf), Some(rb)) if rf == lf && rb == lb)
        }
        _ => false,
    }
}

async fn compute_current_fingerprint(
    layout: &TensorfoldLayout,
    params: &TensorfoldParams,
    mn: &MultiNodeArgs,
    model_id: &str,
    image: &str,
) -> String {
    let image_ident = image_ident_local(image).await;
    let model_fp = model_fingerprint(&layout.model_dir);
    let (worker_model_dir, worker_ip) = match mn.nodes.get(1) {
        Some(n) => (r_model_dir(n, model_id), n.ip.trim().to_string()),
        None => (String::new(), String::new()),
    };
    prepared_fingerprint(&FingerprintInput {
        image_ident,
        model_dir: layout.model_dir.to_string_lossy().to_string(),
        model_fingerprint: model_fp,
        worker_model_dir,
        assets_dir: layout.assets_dir.to_string_lossy().to_string(),
        context: params.context,
        pool_tokens: params.pool_tokens,
        kv_split: params.kv_split,
        parallel: params.parallel,
        drafts: params.drafts,
        worker_ip,
    })
}

struct TensorfoldBusyGuard {
    app: Arc<Ctx>,
}

impl TensorfoldBusyGuard {
    fn acquire(app: &Arc<Ctx>, model_id: &str) -> Result<Self, AppError> {
        let mut g = app
            .st()
            .tensorfold_busy
            .lock()
            .map_err(|e| AppError::msg(e.to_string()))?;
        if g.is_some() {
            bail!("双机准备进行中，请稍候");
        }
        *g = Some(model_id.to_string());
        Ok(Self { app: app.clone() })
    }
}

impl Drop for TensorfoldBusyGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.app.st().tensorfold_busy.lock() {
            *g = None;
        }
    }
}

/// `tensorfold_setup_status`（§4.4.1）：探测全部准备状态；缺节点 / SSH 失败不报错，以字段表达。
pub async fn tensorfold_setup_status(
    ctx: Arc<Ctx>,
    model_id: String,
) -> Result<TensorfoldSetupStatus, AppError> {
    if !cfg!(target_os = "linux") {
        bail!("仅支持 Linux DGX Spark");
    }
    let models = crate::pages::model_list::fetch_model_list().await?;
    let model = models
        .iter()
        .find(|m| m.model_id == model_id)
        .ok_or_else(|| AppError::msg(format!("模型清单中找不到条目: {}", model_id)))?;
    let mut params = parse_params(&model.vllm_env)?;
    let settings = crate::pages::settings::load_settings(ctx.clone()).await?;
    params.apply_launch_params(&settings.launch_params)?;
    let mn = settings.multi_node_args;
    let key_owned = non_empty_key(&mn);
    let key = key_owned.as_deref();
    let data_dir = crate::common::config::data_dir()?;
    let layout = TensorfoldLayout::new(&data_dir, &model_id, params.context);
    let image = resolve_model_image(model);

    let node_opt: Option<&NodeInfo> = mn.nodes.get(1).filter(|n| !n.is_self);
    let nodes_configured = node_opt.is_some() && mn.nodes.len() >= 2;
    let worker_ok = match node_opt {
        Some(n) if nodes_configured => ssh_probe_ok(n, key).await,
        _ => false,
    };

    let local_ident = image_ident_local(&image).await;
    let local_image = local_ident != "missing";
    // worker 镜像就绪 = 存在且 ident 与本机一致（不一致由 prepare 步骤 1 重新同步）
    let worker_image = match (node_opt, worker_ok) {
        (Some(n), true) if local_image => {
            let dk = remote_sudo_docker_prefix(n, key, Duration::from_secs(8)).await;
            image_ident_worker(n, key, &dk, &image).await == local_ident
        }
        _ => false,
    };

    let missing = weight_missing(&layout.model_dir);
    let local_ready = local_weights_complete(&layout.model_dir);
    let worker_ready = if local_ready && worker_ok {
        match node_opt {
            Some(n) => {
                worker_weights_ready(n, key, &r_model_dir(n, &model_id), &layout.model_dir).await
            }
            None => false,
        }
    } else {
        false
    };

    let src_ready = engram_src_ready(&layout.engram_src_dir);
    let packed_r0 = engram_packed_dir_ok(&layout.engram_r0_dir, 0);
    let packed_r1 = if worker_ok {
        match node_opt {
            Some(n) => remote_engram_packed_ok(n, key, &r_engram_r1_dir(n), 1).await,
            None => false,
        }
    } else {
        false
    };

    let local_assets = assets_local_ok(&layout.assets_dir, params.context);
    let assets_ready = local_assets
        && if worker_ok {
            match node_opt {
                Some(n) => {
                    assets_remote_match(
                        n,
                        key,
                        &r_assets_dir(n, &model_id, params.context),
                        &layout.assets_dir,
                    )
                    .await
                }
                None => false,
            }
        } else {
            false
        };

    let fp = compute_current_fingerprint(&layout, &params, &mn, &model_id, &image).await;
    let saved = std::fs::read_to_string(&layout.prepared_state)
        .ok()
        .map(|s| s.trim().to_string());
    let fingerprint_match = saved.as_deref().map(|s| s == fp).unwrap_or(false);
    let prepared_ready = saved.is_some() && fingerprint_match;

    let mut link = LinkStatus::default();
    if nodes_configured && worker_ok {
        match detect_link(
            &ctx,
            &model_id,
            &mn,
            key,
            &params.fabric_peer,
            mn.dual_rail,
            false,
        )
        .await
        {
            Ok(l) => link = l,
            Err(e) => {
                link.ok = false;
                link.detail = e.to_string();
            }
        }
    } else {
        link.detail = if !nodes_configured {
            "未配置 2 台节点（multi_node_args.nodes 需为 2 条）".to_string()
        } else {
            "worker SSH 不可达".to_string()
        };
    }

    let head_avail = head_mem_available_gib().unwrap_or(0.0);
    let worker_avail = match (node_opt, worker_ok) {
        (Some(n), true) => worker_mem_available_gib(n, key).await.unwrap_or(0.0),
        _ => 0.0,
    };
    let head_free = disk_free_gib(&data_dir);
    let worker_free = match (node_opt, worker_ok) {
        (Some(n), true) => worker_disk_free_gib(n, key).await.unwrap_or(0.0),
        _ => 0.0,
    };
    let running = ctx
        .running_model_id
        .lock()
        .map(|g| g.as_deref() == Some(model_id.as_str()))
        .unwrap_or(false);

    Ok(TensorfoldSetupStatus {
        image: ImageStatus {
            name: image,
            local: local_image,
            worker: worker_image,
        },
        weights: WeightsStatus {
            local_ready,
            worker_ready,
            missing: missing.into_iter().take(8).collect(),
        },
        engram: EngramStatus {
            src_ready,
            packed_r0,
            packed_r1,
            revision: ENGRAM_REV.to_string(),
        },
        assets: AssetsStatus {
            ready: assets_ready,
            context: params.context,
            dir: layout.assets_dir.to_string_lossy().to_string(),
        },
        prepared: PreparedStatus {
            ready: prepared_ready,
            fingerprint_match,
        },
        nodes: NodesStatus {
            configured: nodes_configured,
            worker_ok,
        },
        link,
        memory: MemoryStatus {
            head_avail_gib: head_avail,
            worker_avail_gib: worker_avail,
        },
        disk: DiskStatus {
            head_free_gib: head_free,
            worker_free_gib: worker_free,
        },
        running,
    })
}

async fn local_uid_gid() -> Result<String, AppError> {
    let (ok1, u, _) = run_sh_local("id -u", Duration::from_secs(5)).await?;
    let (ok2, g, _) = run_sh_local("id -g", Duration::from_secs(5)).await?;
    if ok1 && ok2 && !u.trim().is_empty() && !g.trim().is_empty() {
        Ok(format!("{}:{}", u.trim(), g.trim()))
    } else {
        bail!("无法获取当前用户 uid/gid（id 命令失败）");
    }
}


fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

async fn run_docker_step(
    ctx: &Arc<Ctx>,
    model_id: &str,
    step: u8,
    label: &str,
    args: Vec<String>,
    timeout: Duration,
    growth: Option<(&Path, u64)>,
) -> Result<(), AppError> {
    let mut c = crate::common::utils::platform::docker_cmd_tokio();
    c.args(&args);
    emit_prepare_run(ctx, model_id, step, label, growth.map(|_| 0u8), None);
    // 长耗时无输出步骤（Engram 打包 / 资产生成 / AOT 编译）：每 2s 上报一次心跳，
    // 打包额外轮询输出目录体积估算百分比与预计剩余（target=预期产物字节）。
    let hb_ctx = ctx.clone();
    let hb_mid = model_id.to_string();
    let hb_label = label.to_string();
    let hb_growth = growth.map(|(p, target)| (p.to_path_buf(), target));
    let hb = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(2));
        ticker.tick().await;
        let mut last_bytes = hb_growth
            .as_ref()
            .map(|(d, _)| dir_top_files_size(d))
            .unwrap_or(0);
        let mut last_at = std::time::Instant::now();
        let mut speed = 0f64;
        loop {
            ticker.tick().await;
            if let Some((dir, target)) = hb_growth.as_ref() {
                let done = dir_top_files_size(dir);
                let now = std::time::Instant::now();
                let dt = now.duration_since(last_at).as_secs_f64();
                if dt > 0.1 {
                    let inst = done.saturating_sub(last_bytes) as f64 / dt;
                    speed = if speed <= 0.0 {
                        inst
                    } else {
                        speed * 0.6 + inst * 0.4
                    };
                    last_bytes = done;
                    last_at = now;
                }
                let pct = if *target > 0 {
                    ((done as f64 * 100.0 / *target as f64).min(99.0)) as u8
                } else {
                    0
                };
                let eta = if speed > 1024.0 && *target > done {
                    Some(((*target - done) as f64 / speed).round().max(1.0) as u64)
                } else {
                    None
                };
                let detail = format!(
                    "{}（已写入 {:.1} / {:.1} GiB）",
                    hb_label,
                    done as f64 / 1_073_741_824.0,
                    *target as f64 / 1_073_741_824.0
                );
                emit_prepare_run(&hb_ctx, &hb_mid, step, &detail, Some(pct), eta);
            } else {
                emit_prepare_run(&hb_ctx, &hb_mid, step, &hb_label, None, None);
            }
        }
    });
    let res = run_cmd_timeout(&mut c, timeout).await;
    hb.abort();
    match res {
        Ok((true, out, _)) => {
            let brief = if out.trim().is_empty() {
                String::new()
            } else if out.lines().count() <= 3 {
                format!("：{}", out.trim().replace('\n', " | "))
            } else {
                String::new()
            };
            tf_log(ctx, model_id, "INFO", &format!("{} 完成{}", label, brief));
            Ok(())
        }
        Ok((false, out, err)) => {
            let combined = if out.trim().is_empty() { err } else if err.trim().is_empty() { out } else { format!("{}\n{}", out, err) };
            Err(AppError::msg(format!(
                "{} 失败: {}",
                label,
                truncate_lines(&combined, 30)
            )))
        }
        Err(e) => Err(AppError::msg(format!("{} 执行失败: {}", label, e))),
    }
}

/// 流式 `docker save <image> | ssh docker load`，进度经 image-push-progress 上报。
async fn push_image_to_worker(
    ctx: &Arc<Ctx>,
    model_id: &str,
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    image: &str,
) -> Result<(), AppError> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let size = match docker_local(&["image", "inspect", "-f", "{{.Size}}", image], Duration::from_secs(15)).await {
        Ok((true, out, _)) => out.trim().parse::<u64>().unwrap_or(0),
        _ => 0,
    };
    emit_prepare_run(
        ctx,
        model_id,
        1,
        &format!("同步镜像到 worker {}", node.ip),
        Some(0),
        None,
    );
    emit_image_push(ctx, &node.ip, "save", 3, &format!("同步镜像 {} ...", image));
    let mut save_cmd = crate::common::utils::platform::docker_cmd_tokio();
    save_cmd
        .args(["save", image])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut save_child = save_cmd
        .spawn()
        .map_err(|e| AppError::msg(format!("启动 docker save 失败: {}", e)))?;
    let load_cmd_str = format!("{} load", dk);
    let mut ssh_cmd = ssh_command_tokio(&node.ip, &node.ssh_user, node.ssh_port, key, &load_cmd_str);
    ssh_cmd
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut load_child = ssh_cmd
        .spawn()
        .map_err(|e| AppError::msg(format!("启动 ssh docker load 失败: {}", e)))?;

    let save_err_h = save_child.stderr.take().map(|mut s| {
        tokio::spawn(async move {
            let mut t = String::new();
            let _ = s.read_to_string(&mut t).await;
            t
        })
    });
    let load_err_h = load_child.stderr.take().map(|mut s| {
        tokio::spawn(async move {
            let mut t = String::new();
            let _ = s.read_to_string(&mut t).await;
            t
        })
    });
    let load_out_h = load_child.stdout.take().map(|mut s| {
        tokio::spawn(async move {
            let mut t = String::new();
            let _ = s.read_to_string(&mut t).await;
            t
        })
    });

    let mut si = load_child
        .stdin
        .take()
        .ok_or_else(|| AppError::msg("ssh stdin 不可用".to_string()))?;
    let mut so = save_child
        .stdout
        .take()
        .ok_or_else(|| AppError::msg("docker save stdout 不可用".to_string()))?;
    let mut buf = [0u8; 65536];
    let mut transferred: u64 = 0;
    let push_started = std::time::Instant::now();
    let mut last_emit = std::time::Instant::now();
    let mut transfer_err: Option<AppError> = None;
    loop {
        match so.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                if let Err(e) = si.write_all(&buf[..n]).await {
                    transfer_err = Some(AppError::msg(format!("写入远端 docker load 失败（连接中断？）: {}", e)));
                    break;
                }
                transferred += n as u64;
                let now = std::time::Instant::now();
                if now.duration_since(last_emit).as_millis() >= 1000 {
                    last_emit = now;
                    let pct = if size > 0 {
                        ((transferred.saturating_mul(100) / size) as u8).min(99)
                    } else {
                        0
                    };
                    let detail = format!("已传输 {:.1} MB", transferred as f64 / 1048576.0);
                    emit_image_push(ctx, &node.ip, "transfer", pct, &detail);
                    let elapsed = push_started.elapsed().as_secs_f64();
                    let speed = if elapsed > 0.5 && transferred > 0 {
                        transferred as f64 / elapsed
                    } else {
                        0.0
                    };
                    let eta = if size > transferred && speed > 1024.0 {
                        Some(((size - transferred) as f64 / speed).round().max(1.0) as u64)
                    } else {
                        None
                    };
                    emit_prepare_run(
                        ctx,
                        model_id,
                        1,
                        &format!(
                            "同步镜像到 worker {}（{:.1} / {:.1} GB）",
                            node.ip,
                            transferred as f64 / 1_000_000_000.0,
                            size as f64 / 1_000_000_000.0
                        ),
                        Some(pct),
                        eta,
                    );
                }
            }
            Err(e) => {
                transfer_err = Some(AppError::msg(format!("读取 docker save 输出失败: {}", e)));
                break;
            }
        }
    }
    let _ = si.shutdown().await;
    drop(si);
    drop(so);
    if let Some(e) = transfer_err {
        let _ = save_child.kill().await;
        let _ = load_child.kill().await;
        return Err(e);
    }
    let save_status = tokio::time::timeout(Duration::from_secs(7200), save_child.wait()).await;
    let load_status = tokio::time::timeout(Duration::from_secs(7200), load_child.wait()).await;
    let save_ok = matches!(save_status, Ok(Ok(s)) if s.success());
    let load_ok = matches!(load_status, Ok(Ok(s)) if s.success());
    let save_err = match save_err_h {
        Some(h) => h.await.unwrap_or_default(),
        None => String::new(),
    };
    let load_err = match load_err_h { Some(h) => h.await.unwrap_or_default(), None => String::new() };
    let _ = load_out_h;
    if !save_ok || !load_ok {
        return Err(AppError::msg(format!(
            "镜像同步失败（docker save ok={} / ssh docker load ok={}）：{}",
            save_ok,
            load_ok,
            truncate_lines(&format!("{}\n{}", save_err, load_err), 20)
        )));
    }
    emit_image_push(ctx, &node.ip, "done", 100, "镜像同步完成");
    Ok(())
}

/// 解析 rsync `--info=progress2` 行里的百分比
pub fn parse_rsync_percent(line: &str) -> Option<u8> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let mut j = i;
            while j > 0 && bytes[j - 1].is_ascii_digit() {
                j -= 1;
            }
            if j < i {
                if let Ok(v) = line[j..i].parse::<u32>() {
                    return Some(v.min(100) as u8);
                }
            }
        }
        i += 1;
    }
    None
}

async fn rsync_dir_with_progress(
    ctx: &Arc<Ctx>,
    model_id: &str,
    step: u8,
    node: &NodeInfo,
    key: Option<&str>,
    local_dir: &Path,
    remote_dir: &str,
    label: &str,
) -> Result<(), AppError> {
    use tokio::io::AsyncReadExt;
    let (mok, _, merr) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &format!("mkdir -p {}", sh_quote(remote_dir)),
        Duration::from_secs(20),
    )
    .await?;
    if !mok {
        bail!("创建远端目录 {} 失败: {}", remote_dir, merr);
    }
    let key_part = key
        .map(|k| format!(" -i '{}'", k.trim().replace('\'', "'\\''")))
        .unwrap_or_default();
    let ssh_e = format!(
        "ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -p {}{}",
        node.ssh_port, key_part
    );
    let local_arg = format!("{}/", local_dir.to_string_lossy());
    let remote_arg = format!("{}@{}:{}/", node.ssh_user, node.ip, remote_dir);
    let mut cmd = tokio::process::Command::new("rsync");
    cmd.args(["-a", "--delete", "--info=progress2", "-e", &ssh_e, &local_arg, &remote_arg])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| AppError::msg(format!("启动 rsync 失败（本机是否安装 rsync？）: {}", e)))?;
    let stderr_h = child.stderr.take().map(|mut se| {
        tokio::spawn(async move {
            let mut s = String::new();
            let _ = se.read_to_string(&mut s).await;
            s
        })
    });
    let started = std::time::Instant::now();
    emit_sync_progress(ctx, &node.ip, "save", 0, &format!("同步 {} ...", label));
    let activity = match step {
        2 => format!("同步主权重到 worker {}", node.ip),
        3 => format!("同步 Engram rank 1 到 worker {}", node.ip),
        _ => format!("同步{}到 worker {}", label, node.ip),
    };
    emit_prepare_run(ctx, model_id, step, &activity, Some(0), None);
    let mut last_percent: i32 = -1;
    let mut last_emit = std::time::Instant::now();
    let mut pending: Vec<u8> = Vec::new();
    if let Some(mut so) = child.stdout.take() {
        let mut buf = [0u8; 8192];
        loop {
            let n = so
                .read(&mut buf)
                .await
                .map_err(|e| AppError::msg(format!("读取 rsync 输出失败: {}", e)))?;
            if n == 0 {
                break;
            }
            pending.extend_from_slice(&buf[..n]);
            while let Some(pos) = pending.iter().position(|&b| b == b'\r' || b == b'\n') {
                let seg: Vec<u8> = pending.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&seg[..seg.len() - 1]).trim().to_string();
                if line.is_empty() {
                    continue;
                }
                if let Some(pct) = parse_rsync_percent(&line) {
                    let now = std::time::Instant::now();
                    if pct as i32 != last_percent
                        && (now.duration_since(last_emit).as_millis() >= 500 || pct >= 100)
                    {
                        last_percent = pct as i32;
                        last_emit = now;
                        emit_sync_progress(
                            ctx,
                            &node.ip,
                            "transfer",
                            pct,
                            &format!("{} · {}%", label, pct),
                        );
                        emit_prepare_run(
                            ctx,
                            model_id,
                            step,
                            &activity,
                            Some(pct),
                            eta_from_percent(started, pct),
                        );
                    }
                }
            }
        }
    }
    let status = child
        .wait()
        .await
        .map_err(|e| AppError::msg(format!("rsync 等待失败: {}", e)))?;
    let stderr_txt = match stderr_h {
        Some(h) => h.await.unwrap_or_default(),
        None => String::new(),
    };
    if !status.success() {
        return Err(AppError::msg(format!(
            "rsync 同步 {} 失败（退出码 {:?}）: {}",
            label,
            status.code(),
            truncate_lines(&stderr_txt, 20)
        )));
    }
    emit_sync_progress(ctx, &node.ip, "done", 100, &format!("{} 同步完成", label));
    emit_prepare_run(ctx, model_id, step, &format!("{}同步完成", label), Some(100), None);
    Ok(())
}

async fn local_container_logs_tail(container: &str) -> String {
    match docker_local(&["logs", "--tail", "50", container], Duration::from_secs(10)).await {
        Ok((_, out, err)) => {
            let combined = if out.trim().is_empty() {
                err
            } else if err.trim().is_empty() {
                out
            } else {
                format!("{}\n{}", out, err)
            };
            let t = truncate_lines(&combined, 50);
            if t.trim().is_empty() {
                String::new()
            } else {
                format!("\n容器日志尾部（{}）：\n{}", container, t)
            }
        }
        Err(_) => String::new(),
    }
}

async fn remote_container_logs_tail(
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    container: &str,
) -> String {
    let cmd = format!("{} logs --tail 50 {} 2>&1", dk, sh_quote(container));
    match ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &cmd,
        Duration::from_secs(15),
    )
    .await
    {
        Ok((_, out, err)) => {
            let combined = if out.trim().is_empty() { err } else { out };
            let t = truncate_lines(&combined, 50);
            if t.trim().is_empty() {
                String::new()
            } else {
                format!("\n容器日志尾部（{}）：\n{}", container, t)
            }
        }
        Err(_) => String::new(),
    }
}

async fn local_container_oom_killed(container: &str) -> bool {
    matches!(
        docker_local(
            &["inspect", "-f", "{{.State.OOMKilled}}", container],
            Duration::from_secs(5),
        )
        .await,
        Ok((true, out, _)) if out.trim() == "true"
    )
}

async fn remote_container_oom_killed(
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    container: &str,
) -> bool {
    let cmd = format!(
        "{} inspect -f '{{{{.State.OOMKilled}}}}' {} 2>/dev/null",
        dk,
        sh_quote(container)
    );
    matches!(
        ssh_run(
            &node.ip,
            &node.ssh_user,
            node.ssh_port,
            key,
            &cmd,
            Duration::from_secs(8),
        )
        .await,
        Ok((true, out, _)) if out.trim() == "true"
    )
}

// ===== 准备流水线（tensorfold_prepare，幂等）=====

async fn prepare_step0_preflight(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    params: &TensorfoldParams,
    layout: &TensorfoldLayout,
) -> Result<Option<LinkStatus>, AppError> {
    let node = worker_node(mn)?.clone();
    emit_prepare_run(
        ctx,
        model_id,
        0,
        &format!("检查 worker {} 的 SSH 连接", node.ip),
        None,
        None,
    );
    let (ok, out, err) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        "echo OK",
        Duration::from_secs(15),
    )
    .await
    .map_err(|e| AppError::msg(format!("worker 节点 {} SSH 连接失败: {}", node.ip, e)))?;
    if !ok || !out.contains("OK") {
        bail!(
            "worker 节点 {} SSH 免密登录失败（请检查 ssh 用户/端口/密钥）: {}",
            node.ip,
            if err.is_empty() { "echo OK 失败" } else { err.as_str() }
        );
    }
    let (dok, _, derr) = docker_local(&["info", "--format", "{{.ServerVersion}}"], Duration::from_secs(20)).await?;
    if !dok {
        bail!("本机 Docker daemon 不可用: {}", derr);
    }
    emit_prepare_run(ctx, model_id, 0, "检查本机与 worker 的 Docker / GPU", None, None);
    let dk = remote_sudo_docker_prefix(&node, key, Duration::from_secs(10)).await;
    let (wok, wout, werr) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &format!("{} info --format '{{{{.ServerVersion}}}}' 2>&1", dk),
        Duration::from_secs(20),
    )
    .await?;
    if !wok || wout.trim().is_empty() {
        bail!(
            "worker 节点 {} Docker daemon 不可用: {}",
            node.ip,
            if werr.is_empty() { wout.trim() } else { werr.trim() }
        );
    }
    let (gok, gout, gerr) = run_sh_local("nvidia-smi -L 2>&1", Duration::from_secs(20)).await?;
    if !gok || !gout.contains("GPU") {
        bail!(
            "本机 nvidia-smi -L 失败（NVIDIA 驱动异常？）: {}",
            if gerr.is_empty() { gout.trim() } else { gerr.trim() }
        );
    }
    let (wgok, wgout, wgerr) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        "nvidia-smi -L 2>&1",
        Duration::from_secs(20),
    )
    .await?;
    if !wgok || !wgout.contains("GPU") {
        bail!(
            "worker 节点 {} nvidia-smi -L 失败: {}",
            node.ip,
            if wgerr.is_empty() { wgout.trim() } else { wgerr.trim() }
        );
    }
    let head_free = disk_free_gib(&layout.data_dir);
    emit_prepare_run(ctx, model_id, 0, "检查磁盘可用空间", None, None);
    tf_log(
        ctx,
        model_id,
        "INFO",
        &format!("预检：head 磁盘可用 {:.1} GiB", head_free),
    );
    if head_free < 600.5 {
        let msg = format!(
            "head 磁盘可用 {:.1} GiB < 建议 600 GiB（不阻断，注意空间不足）",
            head_free
        );
        tf_log(ctx, model_id, "WARN", &msg);
        logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
    }
    match worker_disk_free_gib(&node, key).await {
        Ok(f) => {
            tf_log(
                ctx,
                model_id,
                "INFO",
                &format!("预检：worker 磁盘可用 {:.1} GiB", f),
            );
            if f < 300.0 {
                let msg = format!(
                    "worker 磁盘可用 {:.1} GiB < 建议 300 GiB（不阻断，注意空间不足）",
                    f
                );
                tf_log(ctx, model_id, "WARN", &msg);
                logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
            }
        }
        Err(e) => tf_log(ctx, model_id, "WARN", &format!("worker 磁盘检查失败：{}", e)),
    }
    emit_prepare_run(ctx, model_id, 0, "探测 RoCE 双轨链路", None, None);
    match detect_link(ctx, model_id, mn, key, &params.fabric_peer, mn.dual_rail, true).await {
        Ok(l) => {
            tf_log(
                ctx,
                model_id,
                "INFO",
                &format!(
                    "链路探测：head {}（{}）rails={:?} <-> worker {}（{}）rails={:?}，GID {}{}",
                    l.head_addr,
                    l.head_dev,
                    l.head_rails,
                    l.worker_addr,
                    l.worker_dev,
                    l.worker_rails,
                    l.gid_index,
                    if l.detail.is_empty() {
                        String::new()
                    } else {
                        format!("；{}", l.detail)
                    }
                ),
            );
            Ok(Some(l))
        }
        Err(e) => {
            tf_log(
                ctx,
                model_id,
                "WARN",
                &format!("链路探测失败（不阻断准备，仅启动时强制）：{}", e),
            );
            Ok(None)
        }
    }
}

/// 按内置 model.json 的 `engine_image` 从 registry 拉取镜像：复用 `model_list::pull_docker_image`
/// （CLI/daemon/GPU 预检、多源回退、空闲超时重试一次、untagged tag 修正、`model-pull-progress` 事件）。
async fn pull_tensorfold_image(ctx: &Arc<Ctx>, model_id: &str, image: &str) -> Result<(), AppError> {
    tf_log(
        ctx,
        model_id,
        "INFO",
        &format!("本机缺少镜像 {}，按清单 engine_image 从 registry 拉取", image),
    );
    match crate::pages::model_list::pull_docker_image(ctx, model_id, image).await {
        Ok(real) => {
            tf_log(
                ctx,
                model_id,
                "INFO",
                &format!("镜像 {} 拉取完成", real),
            );
            Ok(())
        }
        Err(e) => Err(AppError::msg(format!("镜像 {} 拉取失败: {}", image, e))),
    }
}

async fn prepare_step1_image(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    image: &str,
    local_ident: &str,
) -> Result<(), AppError> {
    let mut local_ident = local_ident.to_string();
    if local_ident == "missing" {
        emit_prepare_run(
            ctx,
            model_id,
            1,
            &format!("拉取镜像 {}（清单 engine_image）", image),
            None,
            None,
        );
        pull_tensorfold_image(ctx, model_id, image).await?;
        local_ident = image_ident_local(image).await;
        if local_ident == "missing" {
            bail!(
                "镜像 {} 拉取后仍不存在：请检查镜像地址 / 网络 / registry 凭证",
                image
            );
        }
    }
    let node = worker_node(mn)?.clone();
    let dk = remote_sudo_docker_prefix(&node, key, Duration::from_secs(15)).await;
    emit_prepare_run(
        ctx,
        model_id,
        1,
        &format!("检查 worker {} 上的镜像版本", node.ip),
        None,
        None,
    );
    let worker_ident = image_ident_worker(&node, key, &dk, image).await;
    if worker_ident == local_ident {
        return Ok(());
    }
    tf_log(
        ctx,
        model_id,
        "INFO",
        &format!("同步镜像 {} 到 worker {}（docker save | ssh docker load）", image, node.ip),
    );
    push_image_to_worker(ctx, model_id, &node, key, &dk, image).await?;
    let after = image_ident_worker(&node, key, &dk, image).await;
    if after != local_ident {
        bail!(
            "worker 节点镜像 {} 同步后校验不一致（worker={} local={}）；请重试或手动同步",
            image,
            after,
            local_ident
        );
    }
    tf_log(ctx, model_id, "INFO", "worker 镜像同步完成并校验一致");
    Ok(())
}

async fn prepare_step2_weights(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    layout: &TensorfoldLayout,
) -> Result<(), AppError> {
    emit_prepare_run(ctx, model_id, 2, "校验本地主权重文件与量化配置", None, None);
    let missing = weight_missing(&layout.model_dir);
    if !missing.is_empty() {
        bail!(
            "请先下载模型（{} 缺少：{}）",
            model_id,
            missing.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    let text = std::fs::read_to_string(layout.model_dir.join("config.json"))
        .map_err(|e| AppError::msg(format!("读取 config.json 失败: {}", e)))?;
    validate_weight_config(&text).map_err(|e| {
        AppError::msg(format!(
            "本地量化校验失败（需 config.json quantization_config.quant_method=exl3、codebook=mul1）：{}",
            e
        ))
    })?;
    let node = worker_node(mn)?.clone();
    let remote_dir = r_model_dir(&node, model_id);
    emit_prepare_run(
        ctx,
        model_id,
        2,
        &format!("检查 worker {} 上的主权重", node.ip),
        None,
        None,
    );
    if worker_weights_ready(&node, key, &remote_dir, &layout.model_dir).await {
        return Ok(());
    }
    tf_log(
        ctx,
        model_id,
        "INFO",
        &format!("同步主权重到 worker {}:{}（rsync -a --delete）", node.ip, remote_dir),
    );
    rsync_dir_with_progress(ctx, model_id, 2, &node, key, &layout.model_dir, &remote_dir, "主权重").await?;
    if !worker_weights_ready(&node, key, &remote_dir, &layout.model_dir).await {
        bail!(
            "worker 主权重同步后校验失败（缺少 .done 或文件数/大小不一致）：{}",
            remote_dir
        );
    }
    tf_log(ctx, model_id, "INFO", "主权重同步完成并校验一致");
    Ok(())
}

async fn prepare_step3_engram(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    layout: &TensorfoldLayout,
    image: &str,
) -> Result<(), AppError> {
    let node = worker_node(mn)?.clone();
    let uid_gid = local_uid_gid().await?;
    std::fs::create_dir_all(&layout.engram_src_dir)?;
    emit_prepare_run(ctx, model_id, 3, "检查 Engram 源文件缓存", None, None);
    let src_check = check_and_heal_engram_src(&layout.engram_src_dir);
    for note in &src_check.notes {
        tf_log(ctx, model_id, "WARN", note);
    }
    if !src_check.ready {
        emit_prepare_run(ctx, model_id, 3, "下载 Engram 源文件（约 203 GB）", Some(0), None);
        let includes = vec![
            "config.json".to_string(),
            "model.safetensors.index.json".to_string(),
            ENGRAM_SHARDS[0].0.to_string(),
            ENGRAM_SHARDS[1].0.to_string(),
        ];
        let files: Vec<(&str, u64)> = vec![
            ("config.json", 0),
            ("model.safetensors.index.json", 0),
            ENGRAM_SHARDS[0],
            ENGRAM_SHARDS[1],
        ];
        tf_log(
            ctx,
            model_id,
            "INFO",
            &format!(
                "下载 Engram 源文件（{}，ModelScope 国内镜像 master；失败回退 hf-mirror/hfd）→ {}",
                ENGRAM_ID,
                layout.engram_src_dir.display()
            ),
        );
        let mut last_mismatch: Option<(String, u64, u64)> = None;
        for attempt in 1..=ENGRAM_FETCH_MAX_ATTEMPTS {
            if attempt > 1 {
                tf_log(
                    ctx,
                    model_id,
                    "WARN",
                    &format!(
                        "Engram 分片下载后仍不完整，已清理损坏分片并重试（{}/{}）",
                        attempt, ENGRAM_FETCH_MAX_ATTEMPTS
                    ),
                );
            }
            let ms_res = crate::pages::model_list::modelscope_fetch_repo_to(
                ctx,
                model_id,
                ENGRAM_ID,
                ENGRAM_MODELSCOPE_REVISION,
                &files,
                &layout.engram_src_dir,
            )
            .await;
            if let Err(e) = ms_res {
                tf_log(
                    ctx,
                    model_id,
                    "WARN",
                    &format!(
                        "ModelScope 下载 Engram 失败（{}），回退 hf-mirror/hfd 下载",
                        e
                    ),
                );
                // 清掉 ModelScope 未完成的 .part，避免与 hfd 输出混用/白占磁盘
                for &(name, _) in &files {
                    let _ = std::fs::remove_file(
                        layout.engram_src_dir.join(format!("{}.part", name)),
                    );
                }
                emit_prepare_run(
                    ctx,
                    model_id,
                    3,
                    "ModelScope 不可用，回退 hf-mirror 下载 Engram",
                    None,
                    None,
                );
                crate::pages::model_list::hfd_fetch_repo_to(
                    ctx,
                    model_id,
                    ENGRAM_ID,
                    Some(ENGRAM_REV),
                    &includes,
                    &layout.engram_src_dir,
                )
                .await?;
            }
            last_mismatch = None;
            for (name, want) in ENGRAM_SHARDS {
                let p = layout.engram_src_dir.join(name);
                let got = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                if got != want {
                    if last_mismatch.is_none() {
                        last_mismatch = Some((name.to_string(), want, got));
                    }
                    // 清理损坏分片及其续传临时文件（.part / 旧 .aria2），避免下次续传复用坏数据
                    let _ = std::fs::remove_file(&p);
                    let _ = std::fs::remove_file(
                        layout.engram_src_dir.join(format!("{}.part", name)),
                    );
                    let _ = std::fs::remove_file(
                        layout.engram_src_dir.join(format!("{}.aria2", name)),
                    );
                }
            }
            if last_mismatch.is_none() {
                break;
            }
        }
        if let Some((name, want, got)) = last_mismatch {
            bail!(
                "Engram 分片 {} 下载后大小不符（期望 {} 字节，实际 {} 字节），已自动重试 {} 次仍失败：请检查磁盘空间与网络后重新准备（损坏分片已清理：{}）",
                name,
                want,
                got,
                ENGRAM_FETCH_MAX_ATTEMPTS,
                layout.engram_src_dir.display()
            );
        }
        if !file_non_empty(&layout.engram_src_dir.join("model.safetensors.index.json"))
            || !file_non_empty(&layout.engram_src_dir.join("config.json"))
        {
            bail!(
                "Engram 元数据文件缺失（config.json / model.safetensors.index.json）：请检查网络后重新准备"
            );
        }
    }

    // rank 0 打包
    if !engram_packed_dir_ok(&layout.engram_r0_dir, 0) {
        let _ = std::fs::remove_dir_all(&layout.engram_r0_dir);
        std::fs::create_dir_all(&layout.engram_r0_dir)?;
        tf_log(
            ctx,
            model_id,
            "INFO",
            &format!(
                "打包 rank 0 Engram → {}（约 94 GiB）",
                layout.engram_r0_dir.display()
            ),
        );
        let args = svec(&[
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            &uid_gid,
            "-v",
            &format!("{}:/hf:ro", layout.engram_src_dir.display()),
            "-v",
            &format!("{}:/out", layout.engram_r0_dir.display()),
            image,
            "tf-dsv41-engram-pack",
            "pack",
            "/hf",
            "/out",
            "--rank",
            "0",
            "--world",
            "2",
        ]);
        run_docker_step(
            ctx,
            model_id,
            3,
            "打包 rank 0 Engram",
            args,
            Duration::from_secs(6 * 3600),
            Some((&layout.engram_r0_dir, ENGRAM_PACK_BYTES)),
        )
        .await?;
        if !engram_packed_dir_ok(&layout.engram_r0_dir, 0) {
            bail!(
                "rank 0 Engram 打包产物不完整（缺少 engram-l1/l14-r0of2.bin）：{}",
                layout.engram_r0_dir.display()
            );
        }
    }

    // rank 1 打包 → staging → rsync 到 worker → 删 staging
    let r1_remote = r_engram_r1_dir(&node);
    if !remote_engram_packed_ok(&node, key, &r1_remote, 1).await {
        let stage = &layout.engram_r1_stage_dir;
        let _ = std::fs::remove_dir_all(stage);
        std::fs::create_dir_all(stage)?;
        tf_log(
            ctx,
            model_id,
            "INFO",
            &format!(
                "打包 rank 1 Engram（约 94 GiB）→ {} → worker {}",
                stage.display(),
                r1_remote
            ),
        );
        let args = svec(&[
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            &uid_gid,
            "-v",
            &format!("{}:/hf:ro", layout.engram_src_dir.display()),
            "-v",
            &format!("{}:/out", stage.display()),
            image,
            "tf-dsv41-engram-pack",
            "pack",
            "/hf",
            "/out",
            "--rank",
            "1",
            "--world",
            "2",
        ]);
        run_docker_step(
            ctx,
            model_id,
            3,
            "打包 rank 1 Engram",
            args,
            Duration::from_secs(6 * 3600),
            Some((stage, ENGRAM_PACK_BYTES)),
        )
        .await?;
        if !engram_packed_dir_ok(stage, 1) {
            bail!(
                "rank 1 Engram 打包产物不完整（缺少 engram-l1/l14-r1of2.bin）：{}",
                stage.display()
            );
        }
        rsync_dir_with_progress(ctx, model_id, 3, &node, key, stage, &r1_remote, "Engram rank1").await?;
        if !remote_engram_packed_ok(&node, key, &r1_remote, 1).await {
            bail!("worker Engram rank1 同步后校验失败：{}", r1_remote);
        }
        let _ = std::fs::remove_dir_all(stage);
    }

    // 清理 staging（源文件不再需要）
    if layout.engram_src_dir.exists() {
        let _ = std::fs::remove_dir_all(&layout.engram_src_dir);
    }
    if layout.engram_r1_stage_dir.exists() {
        let _ = std::fs::remove_dir_all(&layout.engram_r1_stage_dir);
    }
    tf_log(ctx, model_id, "INFO", "Engram 打包完成（r0 本机 / r1 worker）");
    Ok(())
}


// ===== 资产脚本与参考树（二进制内嵌，不走网络下载）=====

/// 内嵌参考树/工具落盘：`<data>/tensorfold/refs/{tf-<rev8>,tools-<rev8>}`。
/// 来源 `tensorfold_ref_bundle::REF_BUNDLE_FILES`（TensorFold c464617 + recipe 391d 三个补丁后的完整源码
/// + recipe `engine/zig/tools/zig` 完整脚本树），经 SHA256SUMS 逐条校验；
/// 以 bundle 清单哈希戳 `refs/bundle.stamp` 判断已落盘内容是否与当前二进制一致（升级后自动重落）。
fn materialize_ref_bundle(layout: &TensorfoldLayout, ctx: &Arc<Ctx>, model_id: &str) -> Result<PathBuf, AppError> {
    let tf_dir = layout.tf_ref_dir();
    let tools_dir = layout.tools_ref_dir();
    let marker = tf_dir.join("src/tensorfold/families/deepseek_v41/cuda/rope.py");
    let tools_ok = tools_dir.join("triton_fill.py").is_file()
        && tools_dir.join("dsv41_triton/dsv41_zig_triton/stream_rb.py").is_file()
        && tools_dir.join("dsv41_m1_capture.py").is_file();
    let want_stamp = ref_bundle_manifest_hash();
    let stamp_ok = std::fs::read_to_string(layout.refs_dir.join("bundle.stamp"))
        .map(|s| s.trim() == want_stamp)
        .unwrap_or(false);
    if marker.is_file() && tools_ok && stamp_ok {
        return Ok(tf_dir);
    }
    let checked = materialize_ref_bundle_files(layout)?;
    tf_log(
        ctx,
        model_id,
        "INFO",
        &format!(
            "已从内嵌参考树落地 {} / {}（{} 个文件校验通过，无需网络）",
            tf_dir.display(),
            tools_dir.display(),
            checked
        ),
    );
    Ok(tf_dir)
}

/// 内嵌 bundle 清单（SHA256SUMS）内容哈希前 16 位：用作落盘版本戳。
fn ref_bundle_manifest_hash() -> String {
    let sums: &[u8] = crate::pages::tensorfold_ref_bundle::REF_BUNDLE_FILES
        .iter()
        .find(|(rel, _)| *rel == "SHA256SUMS")
        .map(|(_, b)| *b)
        .unwrap_or(&[]);
    hex64(&Sha256::digest(sums))[..16].to_string()
}

/// 内嵌参考树/工具直接落盘（纯文件操作，无 Ctx 可用时也不写日志；供测试与 prepare 调用）。
fn materialize_ref_bundle_files(layout: &TensorfoldLayout) -> Result<usize, AppError> {
    let tf_dir = layout.tf_ref_dir();
    let tools_dir = layout.tools_ref_dir();
    std::fs::create_dir_all(&layout.refs_dir)?;
    let tmp = layout.refs_dir.join("bundle.extract.tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    for (rel, bytes) in crate::pages::tensorfold_ref_bundle::REF_BUNDLE_FILES {
        let path = tmp.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, bytes)?;
    }
    let sums = std::fs::read_to_string(tmp.join("SHA256SUMS"))
        .map_err(|e| AppError::msg(format!("内嵌参考树缺少 SHA256SUMS 清单: {}", e)))?;
    let mut checked = 0usize;
    for line in sums.lines() {
        let mut it = line.split_whitespace();
        let (Some(want), Some(rel)) = (it.next(), it.next()) else { continue };
        let data = std::fs::read(tmp.join(rel))
            .map_err(|e| AppError::msg(format!("内嵌参考树缺少 {}: {}", rel, e)))?;
        let got = hex64(&Sha256::digest(&data));
        if got != want {
            let _ = std::fs::remove_dir_all(&tmp);
            bail!("内嵌参考树校验失败: {}（期望 {}，实际 {}）", rel, want, got);
        }
        checked += 1;
    }
    if checked == 0 {
        let _ = std::fs::remove_dir_all(&tmp);
        bail!("内嵌参考树校验失败: SHA256SUMS 为空");
    }
    let extracted_ref = tmp.join("ref");
    let extracted_tools = tmp.join("tools");
    if !extracted_ref.join("src/tensorfold/families/deepseek_v41/cuda/rope.py").is_file() {
        let _ = std::fs::remove_dir_all(&tmp);
        bail!("内嵌参考树不完整: 缺少 src/tensorfold/families/deepseek_v41/cuda/rope.py");
    }
    if !extracted_tools.join("triton_fill.py").is_file() {
        let _ = std::fs::remove_dir_all(&tmp);
        bail!("内嵌工具不完整: 缺少 tools/triton_fill.py");
    }
    let _ = std::fs::remove_dir_all(&tf_dir);
    std::fs::create_dir_all(&tf_dir)?;
    copy_dir_all(&extracted_ref, &tf_dir)?;
    let _ = std::fs::remove_dir_all(&tools_dir);
    std::fs::create_dir_all(&tools_dir)?;
    copy_dir_all(&extracted_tools, &tools_dir)?;
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::write(layout.refs_dir.join("bundle.stamp"), ref_bundle_manifest_hash())?;
    Ok(checked)
}

fn hex64(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), AppError> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &to)?;
        } else {
            std::fs::copy(entry.path(), &to)?;
        }
    }
    Ok(())
}

async fn prepare_step4_assets(
    ctx: &Arc<Ctx>,
    model_id: &str,
    mn: &MultiNodeArgs,
    key: Option<&str>,
    params: &TensorfoldParams,
    layout: &TensorfoldLayout,
    image: &str,
    link_opt: Option<&LinkStatus>,
) -> Result<(), AppError> {
    let node = worker_node(mn)?.clone();
    let uid_gid = local_uid_gid().await?;
    std::fs::create_dir_all(&layout.assets_dir)?;
    std::fs::create_dir_all(layout.assets_dir.join("aot"))?;
    // 参考树/工具版本戳：升级内嵌 bundle 后清掉由旧参考树派生的资产（sigs.json / rope.bin / AOT），
    // 避免复用旧 sigs.json（例如缺 dsv41_triton 自研 kernel 导致 aot-needs 报 NoKernel）。
    emit_prepare_run(ctx, model_id, 4, "落地内嵌参考树并校验（不访问网络）", None, None);
    let bundle_stamp = ref_bundle_manifest_hash();
    let stamp_ok = std::fs::read_to_string(layout.assets_dir.join("ref-bundle.stamp"))
        .map(|s| s.trim() == bundle_stamp)
        .unwrap_or(false);
    if !stamp_ok {
        let _ = std::fs::remove_file(layout.assets_dir.join("rope.bin"));
        let _ = std::fs::remove_file(layout.assets_dir.join("sigs.json"));
        let _ = std::fs::remove_file(layout.assets_dir.join("needs-r0.json"));
        let _ = std::fs::remove_file(layout.assets_dir.join("needs-r1.json"));
        let _ = std::fs::remove_dir_all(layout.assets_dir.join("aot"));
        std::fs::create_dir_all(layout.assets_dir.join("aot"))?;
        std::fs::write(layout.assets_dir.join("ref-bundle.stamp"), &bundle_stamp)?;
    }
    let tf_ref = materialize_ref_bundle(layout, ctx, model_id)?;
    let tools_ref = layout.tools_ref_dir();
    let model_dir_s = layout.model_dir.to_string_lossy().to_string();
    let assets_s = layout.assets_dir.to_string_lossy().to_string();
    let tf_ref_s = tf_ref.to_string_lossy().to_string();
    let tools_ref_s = tools_ref.to_string_lossy().to_string();

    // 1) engram-token-map.bin
    let tm_path = layout.assets_dir.join("engram-token-map.bin");
    if !file_non_empty(&tm_path) {
        let args = svec(&[
            "run", "--rm", "--network", "none", "--user", &uid_gid, "-v",
            &format!("{}:/model:ro", model_dir_s), "-v",
            &format!("{}:/assets", assets_s), image,
            "tf-dsv41-token-map", "--tokenizer", "/model/tokenizer.json",
            "--config", "/model/config.json", "--output", "/assets/engram-token-map.bin",
        ]);
        run_docker_step(ctx, model_id, 4, "生成 engram-token-map.bin", args, Duration::from_secs(1800), None).await?;
        if !file_non_empty(&tm_path) {
            bail!("engram-token-map.bin 生成失败（文件为空）");
        }
    }
    // 2) rope.bin
    let rope_path = layout.assets_dir.join("rope.bin");
    let rope_rows = params.context + 2048;
    let want_rope = rope_expected_bytes(params.context);
    let rope_ok = std::fs::metadata(&rope_path).map(|m| m.len() == want_rope).unwrap_or(false);
    if !rope_ok {
        let _ = std::fs::remove_file(&rope_path);
        let args = svec(&[
            "run", "--rm", "--network", "none", "--user", &uid_gid,
            "-e", "PYTHONPATH=/ref/src", "-e", "HOME=/tmp",
            "-v", &format!("{}:/model:ro", model_dir_s),
            "-v", &format!("{}:/assets", assets_s),
            "-v", &format!("{}:/ref:ro", tf_ref_s),
            "-v", &format!("{}:/tools:ro", tools_ref_s),
            image, "python3", "/tools/dsv41_rope_tables.py",
            "--config", "/model/config.json", "--rows", &rope_rows.to_string(),
            "--out", "/assets/rope.bin",
        ]);
        run_docker_step(ctx, model_id, 4, "生成 rope.bin", args, Duration::from_secs(1800), None).await?;
        let got = std::fs::metadata(&rope_path).map(|m| m.len()).unwrap_or(0);
        if got != want_rope {
            bail!(
                "rope.bin 大小不符（期望 {} 字节，实际 {} 字节）",
                want_rope,
                got
            );
        }
    }
    // 3) sigs.json
    let sigs_path = layout.assets_dir.join("sigs.json");
    if !file_non_empty(&sigs_path) {
        let args = svec(&[
            "run", "--rm", "--network", "none", "--user", &uid_gid,
            "-e", "HOME=/tmp", "-e", "TRITON_CACHE_DIR=/tmp/triton-cache",
            "-v", &format!("{}:/assets", assets_s),
            "-v", &format!("{}:/ref:ro", tf_ref_s),
            "-v", &format!("{}:/tools:ro", tools_ref_s),
            image, "python3", "/tools/triton_fill.py", "sigs", "--py", "/ref/src",
            "--out", "/assets/sigs.json",
        ]);
        run_docker_step(ctx, model_id, 4, "生成 sigs.json", args, Duration::from_secs(1800), None).await?;
        if !file_non_empty(&sigs_path) {
            bail!("sigs.json 生成失败（文件为空）");
        }
    }
    // 4) Triton AOT needs + compile（两 rank）
    let aot_json = layout.assets_dir.join("aot").join("aot.json");
    if !file_non_empty(&aot_json) {
        let vision_env_addr = if params.vision {
            Some(if params.vision_on_worker {
                format!(
                    "{}:{}",
                    link_opt
                        .map(|l| l.worker_addr.clone())
                        .unwrap_or_else(|| "127.0.0.1".to_string()),
                    VISION_PORT
                )
            } else {
                format!("127.0.0.1:{}", VISION_PORT)
            })
        } else {
            None
        };
        let serve_env = build_engine_env(
            params,
            vision_env_addr.as_deref(),
            &params.passthrough,
            &mn.extra_env,
        );
        for r in 0..=1u32 {
            let needs_file = format!("/assets/needs-r{}.json", r);
            let needs_local = layout.assets_dir.join(format!("needs-r{}.json", r));
            let mut args = svec(&[
                "run", "--rm", "--network", "none", "--user", &uid_gid,
            ]);
            for kv in &serve_env {
                args.push("-e".to_string());
                args.push(kv.clone());
            }
            args.push("-e".to_string());
            args.push(format!("TF_TP_RANK={}", r));
            args.extend(svec(&[
                "-v", &format!("{}:/assets", assets_s), image, "tf-dsv41-assets",
                "aot-needs", "/assets/sigs.json",
            ]));
            args.push(needs_file.clone());
            run_docker_step(
                ctx,
                model_id,
                4,
                &format!("枚举 rank {} AOT needs", r),
                args,
                Duration::from_secs(1800),
                None,
            )
            .await?;
            if !file_non_empty(&needs_local) {
                bail!("needs-r{}.json 生成失败（文件为空）", r);
            }
            let args = svec(&[
                "run", "--rm", "--network", "none", "--gpus", "all", "--user", &uid_gid,
                "-e", "HOME=/tmp", "-e", "TRITON_CACHE_DIR=/tmp/triton-cache",
                "-v", &format!("{}:/assets", assets_s),
                "-v", &format!("{}:/ref:ro", tf_ref_s),
                "-v", &format!("{}:/tools:ro", tools_ref_s),
                image, "python3", "/tools/triton_fill.py", "compile",
                "--py", "/ref/src", "--needs", &needs_file,
                "--options", "/tools/dsv41_triton_options.json",
                "--arch", "121", "--have", "/assets/aot", "--out", "/assets/aot",
            ]);
            run_docker_step(
                ctx,
                model_id,
                4,
                &format!("编译 rank {} sm_121 Triton AOT cubins", r),
                args,
                Duration::from_secs(6 * 3600),
                None,
            )
            .await?;
        }
        if !file_non_empty(&aot_json) {
            bail!("aot/aot.json 生成失败（文件为空）");
        }
    }
    if !file_non_empty(&tm_path)
        || std::fs::metadata(&rope_path).map(|m| m.len()).unwrap_or(0) != want_rope
        || !file_non_empty(&sigs_path)
        || !file_non_empty(&aot_json)
    {
        bail!("运行时资产不完整：{}", layout.assets_dir.display());
    }
    let remote_assets = r_assets_dir(&node, model_id, params.context);
    if !assets_remote_match(&node, key, &remote_assets, &layout.assets_dir).await {
        tf_log(
            ctx,
            model_id,
            "INFO",
            &format!("同步运行时资产到 worker {}:{}", node.ip, remote_assets),
        );
        rsync_dir_with_progress(ctx, model_id, 4, &node, key, &layout.assets_dir, &remote_assets, "运行时资产").await?;
        if !assets_remote_match(&node, key, &remote_assets, &layout.assets_dir).await {
            bail!("worker 运行时资产同步后校验不一致：{}", remote_assets);
        }
    }
    tf_log(ctx, model_id, "INFO", "运行时资产就绪");
    Ok(())
}

/// `tensorfold_prepare`（§5.2）：幂等流水线 0..=5（预检 / 镜像 / 权重 / Engram / 资产 / 指纹）。
pub async fn tensorfold_prepare(ctx: Arc<Ctx>, model_id: String) -> Result<(), AppError> {
    if !cfg!(target_os = "linux") {
        bail!("仅支持 Linux DGX Spark");
    }
    let models = crate::pages::model_list::fetch_model_list().await?;
    let model = models
        .iter()
        .find(|m| m.model_id == model_id)
        .cloned()
        .ok_or_else(|| AppError::msg(format!("模型清单中找不到条目: {}", model_id)))?;
    let mut params = parse_params(&model.vllm_env)?;
    let settings = crate::pages::settings::load_settings(ctx.clone()).await?;
    params.apply_launch_params(&settings.launch_params)?;
    let mn = settings.multi_node_args;
    {
        let running = ctx
            .running_process
            .lock()
            .map_err(|e| e.to_string())?
            .is_some();
        if running {
            bail!("请先停止当前模型再准备");
        }
        if *ctx.st().start_in_progress.lock().map_err(|e| e.to_string())? {
            bail!("模型正在启动中，请稍候再准备");
        }
    }
    let _busy = TensorfoldBusyGuard::acquire(&ctx, &model_id)?;
    {
        let st = ctx.st();
        if st
            .running_process
            .lock()
            .map_err(|e| e.to_string())?
            .is_some()
        {
            bail!("请先停止当前模型再准备");
        }
        if *st.start_in_progress.lock().map_err(|e| e.to_string())? {
            bail!("模型正在启动中，请稍候再准备");
        }
    }
    let data_dir = crate::common::config::data_dir()?;
    let layout = TensorfoldLayout::new(&data_dir, &model_id, params.context);
    let image = resolve_model_image(&model);
    let key_owned = non_empty_key(&mn);
    let key = key_owned.as_deref();
    for d in [
        &layout.data_dir,
        &layout.model_dir,
        &layout.cache_root,
        &layout.state_dir,
        &layout.prepared_dir,
        &layout.sessions_dir,
        &layout.cache_dir,
    ] {
        std::fs::create_dir_all(d)?;
    }
    set_mode(&layout.state_dir, 0o700)?;

    // Step 0 预检（总是执行）
    emit_prepare(&ctx, &model_id, 0, "start", "预检", None);
    let link_opt = match prepare_step0_preflight(&ctx, &model_id, &mn, key, &params, &layout).await {
        Ok(l) => l,
        Err(e) => {
            emit_prepare(&ctx, &model_id, 0, "error", &e.to_string(), None);
            return Err(e);
        }
    };
    emit_prepare(&ctx, &model_id, 0, "done", "", None);

    // Step 1 镜像
    emit_prepare_run(&ctx, &model_id, 1, "检查本机与 worker 镜像版本", None, None);
    let skip1 = {
        let local_ident = image_ident_local(&image).await;
        if local_ident == "missing" {
            false
        } else {
            match mn.nodes.get(1).filter(|n| !n.is_self) {
                Some(n) => {
                    let dk = remote_sudo_docker_prefix(n, key, Duration::from_secs(10)).await;
                    image_ident_worker(n, key, &dk, &image).await == local_ident
                }
                None => false,
            }
        }
    };
    if skip1 {
        emit_prepare(&ctx, &model_id, 1, "skip", "镜像", None);
        emit_prepare(&ctx, &model_id, 1, "done", "", None);
    } else {
        emit_prepare(&ctx, &model_id, 1, "start", "镜像", None);
        let local_ident = image_ident_local(&image).await;
        match prepare_step1_image(&ctx, &model_id, &mn, key, &image, &local_ident).await {
            Ok(()) => emit_prepare(&ctx, &model_id, 1, "done", "", None),
            Err(e) => {
                emit_prepare(&ctx, &model_id, 1, "error", &e.to_string(), None);
                return Err(e);
            }
        }
    }

    // Step 2 权重
    emit_prepare_run(&ctx, &model_id, 2, "检查本机与 worker 主权重状态", None, None);
    let node_opt = mn.nodes.get(1).filter(|n| !n.is_self);
    let skip2 = if local_weights_complete(&layout.model_dir) {
        match node_opt {
            Some(n) => worker_weights_ready(n, key, &r_model_dir(n, &model_id), &layout.model_dir).await,
            None => false,
        }
    } else {
        false
    };
    if skip2 {
        emit_prepare(&ctx, &model_id, 2, "skip", "权重", None);
        emit_prepare(&ctx, &model_id, 2, "done", "", None);
    } else {
        emit_prepare(&ctx, &model_id, 2, "start", "权重", None);
        match prepare_step2_weights(&ctx, &model_id, &mn, key, &layout).await {
            Ok(()) => emit_prepare(&ctx, &model_id, 2, "done", "", None),
            Err(e) => {
                emit_prepare(&ctx, &model_id, 2, "error", &e.to_string(), None);
                return Err(e);
            }
        }
    }

    // Step 3 Engram
    emit_prepare_run(&ctx, &model_id, 3, "检查本机与 worker 的 Engram 状态", None, None);
    let packed_r1 = match node_opt {
        Some(n) => remote_engram_packed_ok(n, key, &r_engram_r1_dir(n), 1).await,
        None => false,
    };
    let skip3 = engram_packed_dir_ok(&layout.engram_r0_dir, 0) && packed_r1;
    if skip3 {
        emit_prepare(&ctx, &model_id, 3, "skip", "Engram", None);
        emit_prepare(&ctx, &model_id, 3, "done", "", None);
    } else {
        emit_prepare(&ctx, &model_id, 3, "start", "Engram", None);
        match prepare_step3_engram(&ctx, &model_id, &mn, key, &layout, &image).await {
            Ok(()) => emit_prepare(&ctx, &model_id, 3, "done", "", None),
            Err(e) => {
                emit_prepare(&ctx, &model_id, 3, "error", &e.to_string(), None);
                return Err(e);
            }
        }
    }

    // Step 4 资产
    emit_prepare_run(&ctx, &model_id, 4, "检查运行时资产与 worker 同步状态", None, None);
    let skip4 = assets_local_ok(&layout.assets_dir, params.context)
        && match node_opt {
            Some(n) => {
                assets_remote_match(
                    n,
                    key,
                    &r_assets_dir(n, &model_id, params.context),
                    &layout.assets_dir,
                )
                .await
            }
            None => false,
        };
    if skip4 {
        emit_prepare(&ctx, &model_id, 4, "skip", "资产", None);
        emit_prepare(&ctx, &model_id, 4, "done", "", None);
    } else {
        emit_prepare(&ctx, &model_id, 4, "start", "资产", None);
        match prepare_step4_assets(
            &ctx,
            &model_id,
            &mn,
            key,
            &params,
            &layout,
            &image,
            link_opt.as_ref(),
        )
        .await
        {
            Ok(()) => emit_prepare(&ctx, &model_id, 4, "done", "", None),
            Err(e) => {
                emit_prepare(&ctx, &model_id, 4, "error", &e.to_string(), None);
                return Err(e);
            }
        }
    }

    // Step 5 指纹
    emit_prepare_run(&ctx, &model_id, 5, "计算并写入准备指纹", None, None);
    let fp = compute_current_fingerprint(&layout, &params, &mn, &model_id, &image).await;
    let saved = std::fs::read_to_string(&layout.prepared_state)
        .ok()
        .map(|s| s.trim().to_string());
    if saved.as_deref() == Some(fp.as_str()) {
        emit_prepare(&ctx, &model_id, 5, "skip", "指纹", None);
        emit_prepare(&ctx, &model_id, 5, "done", "", None);
    } else {
        emit_prepare(&ctx, &model_id, 5, "start", "指纹", None);
        if let Err(e) = atomic_write_file(
            &layout.prepared_state,
            format!("{}\n", fp).as_bytes(),
            0o600,
        ) {
            emit_prepare(&ctx, &model_id, 5, "error", &e.to_string(), None);
            return Err(e);
        }
        emit_prepare(&ctx, &model_id, 5, "done", "", None);
    }
    tf_log(&ctx, &model_id, "INFO", "准备完成：全部步骤就绪");
    Ok(())
}

// ===== 启动 / 看门狗 / 存活监控 / 清理 =====

fn abort_watchdog(app: &Arc<Ctx>) {
    if let Ok(mut g) = app.st().tensorfold_watchdog.lock() {
        if let Some(h) = g.take() {
            h.abort();
        }
    }
}

fn abort_liveness(app: &Arc<Ctx>) {
    if let Ok(mut g) = app.st().tensorfold_liveness.lock() {
        if let Some(h) = g.take() {
            h.abort();
        }
    }
}

fn abort_tasks(app: &Arc<Ctx>) {
    if let Ok(mut g) = app.st().tensorfold_tasks.lock() {
        for h in g.drain(..) {
            h.abort();
        }
    }
}

fn build_rank_env(
    params: &TensorfoldParams,
    mn: &MultiNodeArgs,
    link: &LinkStatus,
    rank: u32,
    vision_addr: Option<&str>,
) -> Vec<String> {
    let mut envs = build_engine_env(params, vision_addr, &params.passthrough, &mn.extra_env);
    let (rails, dev) = if rank == 1 {
        (&link.worker_rails, &link.worker_dev)
    } else {
        (&link.head_rails, &link.head_dev)
    };
    let rails_join = rails.join(",");
    envs.extend([
        format!("TF_TP_MASTER={}", link.head_addr),
        format!("TF_TP_PORT={}", mn.dist_init_port),
        "TF_TP_DEVICE=0".to_string(),
        format!("TF_TP_RANK={}", rank),
        format!("TF_TP_ROCE_HCA={}", rails_join),
        format!("NCCL_SOCKET_IFNAME={}", dev),
        format!("NCCL_IB_HCA={}", rails_join),
        format!("NCCL_IB_GID_INDEX={}", link.gid_index),
        "TF_RANK_SECRET_FILE=/run/secrets/rank-secret".to_string(),
    ]);
    envs
}

#[allow(clippy::too_many_arguments)]
fn build_rank_docker_args(
    container: &str,
    image: &str,
    model_dir: &str,
    engram_dir: &str,
    assets_dir: &str,
    prepared_dir: &str,
    sessions_dir: &str,
    cache_dir: &str,
    seccomp: &str,
    rank_secret: &str,
    envs: &[String],
    command: &[String],
) -> Vec<String> {
    let mut a: Vec<String> = Vec::new();
    a.extend(svec(&["run", "-d", "--name"]));
    a.push(container.to_string());
    a.extend(svec(&[
        "--init",
        "--gpus",
        "all",
        "--ipc=host",
        "--network",
        "host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "--cap-add",
        "IPC_LOCK",
        "--device",
        "/dev/infiniband",
        "--security-opt",
    ]));
    a.push(format!("seccomp={}", seccomp));
    a.extend(svec(&[
        "--log-driver",
        "json-file",
        "--log-opt",
        "max-size=100m",
        "--log-opt",
        "max-file=3",
        "-v",
    ]));
    a.push(format!("{}:/model:ro", model_dir));
    a.push("-v".into());
    a.push(format!("{}:/engram:ro", engram_dir));
    a.push("-v".into());
    a.push(format!("{}:/assets:ro", assets_dir));
    a.push("-v".into());
    a.push(format!("{}:/prepared", prepared_dir));
    a.push("-v".into());
    a.push(format!("{}:/sessions", sessions_dir));
    a.push("-v".into());
    a.push(format!("{}:/cache", cache_dir));
    a.push("-v".into());
    a.push(format!("{}:/run/secrets/rank-secret:ro", rank_secret));
    for kv in envs {
        a.push("-e".into());
        a.push(kv.clone());
    }
    a.push(image.to_string());
    a.extend(command.iter().cloned());
    a
}

fn build_vision_docker_args(
    vision_name: &str,
    params: &TensorfoldParams,
    model_dir: &str,
    vision_dir: &str,
    bind_host: &str,
    image: &str,
) -> Vec<String> {
    svec(&[
        "run",
        "-d",
        "--name",
        vision_name,
        "--init",
        "--gpus",
        "all",
        "--network",
        "host",
        "--memory=6g",
        "-e",
        "VISION_PRELOAD=1",
        "-v",
        &format!("{}:/model:ro", model_dir),
        "-v",
        &format!("{}:/vision:ro", vision_dir),
        "--entrypoint",
        "python3",
        image,
        "/vision/vision_encoder.py",
        "--model",
        "/model",
        "--host",
        bind_host,
        "--port",
        &VISION_PORT.to_string(),
        "--max-images",
        &params.vision_max_images.to_string(),
        "--max-rows",
        &params.vision_max_rows.to_string(),
    ])
}

fn rank0_command(params: &TensorfoldParams, model_id: &str) -> Vec<String> {
    let mut c = svec(&[
        "tensorfold-dsv41",
        "serve",
        "/model",
        "--host",
        "0.0.0.0",
        "--port",
        &params.port.to_string(),
        "--name",
        &params.served_name(model_id),
        "--context",
        &params.context.to_string(),
        "--parallel",
        &params.parallel.to_string(),
        "--max-tokens",
        &params.max_tokens.to_string(),
    ]);
    if !params.thinking {
        c.push("--no-thinking".into());
    }
    if !params.drafts {
        c.push("--no-drafts".into());
    }
    if !params.reasoning_effort.is_empty() {
        c.push("--reasoning-effort".into());
        c.push(params.reasoning_effort.clone());
    }
    c
}

#[derive(Debug, Clone, Copy)]
struct MemGuardPolicy {
    warn_gib: f64,
    hold_s: f64,
    hard_gib: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum MemGuardEvent {
    Ok,
    Recovered {
        low_for_s: f64,
        lowest_gib: f64,
    },
    Trigger {
        hard: bool,
    },
}

#[derive(Debug, Default)]
struct MemGuardState {
    low_since: Option<f64>,
    low_min: f64,
    head_hard_streak: u32,
    worker_hard_streak: u32,
}

impl MemGuardState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn observe(
        &mut self,
        now_s: f64,
        head_gib: f64,
        worker_gib: Option<f64>,
        worker_new: bool,
        policy: &MemGuardPolicy,
    ) -> MemGuardEvent {
        if head_gib < policy.hard_gib {
            self.head_hard_streak = self.head_hard_streak.saturating_add(1);
        } else {
            self.head_hard_streak = 0;
        }
        if worker_new {
            match worker_gib {
                Some(w) if w < policy.hard_gib => {
                    self.worker_hard_streak = self.worker_hard_streak.saturating_add(1);
                }
                _ => self.worker_hard_streak = 0,
            }
        }
        if self.head_hard_streak >= 2 || self.worker_hard_streak >= 2 {
            self.reset();
            return MemGuardEvent::Trigger { hard: true };
        }
        let lowest = match worker_gib {
            Some(w) => head_gib.min(w),
            None => head_gib,
        };
        let warn_hit = head_gib < policy.warn_gib
            || worker_gib.map(|w| w < policy.warn_gib).unwrap_or(false);
        if warn_hit {
            match self.low_since {
                Some(t) => {
                    if lowest < self.low_min {
                        self.low_min = lowest;
                    }
                    if now_s - t >= policy.hold_s {
                        self.reset();
                        return MemGuardEvent::Trigger { hard: false };
                    }
                }
                None => {
                    self.low_since = Some(now_s);
                    self.low_min = lowest;
                }
            }
            MemGuardEvent::Ok
        } else if let Some(t) = self.low_since.take() {
            let low_for_s = (now_s - t).max(0.0);
            let lowest_gib = std::mem::take(&mut self.low_min);
            MemGuardEvent::Recovered {
                low_for_s,
                lowest_gib,
            }
        } else {
            MemGuardEvent::Ok
        }
    }
}

fn fmt_worker_gib(v: Option<f64>) -> String {
    v.map(|w| format!("{:.2}", w))
        .unwrap_or_else(|| "-".to_string())
}

fn spawn_watchdog(
    app: &Arc<Ctx>,
    model_id: &str,
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    rank0: &str,
    rank1: &str,
    params: &TensorfoldParams,
) {
    abort_watchdog(app);
    if params.memguard_gib <= 0.0 {
        return;
    }
    let app_c = app.clone();
    let mid = model_id.to_string();
    let node_c = node.clone();
    let key_c = key.map(|s| s.to_string());
    let dk_c = dk.to_string();
    let rank0_c = rank0.to_string();
    let rank1_c = rank1.to_string();
    let warn_gib = params.memguard_gib;
    let hold_s = params.memguard_hold_s.max(1);
    let hard_gib = params.memguard_hard_gib;
    let policy = MemGuardPolicy {
        warn_gib,
        hold_s: hold_s as f64,
        hard_gib,
    };
    let handle = tokio::spawn(async move {
        let key_ref = key_c.as_deref();
        let (tx, mut rx) = tokio::sync::mpsc::channel::<f64>(4);
        let node_w = node_c.clone();
        let key_w = key_c.clone();
        let worker_task = tokio::spawn(async move {
            let key_ref = key_w.as_deref();
            loop {
                if let Ok(v) = worker_mem_available_gib(&node_w, key_ref).await {
                    if tx.send(v).await.is_err() {
                        break;
                    }
                }
                tokio::time::sleep(WATCHDOG_WORKER_POLL).await;
            }
        });
        struct AbortOnDrop(tokio::task::AbortHandle);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.0.abort();
            }
        }
        let _worker_abort = AbortOnDrop(worker_task.abort_handle());

        let mut state = MemGuardState::default();
        let mut worker_last: Option<(f64, std::time::Instant)> = None;
        let start = std::time::Instant::now();
        let mut tick = tokio::time::interval(WATCHDOG_TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut rx_open = true;
        loop {
            let mut worker_new = false;
            tokio::select! {
                _ = tick.tick() => {}
                v = rx.recv(), if rx_open => {
                    match v {
                        Some(v) => {
                            worker_last = Some((v, std::time::Instant::now()));
                            worker_new = true;
                        }
                        None => {
                            rx_open = false;
                            continue;
                        }
                    }
                }
            }
            let Some(head_v) = head_mem_available_gib() else {
                continue;
            };
            let worker_v = worker_last
                .filter(|(_, at)| at.elapsed() <= WATCHDOG_WORKER_STALE)
                .map(|(v, _)| v);
            let explicit_worker_new = worker_new && worker_v.is_some();
            let now_s = start.elapsed().as_secs_f64();
            match state.observe(now_s, head_v, worker_v, explicit_worker_new, &policy) {
                MemGuardEvent::Ok => {}
                MemGuardEvent::Recovered {
                    low_for_s,
                    lowest_gib,
                } => {
                    let wv = fmt_worker_gib(worker_v);
                    let msg = format!(
                        "内存看门狗：可用内存曾低于软门槛 {} GiB，持续 {:.1}s 后回升（最低 {:.2} GiB；当前 head {:.2} / worker {} GiB），不停止容器",
                        warn_gib, low_for_s, lowest_gib, head_v, wv
                    );
                    logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", mid, msg));
                    logger::model_log(&app_c, &mid, "WARN", "TENSORFOLD", &msg, "stderr");
                }
                MemGuardEvent::Trigger { hard } => {
                    let wv = fmt_worker_gib(worker_v);
                    let msg = if hard {
                        format!(
                            "内存看门狗触发：可用内存低于硬门槛（head {:.2} GiB / worker {} GiB；hard={} 连续 2 次采样）→ docker kill 两 rank 容器",
                            head_v, wv, hard_gib
                        )
                    } else {
                        format!(
                            "内存看门狗触发：可用内存低于软门槛持续 {}s（head {:.2} GiB / worker {} GiB；warn={} hard={}）→ docker kill 两 rank 容器",
                            hold_s, head_v, wv, warn_gib, hard_gib
                        )
                    };
                    logger::write_log("ERROR", "TENSORFOLD", &format!("[{}] {}", mid, msg));
                    logger::model_log(&app_c, &mid, "ERROR", "TENSORFOLD", &msg, "stderr");
                    let _ = tokio::time::timeout(
                        Duration::from_secs(10),
                        crate::common::utils::platform::docker_cmd_tokio()
                            .args(["kill", &rank0_c])
                            .output(),
                    )
                    .await;
                    let _ = ssh_run(
                        &node_c.ip,
                        &node_c.ssh_user,
                        node_c.ssh_port,
                        key_ref,
                        &format!("{} kill {}", dk_c, sh_quote(&rank1_c)),
                        Duration::from_secs(10),
                    )
                    .await;
                    break;
                }
            }
        }
    });
    if let Ok(mut g) = app.st().tensorfold_watchdog.lock() {
        *g = Some(handle.abort_handle());
    }
}

async fn pump_log_stream<R: tokio::io::AsyncBufRead + Unpin>(
    app: &Arc<Ctx>,
    model_id: &str,
    tag: &str,
    mut stream: R,
    is_err: bool,
) {
    use tokio::io::AsyncBufReadExt;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match stream.read_until(b'\n', &mut buf).await {
            Ok(0) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                let line = line.trim_end_matches(['\n', '\r']);
                if line.is_empty() {
                    continue;
                }
                let line = format!("[{}] {}", tag, line);
                if is_err {
                    logger::model_log(app, model_id, "WARN", "TENSORFOLD", &line, "stderr");
                } else {
                    logger::model_log(app, model_id, "INFO", "TENSORFOLD", &line, "stdout");
                }
            }
            Err(_) => break,
        }
    }
}

fn spawn_log_stream_task(
    app: &Arc<Ctx>,
    model_id: &str,
    mut cmd: tokio::process::Command,
    tag: &str,
) -> Option<tokio::task::AbortHandle> {
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().ok()?;
    let app_c = app.clone();
    let mid = model_id.to_string();
    let tag_c = tag.to_string();
    let handle = tokio::spawn(async move {
        let so = child.stdout.take();
        let se = child.stderr.take();
        let (a1, m1, t1) = (app_c.clone(), mid.clone(), tag_c.clone());
        let (a2, m2, t2) = (app_c.clone(), mid.clone(), tag_c.clone());
        tokio::join!(
            async {
                if let Some(s) = so {
                    pump_log_stream(&a1, &m1, &t1, tokio::io::BufReader::new(s), false).await;
                }
            },
            async {
                if let Some(s) = se {
                    pump_log_stream(&a2, &m2, &t2, tokio::io::BufReader::new(s), true).await;
                }
            }
        );
        let _ = child.wait().await;
    });
    Some(handle.abort_handle())
}

fn spawn_log_tasks(
    app: &Arc<Ctx>,
    model_id: &str,
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    rank0: &str,
    rank1: &str,
    vision_name: &str,
    vision_on_worker: bool,
) {
    abort_tasks(app);
    let mut handles: Vec<tokio::task::AbortHandle> = Vec::new();
    {
        let mut c = crate::common::utils::platform::docker_cmd_tokio();
        c.args(["logs", "-f", "--tail", "0", rank0]);
        if let Some(h) = spawn_log_stream_task(app, model_id, c, "rank0") {
            handles.push(h);
        }
    }
    {
        let cmd = format!("{} logs -f --tail 0 {}", dk, sh_quote(rank1));
        let c = ssh_command_tokio(&node.ip, &node.ssh_user, node.ssh_port, key, &cmd);
        if let Some(h) = spawn_log_stream_task(app, model_id, c, "rank1") {
            handles.push(h);
        }
    }
    if vision_on_worker {
        let cmd = format!("{} logs -f --tail 0 {}", dk, sh_quote(vision_name));
        let c = ssh_command_tokio(&node.ip, &node.ssh_user, node.ssh_port, key, &cmd);
        if let Some(h) = spawn_log_stream_task(app, model_id, c, "vision") {
            handles.push(h);
        }
    } else {
        let mut c = crate::common::utils::platform::docker_cmd_tokio();
        c.args(["logs", "-f", "--tail", "0", vision_name]);
        if let Some(h) = spawn_log_stream_task(app, model_id, c, "vision") {
            handles.push(h);
        }
    }
    if let Ok(mut g) = app.st().tensorfold_tasks.lock() {
        g.extend(handles);
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_liveness_task(
    app: &Arc<Ctx>,
    model_id: &str,
    node: &NodeInfo,
    key: Option<&str>,
    dk: &str,
    rank0: &str,
    rank1: &str,
    vision_name: &str,
) {
    abort_liveness(app);
    let app_c = app.clone();
    let mid = model_id.to_string();
    let node_c = node.clone();
    let key_c = key.map(|s| s.to_string());
    let dk_c = dk.to_string();
    let rank0_c = rank0.to_string();
    let rank1_c = rank1.to_string();
    let vision_c = vision_name.to_string();
    let handle = tokio::spawn(async move {
        let key_ref = key_c.as_deref();
        let mut rank1_probe_fail: u32 = 0;
        loop {
            tokio::time::sleep(Duration::from_secs(5)).await;
            let still_running = {
                let st = app_c.st();
                let cid = st.running_container.lock().ok().and_then(|g| g.clone());
                let mid_now = st.running_model_id.lock().ok().and_then(|g| g.clone());
                cid.as_deref() == Some(rank0_c.as_str()) && mid_now.as_deref() == Some(mid.as_str())
            };
            if !still_running {
                break;
            }
            let mut rank0_bad: Option<String> = None;
            match crate::common::utils::platform::docker_cmd_tokio()
                .args([
                    "ps",
                    "-a",
                    "--filter",
                    &format!("name={}", rank0_c),
                    "--format",
                    "{{.Names}} {{.Status}}",
                ])
                .output()
                .await
            {
                Ok(o) if o.status.success() => {
                    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    if s.contains("Exited") || s.contains("Dead") {
                        let oom = local_container_oom_killed(&rank0_c).await;
                        rank0_bad = Some(format!(
                            "head rank0 容器异常退出（{}{}）",
                            s,
                            if oom { "，OOMKilled=true" } else { "" }
                        ));
                    } else if s.is_empty() {
                        rank0_bad = Some("head rank0 容器已不存在".to_string());
                    }
                }
                _ => {}
            }
            let mut rank1_bad: Option<String> = None;
            let st_cmd = format!(
                "{} ps -a --filter name={} --format '{{{{.Names}}}} {{{{.Status}}}}' 2>/dev/null",
                dk_c,
                sh_quote(&rank1_c)
            );
            match ssh_run(
                &node_c.ip,
                &node_c.ssh_user,
                node_c.ssh_port,
                key_ref,
                &st_cmd,
                Duration::from_secs(10),
            )
            .await
            {
                Ok((true, out, _)) => {
                    rank1_probe_fail = 0;
                    let s = out.trim();
                    if s.contains("Exited") || s.contains("Dead") {
                        let oom =
                            remote_container_oom_killed(&node_c, key_ref, &dk_c, &rank1_c).await;
                        rank1_bad = Some(format!(
                            "worker rank1 容器异常退出（{}{}）",
                            s,
                            if oom { "，OOMKilled=true" } else { "" }
                        ));
                    } else if s.is_empty() {
                        rank1_bad = Some("worker rank1 容器已不存在".to_string());
                    }
                }
                Ok((false, out, err)) => {
                    rank1_probe_fail += 1;
                    if rank1_probe_fail >= PROBE_FAIL_LIMIT {
                        let detail = if err.trim().is_empty() { out.trim() } else { err.trim() };
                        rank1_bad = Some(format!(
                            "worker rank1 状态探测失败（连续 {} 次 SSH 探测失败: {}）",
                            rank1_probe_fail, detail
                        ));
                    }
                }
                Err(e) => {
                    rank1_probe_fail += 1;
                    if rank1_probe_fail >= PROBE_FAIL_LIMIT {
                        rank1_bad = Some(format!(
                            "worker rank1 状态探测失败（连续 {} 次 SSH 探测失败: {}）",
                            rank1_probe_fail, e
                        ));
                    }
                }
            }
            if rank0_bad.is_none() && rank1_bad.is_none() {
                continue;
            }
            if app_c.st().take_stop_expected(&mid) {
                break;
            }
            let reason = rank1_bad
                .clone()
                .or(rank0_bad.clone())
                .unwrap_or_else(|| "容器异常退出".to_string());
            let mut detail = String::new();
            if let Some(r0) = &rank0_bad {
                detail.push_str(r0);
            }
            if let Some(r1) = &rank1_bad {
                if !detail.is_empty() {
                    detail.push('；');
                }
                detail.push_str(r1);
            }
            if detail.is_empty() {
                detail = reason.clone();
            }
            if rank0_bad.is_some() {
                let tail = local_container_logs_tail(&rank0_c).await;
                if !tail.is_empty() {
                    detail.push_str(&format!("；head 日志尾部：{}", tail));
                }
            }
            if rank1_bad.is_some() {
                let tail = remote_container_logs_tail(&node_c, key_ref, &dk_c, &rank1_c).await;
                if !tail.is_empty() {
                    detail.push_str(&format!("；worker 日志尾部：{}", tail));
                }
            }
            logger::write_log("ERROR", "TENSORFOLD", &format!("[{}] {}", mid, detail));
            logger::model_log(&app_c, &mid, "ERROR", "TENSORFOLD", &format!("[ERROR] {}", detail), "stderr");
            if rank1_bad.is_some() {
                let _ = crate::common::utils::platform::docker_cmd_tokio()
                    .args(["stop", "-t", "5", &rank0_c])
                    .output()
                    .await;
                let _ = crate::common::utils::platform::docker_cmd_tokio()
                    .args(["rm", "-f", &rank0_c])
                    .output()
                    .await;
            }
            if rank0_bad.is_some() {
                let _ = ssh_run(
                    &node_c.ip,
                    &node_c.ssh_user,
                    node_c.ssh_port,
                    key_ref,
                    &crate::common::ssh::stop_container_script(&rank1_c),
                    Duration::from_secs(15),
                )
                .await;
            }
            let _ = crate::common::utils::platform::docker_cmd_tokio()
                .args(["rm", "-f", &vision_c])
                .output()
                .await;
            let _ = ssh_run(
                &node_c.ip,
                &node_c.ssh_user,
                node_c.ssh_port,
                key_ref,
                &crate::common::ssh::stop_container_script(&vision_c),
                Duration::from_secs(15),
            )
            .await;
            abort_watchdog(&app_c);
            abort_tasks(&app_c);
            {
                let st = app_c.st();
                *st.running_process.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *st.running_model_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *st.running_port.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *st.running_container.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *st.running_engine.lock().unwrap_or_else(|e| e.into_inner()) = None;
                st.set_model_running(false);
            }
            let _ = app_c.emit(
                "model-stopped",
                serde_json::json!({ "model_id": mid, "reason": reason }),
            );
            break;
        }
    });
    if let Ok(mut g) = app.st().tensorfold_liveness.lock() {
        *g = Some(handle.abort_handle());
    }
}

async fn stop_remote_container_quiet(node: &NodeInfo, key: Option<&str>, container: &str) {
    let script = crate::common::ssh::stop_container_script(container);
    let _ = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &script,
        Duration::from_secs(15),
    )
    .await;
}

/// 停 vision（本机 + worker）、abort 看门狗与日志/存活任务、清空 `tensorfold_busy`。
pub(crate) async fn cleanup_tensorfold_sidecars(
    app: &Arc<Ctx>,
    mn: &MultiNodeArgs,
    key: Option<&str>,
) {
    let model_id = {
        let st = app.st();
        let mid = st
            .running_model_id
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_default();
        if !mid.is_empty() {
            mid
        } else {
            st.running_container
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_default()
                .strip_prefix("adm-tensorfold-")
                .and_then(|s| s.strip_suffix("-rank-0"))
                .unwrap_or("")
                .to_string()
        }
    };
    if !model_id.is_empty() {
        let vision = format!("adm-tensorfold-{}-vision", model_id);
        let _ = crate::common::utils::platform::docker_cmd_tokio()
            .args(["rm", "-f", &vision])
            .output()
            .await;
        for node in mn.nodes.iter().skip(1) {
            if node.is_self {
                continue;
            }
            stop_remote_container_quiet(node, key, &vision).await;
        }
    }
    abort_watchdog(app);
    abort_tasks(app);
    abort_liveness(app);
    if let Ok(mut g) = app.st().tensorfold_busy.lock() {
        *g = None;
    }
}

fn tensorfold_start_cancelled(app: &Arc<Ctx>, model_id: &str) -> bool {
    let st = app.st();
    let current = st
        .running_model_id
        .lock()
        .ok()
        .and_then(|g| g.clone());
    if current.as_deref() != Some(model_id) {
        return true;
    }
    st.stop_expected
        .lock()
        .ok()
        .map(|g| matches!(g.as_deref(), Some(k) if k.is_empty() || k == model_id))
        .unwrap_or(false)
}

fn ensure_tensorfold_start_active(app: &Arc<Ctx>, model_id: &str) -> Result<(), AppError> {
    if tensorfold_start_cancelled(app, model_id) {
        bail!("启动已取消（收到停止请求）");
    }
    Ok(())
}

fn clear_tensorfold_start_state(app: &Arc<Ctx>, model_id: &str) {
    let st = app.st();
    let ours = st
        .running_model_id
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .as_deref()
        == Some(model_id);
    if !ours {
        return;
    }
    *st.running_process.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *st.running_model_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *st.running_port.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *st.running_container.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *st.running_engine.lock().unwrap_or_else(|e| e.into_inner()) = None;
    st.set_model_running(false);
    let _ = st.take_stop_expected(model_id);
}

async fn rollback_tensorfold_start(app: &Arc<Ctx>, model_id: &str) {
    abort_watchdog(app);
    abort_liveness(app);
    abort_tasks(app);
    let rank0 = format!("adm-tensorfold-{}-rank-0", model_id);
    let rank1 = format!("adm-tensorfold-{}-rank-1", model_id);
    let vision = format!("adm-tensorfold-{}-vision", model_id);
    let _ = crate::common::utils::platform::docker_cmd_tokio()
        .args(["rm", "-f", &rank0, &rank1, &vision])
        .output()
        .await;
    if let Ok(settings) = crate::pages::settings::load_settings(app.clone()).await {
        let mn = settings.multi_node_args;
        let key_owned = non_empty_key(&mn);
        let key = key_owned.as_deref();
        for node in mn.nodes.iter().skip(1) {
            if node.is_self {
                continue;
            }
            stop_remote_container_quiet(node, key, &rank1).await;
            stop_remote_container_quiet(node, key, &vision).await;
        }
    }
}

/// 启动 TensorFold 双机模型（§5.3）：清残留 → 内存准入 → 看门狗 → vision → rank1 → rank0 →
/// 就绪轮询 → 冒烟（失败仅 WARN）→ 记录运行态；任一步 Err 全量回滚。
pub(crate) async fn start_tensorfold_dual_node(
    app: &Arc<Ctx>,
    state: &Arc<Ctx>,
    model_id: &str,
    params: LaunchParams,
    vllm_env: Option<&[String]>,
    engine_image: Option<&str>,
) -> Result<(), AppError> {
    if !cfg!(target_os = "linux") {
        bail!("仅支持 Linux DGX Spark");
    }
    match start_tensorfold_inner(app, state, model_id, &params, vllm_env, engine_image).await {
        Ok(()) => Ok(()),
        Err(e) => {
            rollback_tensorfold_start(app, model_id).await;
            clear_tensorfold_start_state(app, model_id);
            // 启动失败：发 step=6 error 事件，让刷新/切页后从 status 恢复「启动中」的客户端退出等待态
            emit_prepare(app, model_id, 6, "error", &e.to_string(), None);
            Err(e)
        }
    }
}

async fn start_tensorfold_inner(
    app: &Arc<Ctx>,
    state: &Arc<Ctx>,
    model_id: &str,
    launch: &LaunchParams,
    vllm_env: Option<&[String]>,
    engine_image: Option<&str>,
) -> Result<(), AppError> {
    let settings = crate::pages::settings::load_settings(app.clone()).await?;
    let mn = settings.multi_node_args;
    let node = worker_node(&mn)?.clone();
    let key_owned = non_empty_key(&mn);
    let key = key_owned.as_deref();
    {
        let busy = app.st().tensorfold_busy.lock().map_err(|e| e.to_string())?;
        if busy.is_some() {
            bail!("双机准备进行中，请稍候");
        }
    }
    let mut params = parse_params(vllm_env.unwrap_or(&[]))?;
    params.apply_launch_params(launch)?;
    let image = engine_image
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .ok_or_else(|| {
            AppError::msg(format!(
                "模型 {} 缺少镜像配置（engine_image 必填）",
                model_id
            ))
        })?;
    if mn.dist_init_port == 0 {
        bail!("多机 master 端口不能为 0");
    }
    if params.port == mn.dist_init_port {
        bail!(
            "模型服务端口 ({}) 与多机 master 端口 dist_init_port({}) 冲突，请修改设置页端口或 master 端口",
            params.port,
            mn.dist_init_port
        );
    }
    let data_dir = crate::common::config::data_dir()?;
    let layout = TensorfoldLayout::new(&data_dir, model_id, params.context);
    for d in [
        &layout.state_dir,
        &layout.prepared_dir,
        &layout.sessions_dir,
        &layout.cache_dir,
    ] {
        std::fs::create_dir_all(d)?;
    }
    set_mode(&layout.state_dir, 0o700)?;
    if params.vision {
        std::fs::create_dir_all(&layout.vision_dir)?;
    }

    // 1. 镜像：本机缺失时按内置 model.json 的 engine_image 从 registry 拉取
    // （与 prepare 步骤 1 同一策略；已存在则跳过，不重复 pull）
    if image_ident_local(&image).await == "missing" {
        emit_prepare_run(
            app,
            model_id,
            6,
            &format!("本机缺少镜像，拉取 {}", image),
            None,
            None,
        );
        pull_tensorfold_image(app, model_id, &image).await?;
        if image_ident_local(&image).await == "missing" {
            bail!(
                "镜像 {} 拉取后仍不存在：请检查镜像地址 / 网络 / registry 凭证",
                image
            );
        }
    }

    // 2. 指纹校验
    emit_prepare_run(app, model_id, 6, "校验准备指纹与双机镜像", None, None);
    let fp = compute_current_fingerprint(&layout, &params, &mn, model_id, &image).await;
    let saved = std::fs::read_to_string(&layout.prepared_state)
        .ok()
        .map(|s| s.trim().to_string());
    if saved.as_deref() != Some(fp.as_str()) {
        bail!("启动前准备未完成（prepared 指纹未就绪或不匹配），请重新点击「启动」自动准备");
    }

    // 3. 镜像预检（worker 必须与 head 一致）
    let local_ident = image_ident_local(&image).await;
    let dk = remote_sudo_docker_prefix(&node, key, Duration::from_secs(15)).await;
    let worker_ident = image_ident_worker(&node, key, &dk, &image).await;
    if worker_ident == "missing" {
        bail!(
            "worker 节点缺少镜像 {}，请重新点击「启动」自动准备同步镜像",
            image
        );
    }
    if worker_ident != local_ident {
        bail!(
            "worker 节点镜像 {} 与本机不一致，请重新点击「启动」自动准备同步镜像",
            image
        );
    }
    emit_prepare_run(app, model_id, 6, "同步运行配置与密钥文件", None, None);
    let mut remote_dirs = vec![
        r_state(&node),
        r_engram_r1_dir(&node),
        r_assets_dir(&node, model_id, params.context),
        format!("{}/prepared-{}", r_cache(&node), model_id),
        format!("{}/sessions-{}", r_cache(&node), model_id),
        format!("{}/cache-{}", r_cache(&node), model_id),
    ];
    if params.vision && params.vision_on_worker {
        remote_dirs.push(format!("{}/vision", r_cache(&node)));
    }
    ssh_mkdir(&node, key, &remote_dirs).await?;
    let _ = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &format!("chmod 700 {}", sh_quote(&r_state(&node))),
        Duration::from_secs(10),
    )
    .await;

    // 4. 小文件：seccomp / rank-secret / vision
    write_local_file(&layout.seccomp_path, SECCOMP_JSON.as_bytes(), 0o600)?;
    ssh_write_file(
        &node,
        key,
        &format!("{}/seccomp-io-uring.json", r_state(&node)),
        SECCOMP_JSON.as_bytes(),
        "600",
    )
    .await?;
    let secret_content: Vec<u8> = if layout.rank_secret_path.is_file() {
        std::fs::read(&layout.rank_secret_path)
            .map_err(|e| AppError::msg(format!("读取 rank-secret 失败: {}", e)))?
    } else {
        use base64::Engine as _;
        use rand::RngCore;
        let mut raw = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut raw);
        let enc = base64::engine::general_purpose::STANDARD.encode(raw);
        let bytes = enc.into_bytes();
        write_local_file(&layout.rank_secret_path, &bytes, 0o600)?;
        bytes
    };
    set_mode(&layout.rank_secret_path, 0o600)?;
    ssh_write_file(
        &node,
        key,
        &format!("{}/rank-secret", r_state(&node)),
        &secret_content,
        "600",
    )
    .await?;
    if params.vision {
        for (rel, content) in VISION_FILES {
            write_local_file(&layout.vision_dir.join(rel), content.as_bytes(), 0o644)?;
        }
        if params.vision_on_worker {
            let base = format!("{}/vision", r_cache(&node));
            let rel_dirs: Vec<String> = VISION_FILES
                .iter()
                .filter_map(|(rel, _)| rel.rsplit_once('/').map(|(d, _)| format!("{}/{}", base, d)))
                .collect();
            ssh_mkdir(&node, key, &rel_dirs).await?;
            for (rel, content) in VISION_FILES {
                ssh_write_file(
                    &node,
                    key,
                    &format!("{}/{}", base, rel),
                    content.as_bytes(),
                    "644",
                )
                .await?;
            }
        }
    }

    // 5. 链路探测（主轨失败 Err；第二轨不可达仅 WARN 降级单轨）
    emit_prepare_run(app, model_id, 6, "探测 RoCE 双轨链路", None, None);
    let link = detect_link(
        app,
        model_id,
        &mn,
        key,
        &params.fabric_peer,
        mn.dual_rail,
        true,
    )
    .await
    .map_err(|e| AppError::msg(format!("{}；请检查 CX7 线 / 光口 IP / FABRIC_PEER", e)))?;
    let served_name = params.served_name(model_id);

    let rank0 = format!("adm-tensorfold-{}-rank-0", model_id);
    let rank1 = format!("adm-tensorfold-{}-rank-1", model_id);
    let vision_name = format!("adm-tensorfold-{}-vision", model_id);

    // 6. 清残留容器（先于端口检查：上次崩溃/被杀残留的同名容器可能仍占端口）
    emit_prepare_run(app, model_id, 6, "清理残留容器", None, None);
    let _ = crate::common::utils::platform::docker_cmd_tokio()
        .args(["rm", "-f", &rank0, &rank1, &vision_name])
        .output()
        .await;
    let clean_remote = format!(
        "{} rm -f {} {} {} >/dev/null 2>&1 || true",
        dk,
        sh_quote(&rank0),
        sh_quote(&rank1),
        sh_quote(&vision_name)
    );
    let _ = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &clean_remote,
        Duration::from_secs(20),
    )
    .await;

    // 7. 端口检查
    emit_prepare_run(app, model_id, 6, "检查端口占用", None, None);
    if std::net::TcpListener::bind(("0.0.0.0", params.port)).is_err() {
        bail!(
            "端口 {} 已被占用，请先释放该端口或在设置页更换监听端口",
            params.port
        );
    }
    if std::net::TcpListener::bind(("0.0.0.0", mn.dist_init_port)).is_err() {
        bail!(
            "多机 master 端口 {} 已被占用，请在设置页更换 master 端口",
            mn.dist_init_port
        );
    }
    if params.vision {
        if params.vision_on_worker {
            let chk = format!(
                "ss -ltn 2>/dev/null | awk '{{print $4}}' | grep -q ':{}$' && echo OCCUPIED || echo FREE",
                VISION_PORT
            );
            let (_, out, _) = ssh_run(
                &node.ip,
                &node.ssh_user,
                node.ssh_port,
                key,
                &chk,
                Duration::from_secs(10),
            )
            .await?;
            if out.contains("OCCUPIED") {
                bail!("worker 节点 vision 端口 {} 已被占用，请先释放", VISION_PORT);
            }
        } else if std::net::TcpListener::bind(("127.0.0.1", VISION_PORT)).is_err() {
            bail!("vision 端口 {} 已被占用，请先释放", VISION_PORT);
        }
    }

    // 发布「启动中」运行态：供 stop_model（取消启动）与 ADM 退出清理在就绪等待期间也能停止并清理容器；
    // 后续任一步失败时由 start_tensorfold_dual_node 回滚并清除。
    {
        let st = state.st();
        *st.running_process.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::process::id());
        *st.running_model_id.lock().unwrap_or_else(|e| e.into_inner()) = Some(model_id.to_string());
        *st.running_port.lock().unwrap_or_else(|e| e.into_inner()) = Some(params.port);
        *st.running_container.lock().unwrap_or_else(|e| e.into_inner()) = Some(rank0.clone());
        *st.running_engine.lock().unwrap_or_else(|e| e.into_inner()) = Some("tensorfold".to_string());
        st.set_model_running(true);
    }

    // 8. 内存准入（两台 MemAvailable ≥ MIN_AVAIL_GIB，每 2s 重试至 120s）
    emit_prepare_run(app, model_id, 6, "检查两机可用内存", None, None);
    let min_avail = params.min_avail_gib;
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(MIN_AVAIL_WAIT_S);
    let mut mem_probe_fail: u32 = 0;
    loop {
        ensure_tensorfold_start_active(app, model_id)?;
        let head_avail = head_mem_available_gib().ok_or_else(|| {
            AppError::msg("读取本机可用内存失败（/proc/meminfo 缺少 MemAvailable）")
        })?;
        let worker_avail = match worker_mem_available_gib(&node, key).await {
            Ok(v) => {
                mem_probe_fail = 0;
                v
            }
            Err(e) => {
                mem_probe_fail += 1;
                if mem_probe_fail >= PROBE_FAIL_LIMIT {
                    bail!(
                        "查询 worker {} 可用内存失败（连续 {} 次 SSH 探测失败）: {}",
                        node.ip,
                        mem_probe_fail,
                        e
                    );
                }
                tf_log(
                    app,
                    model_id,
                    "WARN",
                    &format!(
                        "查询 worker {} 可用内存失败（{}/{}），稍后重试: {}",
                        node.ip, mem_probe_fail, PROBE_FAIL_LIMIT, e
                    ),
                );
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };
        if head_avail >= min_avail && worker_avail >= min_avail {
            break;
        }
        if std::time::Instant::now() >= wait_deadline {
            bail!(
                "内存准入不足（要求两台 MemAvailable ≥ {} GiB；当前 head {:.1} GiB / worker {:.1} GiB）：请停止其它占用内存的容器/进程，或调低清单 POOL_TOKENS，或设 VISION_ON_WORKER=1",
                min_avail,
                head_avail,
                worker_avail
            );
        }
        tf_log(
            app,
            model_id,
            "INFO",
            &format!(
                "等待内存回落：head {:.1} GiB / worker {:.1} GiB（门槛 {} GiB）",
                head_avail, worker_avail, min_avail
            ),
        );
        emit_prepare_run(
            app,
            model_id,
            6,
            &format!(
                "等待内存回落（head {:.1} / worker {:.1} GiB，门槛 {} GiB）",
                head_avail, worker_avail, min_avail
            ),
            None,
            None,
        );
        tokio::time::sleep(Duration::from_secs(2)).await;
    }

    // 9. 看门狗
    ensure_tensorfold_start_active(app, model_id)?;
    spawn_watchdog(app, model_id, &node, key, &dk, &rank0, &rank1, &params);

    // 10. vision sidecar
    let vision_bind = if params.vision_on_worker {
        link.worker_addr.clone()
    } else {
        "127.0.0.1".to_string()
    };
    let vision_addr_env: Option<String> = if params.vision {
        ensure_tensorfold_start_active(app, model_id)?;
        emit_prepare_run(app, model_id, 6, "启动视觉 sidecar", None, None);
        let model_dir_host = if params.vision_on_worker {
            r_model_dir(&node, model_id)
        } else {
            layout.model_dir.to_string_lossy().to_string()
        };
        let vision_dir_host = if params.vision_on_worker {
            format!("{}/vision", r_cache(&node))
        } else {
            layout.vision_dir.to_string_lossy().to_string()
        };
        let vargs = build_vision_docker_args(
            &vision_name,
            &params,
            &model_dir_host,
            &vision_dir_host,
            &vision_bind,
            &image,
        );
        if params.vision_on_worker {
            let remote_cmd = format!(
                "{} {}",
                dk,
                vargs
                    .iter()
                    .map(|a| sh_quote(a))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            let (ok, _out, err) = ssh_run(
                &node.ip,
                &node.ssh_user,
                node.ssh_port,
                key,
                &remote_cmd,
                Duration::from_secs(60),
            )
            .await?;
            if !ok {
                let tail = remote_container_logs_tail(&node, key, &dk, &vision_name).await;
                bail!(
                    "vision sidecar 启动失败（worker {}）: {}{}",
                    node.ip,
                    err,
                    tail
                );
            }
        } else {
            let mut cmd = crate::common::utils::platform::docker_cmd_tokio();
            cmd.args(&vargs);
            let out = cmd
                .output()
                .await
                .map_err(|e| AppError::msg(format!("启动 vision sidecar 失败: {}", e)))?;
            if !out.status.success() {
                let tail = local_container_logs_tail(&vision_name).await;
                bail!(
                    "vision sidecar 启动失败: {}{}",
                    String::from_utf8_lossy(&out.stderr).trim(),
                    tail
                );
            }
        }
        emit_prepare_run(app, model_id, 6, "等待视觉 sidecar 就绪", None, None);
        let deadline = std::time::Instant::now() + VISION_WAIT;
        let mut listening = false;
        let mut vision_probe_fail: u32 = 0;
        loop {
            ensure_tensorfold_start_active(app, model_id)?;
            if params.vision_on_worker {
                let chk = format!(
                    "ss -ltn 2>/dev/null | awk '{{print $4}}' | grep -q ':{}$' && echo LISTEN || echo NOPE",
                    VISION_PORT
                );
                match ssh_run(
                    &node.ip,
                    &node.ssh_user,
                    node.ssh_port,
                    key,
                    &chk,
                    Duration::from_secs(10),
                )
                .await
                {
                    Ok((true, out, _)) => {
                        vision_probe_fail = 0;
                        if out.contains("LISTEN") {
                            listening = true;
                            break;
                        }
                    }
                    Ok((false, out, err)) => {
                        vision_probe_fail += 1;
                        if vision_probe_fail >= PROBE_FAIL_LIMIT {
                            let detail = if err.trim().is_empty() { out.trim() } else { err.trim() };
                            bail!(
                                "无法检查 worker vision 容器监听状态（连续 {} 次 SSH 探测失败）: {}",
                                vision_probe_fail,
                                detail
                            );
                        }
                    }
                    Err(e) => {
                        vision_probe_fail += 1;
                        if vision_probe_fail >= PROBE_FAIL_LIMIT {
                            bail!(
                                "无法检查 worker vision 容器监听状态（连续 {} 次 SSH 探测失败）: {}",
                                vision_probe_fail,
                                e
                            );
                        }
                    }
                }
            } else if std::net::TcpStream::connect_timeout(
                &std::net::SocketAddr::from(([127, 0, 0, 1], VISION_PORT)),
                Duration::from_secs(1),
            )
            .is_ok()
            {
                listening = true;
                break;
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            if params.vision_on_worker {
                let st_cmd = format!(
                    "{} ps -a --filter name={} --format '{{{{.Status}}}}' 2>/dev/null",
                    dk,
                    sh_quote(&vision_name)
                );
                if let Ok((_, st, _)) = ssh_run(
                    &node.ip,
                    &node.ssh_user,
                    node.ssh_port,
                    key,
                    &st_cmd,
                    Duration::from_secs(10),
                )
                .await
                {
                    if st.contains("Exited") || st.contains("Dead") {
                        break;
                    }
                }
            } else if let Ok((true, st, _)) = docker_local(
                &[
                    "ps",
                    "-a",
                    "--filter",
                    &format!("name={}", vision_name),
                    "--format",
                    "{{.Status}}",
                ],
                Duration::from_secs(10),
            )
            .await
            {
                if st.contains("Exited") || st.contains("Dead") {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        if !listening {
            let tail = if params.vision_on_worker {
                remote_container_logs_tail(&node, key, &dk, &vision_name).await
            } else {
                local_container_logs_tail(&vision_name).await
            };
            bail!(
                "vision sidecar 未在 {}s 内监听 {} 端口{}",
                VISION_WAIT.as_secs(),
                VISION_PORT,
                tail
            );
        }
        tf_log(
            app,
            model_id,
            "INFO",
            &format!("vision sidecar 已就绪（监听 {}:{}）", vision_bind, VISION_PORT),
        );
        Some(format!("{}:{}", vision_bind, VISION_PORT))
    } else {
        None
    };

    // 11. 先起 rank1（worker），再起 rank0（head）
    let head_envs = build_rank_env(&params, &mn, &link, 0, vision_addr_env.as_deref());
    let worker_envs = build_rank_env(&params, &mn, &link, 1, vision_addr_env.as_deref());
    let worker_model_dir = r_model_dir(&node, model_id);
    let worker_cache = r_cache(&node);
    let worker_assets = r_assets_dir(&node, model_id, params.context);
    let worker_engram = r_engram_r1_dir(&node);
    let worker_prepared = format!("{}/prepared-{}", worker_cache, model_id);
    let worker_sessions = format!("{}/sessions-{}", worker_cache, model_id);
    let worker_runtime_cache = format!("{}/cache-{}", worker_cache, model_id);
    let worker_state = r_state(&node);
    let rank1_args = build_rank_docker_args(
        &rank1,
        &image,
        &worker_model_dir,
        &worker_engram,
        &worker_assets,
        &worker_prepared,
        &worker_sessions,
        &worker_runtime_cache,
        &format!("{}/seccomp-io-uring.json", worker_state),
        &format!("{}/rank-secret", worker_state),
        &worker_envs,
        &svec(&["tf-dsv41", "follow", "/model", "/assets"]),
    );
    let remote_run_cmd = format!(
        "{} {}",
        dk,
        rank1_args
            .iter()
            .map(|a| sh_quote(a))
            .collect::<Vec<_>>()
            .join(" ")
    );
    ensure_tensorfold_start_active(app, model_id)?;
    emit_prepare_run(app, model_id, 6, "启动 worker rank 1 容器", None, None);
    let (ok, out, err) = ssh_run(
        &node.ip,
        &node.ssh_user,
        node.ssh_port,
        key,
        &remote_run_cmd,
        Duration::from_secs(60),
    )
    .await
    .map_err(|e| AppError::msg(format!("worker rank1 启动命令执行失败: {}", e)))?;
    if !ok || out.trim().is_empty() {
        bail!(
            "worker rank1 容器启动失败: {}",
            if err.trim().is_empty() {
                out.trim()
            } else {
                err.trim()
            }
        );
    }
    tf_log(
        app,
        model_id,
        "INFO",
        &format!("已启动 worker rank1 容器 {}（docker run -d）", rank1),
    );

    ensure_tensorfold_start_active(app, model_id)?;
    let head_args = build_rank_docker_args(
        &rank0,
        &image,
        &layout.model_dir.to_string_lossy(),
        &layout.engram_r0_dir.to_string_lossy(),
        &layout.assets_dir.to_string_lossy(),
        &layout.prepared_dir.to_string_lossy(),
        &layout.sessions_dir.to_string_lossy(),
        &layout.cache_dir.to_string_lossy(),
        &layout.seccomp_path.to_string_lossy(),
        &layout.rank_secret_path.to_string_lossy(),
        &head_envs,
        &rank0_command(&params, model_id),
    );
    emit_prepare_run(app, model_id, 6, "启动 head rank 0 容器", None, None);
    let mut c0 = crate::common::utils::platform::docker_cmd_tokio();
    c0.args(&head_args);
    let o0 = c0
        .output()
        .await
        .map_err(|e| AppError::msg(format!("head rank0 容器启动失败: {}", e)))?;
    if !o0.status.success() {
        bail!(
            "head rank0 容器启动失败: {}",
            String::from_utf8_lossy(&o0.stderr).trim()
        );
    }
    tf_log(
        app,
        model_id,
        "INFO",
        &format!("已启动 head rank0 容器 {}（docker run -d）", rank0),
    );
    tf_log(
        app,
        model_id,
        "INFO",
        &format!(
            "双机链路：head {}（{}）rails={:?} <-> worker {}（{}）rails={:?}；{}",
            link.head_addr,
            link.head_dev,
            link.head_rails,
            link.worker_addr,
            link.worker_dev,
            link.worker_rails,
            if link.detail.is_empty() {
                "无告警".to_string()
            } else {
                link.detail.clone()
            }
        ),
    );

    // 12. 就绪等待（GET /v1/models 200；上限 2400s；同时检查两容器非 Exited/Dead）
    emit_prepare_run(app, model_id, 6, "等待模型加载就绪（加载权重与初始化图）", None, None);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| AppError::msg(format!("创建 HTTP 客户端失败: {}", e)))?;
    let url = format!("http://127.0.0.1:{}/v1/models", params.port);
    let ready_deadline = std::time::Instant::now() + WAIT_TIMEOUT;
    let wait_started = std::time::Instant::now();
    let mut last_note: u64 = 0;
    let mut rank0_probe_fail: u32 = 0;
    let mut rank1_probe_fail: u32 = 0;
    loop {
        ensure_tensorfold_start_active(app, model_id)?;
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status() == reqwest::StatusCode::OK {
                break;
            }
        }
        match docker_local(
            &[
                "ps",
                "-a",
                "--filter",
                &format!("name={}", rank0),
                "--format",
                "{{.Names}} {{.Status}}",
            ],
            Duration::from_secs(10),
        )
        .await
        {
            Ok((true, out, _)) => {
                rank0_probe_fail = 0;
                let s = out.trim();
                if s.contains("Exited") || s.contains("Dead") || s.is_empty() {
                    let tail = local_container_logs_tail(&rank0).await;
                    bail!(
                        "head rank0 容器异常退出（等待就绪阶段{}）{}",
                        if s.is_empty() { "，容器不存在" } else { "" },
                        tail
                    );
                }
            }
            Ok((false, out, err)) => {
                rank0_probe_fail += 1;
                if rank0_probe_fail >= PROBE_FAIL_LIMIT {
                    let detail = if err.trim().is_empty() { out.trim() } else { err.trim() };
                    bail!(
                        "无法检查 head rank0 容器状态（连续 {} 次 docker 探测失败）: {}",
                        rank0_probe_fail,
                        detail
                    );
                }
            }
            Err(e) => {
                rank0_probe_fail += 1;
                if rank0_probe_fail >= PROBE_FAIL_LIMIT {
                    bail!(
                        "无法检查 head rank0 容器状态（连续 {} 次 docker 探测失败）: {}",
                        rank0_probe_fail,
                        e
                    );
                }
            }
        }
        let st_cmd = format!(
            "{} ps -a --filter name={} --format '{{{{.Names}}}} {{{{.Status}}}}' 2>/dev/null",
            dk,
            sh_quote(&rank1)
        );
        match ssh_run(
            &node.ip,
            &node.ssh_user,
            node.ssh_port,
            key,
            &st_cmd,
            Duration::from_secs(10),
        )
        .await
        {
            Ok((true, out, _)) => {
                rank1_probe_fail = 0;
                let s = out.trim();
                if s.contains("Exited") || s.contains("Dead") || s.is_empty() {
                    let t1 = remote_container_logs_tail(&node, key, &dk, &rank1).await;
                    let t0 = local_container_logs_tail(&rank0).await;
                    bail!(
                        "worker rank1 容器异常退出（等待就绪阶段{}）{}{}",
                        if s.is_empty() { "，容器不存在" } else { "" },
                        t1,
                        t0
                    );
                }
            }
            Ok((false, out, err)) => {
                rank1_probe_fail += 1;
                if rank1_probe_fail >= PROBE_FAIL_LIMIT {
                    let detail = if err.trim().is_empty() { out.trim() } else { err.trim() };
                    bail!(
                        "无法检查 worker rank1 容器状态（连续 {} 次 SSH 探测失败）: {}",
                        rank1_probe_fail,
                        detail
                    );
                }
            }
            Err(e) => {
                rank1_probe_fail += 1;
                if rank1_probe_fail >= PROBE_FAIL_LIMIT {
                    bail!(
                        "无法检查 worker rank1 容器状态（连续 {} 次 SSH 探测失败）: {}",
                        rank1_probe_fail,
                        e
                    );
                }
            }
        }
        let waited = wait_started.elapsed().as_secs();
        if waited >= last_note + 60 {
            last_note = waited;
            tf_log(
                app,
                model_id,
                "INFO",
                &format!(
                    "等待 /v1/models 就绪（已等待 {}s，上限 {}s）",
                    waited,
                    WAIT_TIMEOUT.as_secs()
                ),
            );
        }
        if std::time::Instant::now() >= ready_deadline {
            let t0 = local_container_logs_tail(&rank0).await;
            let t1 = remote_container_logs_tail(&node, key, &dk, &rank1).await;
            bail!(
                "等待模型就绪超时（{}s）：http://127.0.0.1:{}/v1/models 未返回 200{}{}",
                WAIT_TIMEOUT.as_secs(),
                params.port,
                t0,
                t1
            );
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    ensure_tensorfold_start_active(app, model_id)?;
    tf_log(
        app,
        model_id,
        "INFO",
        &format!(
            "模型 API 就绪：http://127.0.0.1:{}/v1/models 返回 200",
            params.port
        ),
    );

    // 13. 冒烟（失败仅 WARN，不回滚：D9）
    emit_prepare_run(app, model_id, 6, "执行冒烟测试（17×23）", None, None);
    let smoke_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| AppError::msg(format!("创建 HTTP 客户端失败: {}", e)))?;
    let smoke_body = serde_json::json!({
        "model": served_name,
        "max_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [ { "role": "user", "content": "What is 17 * 23? Reply with the number only." } ],
    });
    match smoke_client
        .post(format!("http://127.0.0.1:{}/v1/chat/completions", params.port))
        .json(&smoke_body)
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let content = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("choices")
                        .and_then(|c| c.get(0))
                        .and_then(|c| c.get("message"))
                        .and_then(|m| m.get("content"))
                        .and_then(|s| s.as_str())
                        .map(|s| s.trim().to_string())
                });
            match content {
                Some(s) if !s.is_empty() => {
                    let brief: String = s.replace('\n', " ").chars().take(80).collect();
                    tf_log(
                        app,
                        model_id,
                        "INFO",
                        &format!("冒烟测试通过：17*23 → {}", brief),
                    );
                }
                _ => {
                    let msg = format!(
                        "冒烟测试失败（保持运行，不回滚）：HTTP {} 响应未包含非空 choices[0].message.content：{}",
                        status,
                        text.chars().take(300).collect::<String>()
                    );
                    logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
                    tf_log(app, model_id, "WARN", &msg);
                }
            }
        }
        Err(e) => {
            let msg = format!("冒烟测试失败（保持运行，不回滚）：{}", e);
            logger::write_log("WARN", "TENSORFOLD", &format!("[{}] {}", model_id, msg));
            tf_log(app, model_id, "WARN", &msg);
        }
    }

    ensure_tensorfold_start_active(app, model_id)?;

    // 14. 日志转发任务 + 存活监控任务 + model-started（运行态已在拉起容器前发布）
    spawn_log_tasks(
        app,
        model_id,
        &node,
        key,
        &dk,
        &rank0,
        &rank1,
        &vision_name,
        params.vision_on_worker,
    );
    spawn_liveness_task(app, model_id, &node, key, &dk, &rank0, &rank1, &vision_name);
    if ensure_tensorfold_start_active(app, model_id).is_err() {
        // 收尾窗口内收到停止请求：撤下刚启动的任务并走回滚（rollback 会 abort 任务并删容器）
        abort_tasks(app);
        abort_liveness(app);
        bail!("启动已取消（收到停止请求）");
    }
    // 启动即将完成：先结束 `start_in_progress`（StartGuard Drop 时幂等），
    // 保证 model-started 事件发出后 get_model_status 立即返回 running 而非 starting
    state.st().end_start();
    state.st().bump_model_generation();
    emit_prepare(app, model_id, 6, "done", "", None);
    let _ = app.emit(
        "model-started",
        serde_json::json!({ "model_id": model_id, "port": params.port }),
    );
    tf_log(
        app,
        model_id,
        "INFO",
        &format!(
            "TensorFold 双机模型已启动：{}，API http://<head>:{}",
            served_name, params.port
        ),
    );
    Ok(())
}

// ===== 单测 =====

#[cfg(test)]
mod tests {
    use super::*;

    fn env_map(env: &[String]) -> std::collections::HashMap<String, String> {
        env.iter()
            .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
            .collect()
    }

    #[test]
    fn parse_params_defaults() {
        let p = parse_params(&[]).unwrap();
        assert_eq!(p.context, 1048576);
        assert_eq!(p.pool_tokens, 1572864);
        assert_eq!(p.parallel, 4);
        assert_eq!(p.max_tokens, 32768);
        assert!(p.thinking);
        assert_eq!(p.reasoning_effort, "high");
        assert!(p.drafts);
        assert!(!p.kv_split);
        assert_eq!(p.expert_topp, "0.85");
        assert!(p.vision);
        assert!(!p.vision_on_worker);
        assert_eq!(p.vision_max_images, 50);
        assert_eq!(p.vision_max_rows, 40000);
        assert_eq!(p.port, 8888);
        assert_eq!(p.served_name, "");
        assert_eq!(p.fabric_peer, "");
        assert_eq!(p.min_avail_gib, 110.0);
        assert_eq!(p.memguard_gib, 0.5);
        assert_eq!(p.memguard_hold_s, 4);
        assert_eq!(p.memguard_hard_gib, 0.25);
        assert_eq!(p.floor_gib, 3.5);
        assert_eq!(p.floor_hard_gib, 2.0);
        assert_eq!(p.serve_dip_gib, 2.0);
        assert!(p.passthrough.is_empty());
    }

    #[test]
    fn launch_params_override_port_and_context() {
        let mut p =
            parse_params(&["CONTEXT=1048576".to_string(), "PORT=8888".to_string()]).unwrap();
        let launch = LaunchParams {
            ctx_size: Some(131072),
            port: Some(9123),
            host: None,
        };
        p.apply_launch_params(&launch).unwrap();
        assert_eq!(p.port, 9123);
        assert_eq!(p.context, 131072);

        // 缺省 / 0：端口回落设置页默认 8000，上下文保留清单值
        let mut q =
            parse_params(&["CONTEXT=65536".to_string(), "PORT=9001".to_string()]).unwrap();
        q.apply_launch_params(&LaunchParams::default()).unwrap();
        assert_eq!(q.port, 8000);
        assert_eq!(q.context, 65536);
        let mut q2 = parse_params(&[]).unwrap();
        q2.apply_launch_params(&LaunchParams {
            ctx_size: Some(0),
            port: Some(0),
            host: None,
        })
        .unwrap();
        assert_eq!(q2.port, 8000);
        assert_eq!(q2.context, 1048576);

        // 超过上限报错
        let mut r = parse_params(&[]).unwrap();
        assert!(r
            .apply_launch_params(&LaunchParams {
                ctx_size: Some(2_000_000),
                port: None,
                host: None,
            })
            .is_err());

        // 非 256 整数倍（上游 @divExact(limit, 256) 会 panic）在进入 prepare/启动前报错
        let mut s = parse_params(&[]).unwrap();
        assert!(s
            .apply_launch_params(&LaunchParams {
                ctx_size: Some(1_000_000),
                port: None,
                host: None,
            })
            .is_err());
        assert_eq!(s.context, 1048576);
        let mut u = parse_params(&["CONTEXT=512".to_string(), "KV_SPLIT=1".to_string()]).unwrap();
        assert!(u
            .apply_launch_params(&LaunchParams {
                ctx_size: Some(768),
                port: None,
                host: None,
            })
            .is_err());
        assert!(u
            .apply_launch_params(&LaunchParams {
                ctx_size: Some(1024),
                port: None,
                host: None,
            })
            .is_ok());
    }

    #[test]
    fn parse_params_whitelist_overrides() {
        let lines: Vec<String> = [
            "CONTEXT=65536",
            "POOL_TOKENS=131072",
            "PARALLEL=1",
            "MAX_TOKENS=1024",
            "THINKING=0",
            "REASONING_EFFORT=medium",
            "DRAFTS=0",
            "KV_SPLIT=1",
            "EXPERT_TOPP=",
            "VISION=0",
            "VISION_ON_WORKER=1",
            "VISION_MAX_IMAGES=8",
            "VISION_MAX_ROWS=1000",
            "PORT=9001",
            "SERVED_NAME=foo",
            "FABRIC_PEER=10.0.0.9",
            "MIN_AVAIL_GIB=64",
            "MEMGUARD_GIB=1.5",
            "MEMGUARD_HOLD_S=9",
            "MEMGUARD_HARD_GIB=0.5",
            "FLOOR_GIB=4",
            "FLOOR_HARD_GIB=1.5",
            "SERVE_DIP_GIB=2.25",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p = parse_params(&lines).unwrap();
        assert_eq!(p.context, 65536);
        assert_eq!(p.pool_tokens, 131072);
        assert_eq!(p.parallel, 1);
        assert_eq!(p.max_tokens, 1024);
        assert!(!p.thinking);
        assert_eq!(p.reasoning_effort, "medium");
        assert!(!p.drafts);
        assert!(p.kv_split);
        assert_eq!(p.expert_topp, "");
        assert!(!p.vision);
        assert!(p.vision_on_worker);
        assert_eq!(p.vision_max_images, 8);
        assert_eq!(p.vision_max_rows, 1000);
        assert_eq!(p.port, 9001);
        assert_eq!(p.served_name, "foo");
        assert_eq!(p.fabric_peer, "10.0.0.9");
        assert_eq!(p.min_avail_gib, 64.0);
        assert_eq!(p.memguard_gib, 1.5);
        assert_eq!(p.memguard_hold_s, 9);
        assert_eq!(p.memguard_hard_gib, 0.5);
        assert_eq!(p.floor_gib, 4.0);
        assert_eq!(p.floor_hard_gib, 1.5);
        assert_eq!(p.serve_dip_gib, 2.25);
    }

    #[test]
    fn parse_params_rejects_invalid_values() {
        let one = |line: &str| parse_params(&[line.to_string()]);
        assert!(one("CONTEXT=0").is_err());
        assert!(one("CONTEXT=1048577").is_err());
        assert!(one("CONTEXT=abc").is_err());
        // TensorFold KV 池按 256 token 分页：上游 @divExact(limit, 256) 要求整数倍
        assert!(one("CONTEXT=1000000").is_err());
        assert!(one("CONTEXT=256").is_ok());
        assert!(parse_params(&["CONTEXT=256".to_string(), "KV_SPLIT=1".to_string()]).is_err());
        assert!(parse_params(&["CONTEXT=512".to_string(), "KV_SPLIT=1".to_string()]).is_ok());
        assert!(one("PARALLEL=17").is_err());
        assert!(one("PARALLEL=0").is_err());
        assert!(one("THINKING=2").is_err());
        assert!(one("REASONING_EFFORT=ultra").is_err());
        assert!(one("DRAFTS=yes").is_err());
        assert!(one("KV_SPLIT=2").is_err());
        assert!(one("EXPERT_TOPP=1.5").is_err());
        assert!(one("EXPERT_TOPP=abc").is_err());
        assert!(one("VISION=on").is_err());
        assert!(one("PORT=0").is_err());
        assert!(one("PORT=70000").is_err());
        assert!(one("SERVED_NAME=  ").is_err());
        assert!(one("MIN_AVAIL_GIB=abc").is_err());
        // 每行必须 KEY=VALUE
        assert!(parse_params(&["NOT_A_PAIR".to_string()]).is_err());
        // 未知 KEY 报错文案包含 KEY
        let err = one("FOO=1").unwrap_err().to_string();
        assert!(err.contains("未知 vllm_env 参数: FOO"), "{}", err);
    }

    #[test]
    fn parse_params_passthrough_and_conflict() {
        let p = parse_params(&[
            "TF_DSV41_EXTRA_KNOB=7".to_string(),
            "TF_TP_CUSTOM=abc".to_string(),
            "NCCL_DEBUG=TRACE".to_string(),
        ])
        .unwrap();
        assert_eq!(p.passthrough.len(), 3);
        assert!(p.passthrough.contains(&"TF_DSV41_EXTRA_KNOB=7".to_string()));
        assert!(p.passthrough.contains(&"NCCL_DEBUG=TRACE".to_string()));

        // 与白名单派生 env 名冲突 → 报错
        let err = parse_params(&["TF_DSV41_CONTEXT=1".to_string()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("TF_DSV41_CONTEXT"), "{}", err);
        assert!(parse_params(&["NCCL_SOCKET_IFNAME=eth0".to_string()]).is_ok());
        // 非白名单且非透传前缀的 KEY 仍报错
        assert!(parse_params(&["TF_OTHER=1".to_string()]).is_err());
    }

    #[test]
    fn parse_params_duplicate_last_wins() {
        let p = parse_params(&[
            "CONTEXT=65536".to_string(),
            "CONTEXT=131072".to_string(),
        ])
        .unwrap();
        assert_eq!(p.context, 131072);
    }

    #[test]
    fn build_engine_env_baseline_and_derived() {
        let mut p = parse_params(&[
            "CONTEXT=131072".to_string(),
            "POOL_TOKENS=262144".to_string(),
            "PARALLEL=2".to_string(),
            "DRAFTS=0".to_string(),
            "KV_SPLIT=1".to_string(),
            "EXPERT_TOPP=0.5".to_string(),
        ])
        .unwrap();
        let env = build_engine_env(&p, Some("127.0.0.1:18950"), &p.passthrough, "");
        let m = env_map(&env);
        // 固定基线关键键
        for kv in [
            "TF_EXPERIMENTAL=deepseek",
            "TF_TP_WORLD=2",
            "TF_COMM_BACKEND=roce",
            "TF_DSV41_ASSETS=/assets",
            "TF_DSV41_ENGRAM_DIR=/engram",
            "TF_DSV41_PREPARED=/prepared",
            "TF_DSV41_GRAPHS=1",
            "TF_DSV41_KV_SPLIT_COMPACT=1",
            "TF_DSV41_SESSION_DISK=/sessions",
            "TF_DSV41_CALIB=zig",
            "TF_DSV41_STALL_EXIT_S=300",
            "TF_TP_MAILBOX_MAX_KB=1024",
            "TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin",
            "NCCL_CUMEM_ENABLE=0",
            "HF_HUB_OFFLINE=1",
        ] {
            let (k, v) = kv.split_once('=').unwrap();
            assert_eq!(m.get(k).map(|s| s.as_str()), Some(v), "missing {}", kv);
        }
        // 派生 env 随参数变化
        assert_eq!(m.get("TF_DSV41_CONTEXT").unwrap(), "131072");
        assert_eq!(m.get("TF_DSV41_POOL_TOKENS").unwrap(), "262144");
        assert_eq!(m.get("TF_DSV41_SLOTS").unwrap(), "2");
        assert_eq!(m.get("TF_DSV41_DRAFTS").unwrap(), "0");
        assert_eq!(m.get("TF_DSV41_SLOT_DRAFTS").unwrap(), "0");
        assert_eq!(m.get("TF_DSV41_SPEC_DRAFT").unwrap(), "0");
        assert_eq!(m.get("TF_DSV41_DRAFT_GRAPHS").unwrap(), "0");
        assert_eq!(m.get("TF_DSV41_KV_SPLIT").unwrap(), "1");
        assert_eq!(m.get("TF_DSV41_EXPERT_TOPP").unwrap(), "0.5");
        assert_eq!(m.get("TF_DSV41_FLOOR_GIB").unwrap(), "3.5");
        assert_eq!(m.get("TF_DSV41_FLOOR_HARD_GIB").unwrap(), "2.0");
        assert_eq!(m.get("TF_DSV41_SERVE_DIP_GIB").unwrap(), "2.0");
        // DRAFT_CHAIN 随 PARALLEL
        assert_eq!(m.get("TF_DSV41_DRAFT_CHAIN").unwrap(), "1");
        assert_eq!(m.get("TF_DSV41_DRAFT_CHAIN_CUDA").unwrap(), "1");
        // ADAPT_BYPASS 随 EXPERT_TOPP
        assert_eq!(m.get("TF_DSV41_ADAPT_BYPASS").unwrap(), "0");
        // vision env 仅 VISION=1
        assert_eq!(m.get("TF_DSV41_VISION_ADDR").unwrap(), "127.0.0.1:18950");
        assert_eq!(m.get("TF_DSV41_VISION_MAX_IMAGES").unwrap(), "50");
        assert_eq!(m.get("TF_DSV41_VISION_MAX_ROWS").unwrap(), "40000");

        p.parallel = 1;
        p.expert_topp = String::new();
        let env2 = build_engine_env(&p, Some("x"), &[], "");
        let m2 = env_map(&env2);
        assert_eq!(m2.get("TF_DSV41_DRAFT_CHAIN").unwrap(), "0");
        assert_eq!(m2.get("TF_DSV41_DRAFT_CHAIN_CUDA").unwrap(), "0");
        assert_eq!(m2.get("TF_DSV41_ADAPT_BYPASS").unwrap(), "4");
        assert!(!m2.contains_key("TF_DSV41_EXPERT_TOPP"));

        // VISION=0 时无 vision env
        let p3 = parse_params(&["VISION=0".to_string()]).unwrap();
        let m3 = env_map(&build_engine_env(&p3, Some("127.0.0.1:18950"), &[], ""));
        assert!(!m3.contains_key("TF_DSV41_VISION_ADDR"));
        assert!(!m3.contains_key("TF_DSV41_VISION_MAX_IMAGES"));
        assert!(!m3.contains_key("TF_DSV41_VISION_MAX_ROWS"));
    }

    #[test]
    fn build_engine_env_extra_env_low_priority() {
        let p = parse_params(&[]).unwrap();
        let extra = "NCCL_DEBUG=TRACE\n# comment\nBAD LINE\nfoo=bar\nTF_DSV41_CONTEXT=1\nCUSTOM_X=ok";
        let env = build_engine_env(&p, None, &[], extra);
        let m = env_map(&env);
        // 未被覆盖的合法 extra_env 保留
        assert_eq!(m.get("NCCL_DEBUG").unwrap(), "TRACE");
        assert_eq!(m.get("CUSTOM_X").unwrap(), "ok");
        // 非法条目被忽略
        assert!(!m.contains_key("foo"));
        // 与内置同名 → 内置生效（且列表中不重复出现该键）
        assert_eq!(m.get("TF_DSV41_CONTEXT").unwrap(), "1048576");
        assert_eq!(env.iter().filter(|kv| kv.starts_with("TF_DSV41_CONTEXT=")).count(), 1);
    }

    #[test]
    fn fingerprint_changes_with_key_fields() {
        let make = |context: u64, pool_tokens: u64, parallel: u32, drafts: bool, kv_split: bool| FingerprintInput {
            image_ident: "img".into(),
            model_dir: "/data/models/m".into(),
            model_fingerprint: "abc".into(),
            worker_model_dir: "/home/u/models/m".into(),
            assets_dir: "/data/tf/cache/assets".into(),
            context,
            pool_tokens,
            kv_split,
            parallel,
            drafts,
            worker_ip: "192.168.177.12".into(),
        };
        let base = make(1048576, 1572864, 4, true, false);
        let fp0 = prepared_fingerprint(&base);
        assert_eq!(fp0.len(), 64);
        assert_eq!(fp0, prepared_fingerprint(&base));
        assert_ne!(fp0, prepared_fingerprint(&make(65536, 1572864, 4, true, false)));
        assert_ne!(fp0, prepared_fingerprint(&make(1048576, 131072, 4, true, false)));
        assert_ne!(fp0, prepared_fingerprint(&make(1048576, 1572864, 2, true, false)));
        assert_ne!(fp0, prepared_fingerprint(&make(1048576, 1572864, 4, false, false)));
        assert_ne!(fp0, prepared_fingerprint(&make(1048576, 1572864, 4, true, true)));
    }

    #[test]
    fn link_parse_route_and_gid() {
        let route = "192.168.177.12 dev enp1s0f1np1 src 192.168.177.11 uid 1000\n    cache";
        assert_eq!(
            parse_route_get(route),
            Some(("enp1s0f1np1".to_string(), "192.168.177.11".to_string()))
        );
        assert_eq!(parse_route_get("garbage"), None);
        assert_eq!(
            ipv4_to_mapped_gid("192.168.177.11").unwrap(),
            "0000:0000:0000:0000:0000:ffff:c0a8:b10b"
        );
        let entries = vec![
            ("2".to_string(), "fe80::1".to_string(), "IB/RoCE v1".to_string()),
            (
                "3".to_string(),
                "0000:0000:0000:0000:0000:ffff:c0a8:b10b".to_string(),
                "IB/RoCE v2".to_string(),
            ),
        ];
        assert_eq!(find_gid_index("192.168.177.11", &entries), Some(3));
        // 仅匹配 v2 类型
        let v1_only = vec![(
            "3".to_string(),
            "0000:0000:0000:0000:0000:ffff:c0a8:b10b".to_string(),
            "IB/RoCE v1".to_string(),
        )];
        assert_eq!(find_gid_index("192.168.177.11", &v1_only), None);
        // 全零/非映射不匹配
        assert_eq!(find_gid_index("192.168.177.12", &entries), None);
    }

    #[test]
    fn link_parse_rails_and_twin() {
        assert_eq!(
            parse_rails("mlx5_0, mlx5_1,mlx5_0,, mlx5_2\n"),
            vec!["mlx5_0", "mlx5_1", "mlx5_2"]
        );
        assert!(parse_rails("").is_empty());
        let all = vec![
            "enp1s0f1np1".to_string(),
            "enP2p1s0f1np1".to_string(),
            "enp1s0f0np0".to_string(),
        ];
        assert_eq!(
            twin_of("enp1s0f1np1", &all),
            Some("enP2p1s0f1np1".to_string())
        );
        assert_eq!(twin_of("enp1s0f0np0", &all), None);
        assert_eq!(twin_of("eth0", &all), None);
    }

    #[test]
    fn rails_same_subnet_and_twin_dedup() {
        let nets = vec![
            NetProbe {
                name: "enp1s0f1np1".into(),
                is_roce: true,
                up: true,
                ipv4_cidr: Some("192.168.177.11/24".into()),
                hca: "mlx5_0".into(),
                gid_v2: true,
            },
            // 同子网第二口（已去重：同时满足 twin 条件）
            NetProbe {
                name: "enp1s0f2np0".into(),
                is_roce: true,
                up: true,
                ipv4_cidr: Some("192.168.177.21/24".into()),
                hca: "mlx5_1".into(),
                gid_v2: true,
            },
            // twin（不同子网，按 fNnpM 尾段配对）
            NetProbe {
                name: "enP2p1s0f1np1".into(),
                is_roce: true,
                up: true,
                ipv4_cidr: Some("192.168.178.11/24".into()),
                hca: "mlx5_2".into(),
                gid_v2: true,
            },
            // 不同子网也非 twin → 不加入
            NetProbe {
                name: "enp9s0f3np0".into(),
                is_roce: true,
                up: true,
                ipv4_cidr: Some("10.0.0.5/24".into()),
                hca: "mlx5_3".into(),
                gid_v2: true,
            },
            // down / 无 v2 → 不加入
            NetProbe {
                name: "enp1s0f1np2".into(),
                is_roce: true,
                up: false,
                ipv4_cidr: Some("192.168.177.31/24".into()),
                hca: "mlx5_4".into(),
                gid_v2: true,
            },
        ];
        let rails = compute_rails("enp1s0f1np1", &nets);
        assert_eq!(rails, vec!["mlx5_0", "mlx5_1", "mlx5_2"]);
    }

    #[test]
    fn link_parse_info_and_rail_info() {
        let side = parse_link_info("192.168.177.11 enp1s0f1np1 mlx5_0 3\n").unwrap();
        assert_eq!(side.addr, "192.168.177.11");
        assert_eq!(side.dev, "enp1s0f1np1");
        assert_eq!(side.hca, "mlx5_0");
        assert_eq!(side.gid_index, Some(3));
        let side_no_hca = parse_link_info("192.168.1.5 eth0 - -\n").unwrap();
        assert_eq!(side_no_hca.hca, "");
        assert_eq!(side_no_hca.gid_index, None);
        assert!(parse_link_info("ERR no-route").is_none());

        assert_eq!(
            parse_rail_info("enP2p1s0f1np1 192.168.178.11 1500\n"),
            Some(("enP2p1s0f1np1".into(), "192.168.178.11".into(), 1500))
        );
        assert_eq!(parse_rail_info("- - -"), None);
        assert_eq!(parse_rail_info("enP2p1s0f1np1 - 1500"), None);
        assert_eq!(parse_rail_info("noise"), None);
    }

    #[test]
    fn weight_config_validation() {
        let ok = r#"{"quantization_config":{"quant_method":"exl3","codebook":"mul1"}}"#;
        assert!(validate_weight_config(ok).is_ok());
        let bad_method = r#"{"quantization_config":{"quant_method":"fp8","codebook":"mul1"}}"#;
        assert!(validate_weight_config(bad_method).is_err());
        let bad_codebook = r#"{"quantization_config":{"quant_method":"exl3","codebook":"mul2"}}"#;
        assert!(validate_weight_config(bad_codebook).is_err());
        assert!(validate_weight_config("{}").is_err());
        assert!(validate_weight_config("not json").is_err());
    }

    #[test]
    fn rsync_percent_parsing_and_meminfo() {
        assert_eq!(
            parse_rsync_percent("  1,234,567  45%   12.3MB/s    0:00:05 (xfr#3, to-chk=1/9)"),
            Some(45)
        );
        assert_eq!(parse_rsync_percent("  100%"), Some(100));
        assert_eq!(parse_rsync_percent("xfr#3, to-chk=1/9"), None);
        assert_eq!(
            parse_mem_available_gib("MemTotal: 128000000 kB\nMemAvailable:  105381888 kB\n"),
            Some(100.5)
        );
        assert_eq!(parse_mem_available_gib("MemTotal: 1 kB"), None);
    }

    #[test]
    fn truncate_lines_keeps_latest_end() {
        let mut s = String::new();
        for i in 1..=200 {
            s.push_str(&format!("line-{:04} {}\n", i, "x".repeat(40)));
        }
        let out = truncate_lines(&s, 50);
        assert!(out.starts_with('…'));
        assert!(out.contains("line-0200"));
        assert!(!out.contains("line-0100"));
        assert!(out.chars().count() <= 2000);
        assert_eq!(truncate_lines("a\nb\nc", 50), "a\nb\nc");
    }

    #[test]
    fn watchdog_defaults_stay_below_engine_floor() {
        let p = parse_params(&[]).unwrap();
        assert!(p.memguard_gib > 0.0);
        assert!(p.memguard_hard_gib < p.memguard_gib);
        assert!(p.memguard_gib < p.floor_hard_gib);
    }

    #[test]
    fn memguard_ignores_normal_serving_dip() {
        let policy = MemGuardPolicy {
            warn_gib: 1.0,
            hold_s: 4.0,
            hard_gib: 0.5,
        };
        let mut st = MemGuardState::default();
        assert_eq!(st.observe(0.0, 3.42, Some(5.2), true, &policy), MemGuardEvent::Ok);
        for i in 1..=12 {
            let t = i as f64 * 0.5;
            assert_eq!(st.observe(t, 1.97, Some(5.2), false, &policy), MemGuardEvent::Ok);
        }
        assert_eq!(st.observe(7.0, 3.42, Some(5.2), true, &policy), MemGuardEvent::Ok);
    }

    #[test]
    fn memguard_recovered_dip_resets_timer() {
        let policy = MemGuardPolicy {
            warn_gib: 1.0,
            hold_s: 4.0,
            hard_gib: 0.5,
        };
        let mut st = MemGuardState::default();
        assert_eq!(st.observe(0.0, 0.9, None, false, &policy), MemGuardEvent::Ok);
        assert_eq!(st.observe(0.5, 0.8, None, false, &policy), MemGuardEvent::Ok);
        assert_eq!(st.observe(1.0, 0.85, None, false, &policy), MemGuardEvent::Ok);
        match st.observe(1.5, 1.5, None, false, &policy) {
            MemGuardEvent::Recovered {
                low_for_s,
                lowest_gib,
            } => {
                assert!((low_for_s - 1.5).abs() < 1e-9, "{low_for_s}");
                assert!((lowest_gib - 0.8).abs() < 1e-9, "{lowest_gib}");
            }
            other => panic!("expected Recovered, got {other:?}"),
        }
        for i in 0..8 {
            let t = 2.0 + i as f64 * 0.5;
            assert_eq!(st.observe(t, 0.9, None, false, &policy), MemGuardEvent::Ok);
        }
        assert!(matches!(
            st.observe(6.0, 0.9, None, false, &policy),
            MemGuardEvent::Trigger { hard: false }
        ));
    }

    #[test]
    fn memguard_hard_floor_needs_two_samples() {
        let policy = MemGuardPolicy {
            warn_gib: 1.0,
            hold_s: 4.0,
            hard_gib: 0.5,
        };
        let mut st = MemGuardState::default();
        assert_eq!(st.observe(0.0, 0.4, None, false, &policy), MemGuardEvent::Ok);
        assert!(matches!(
            st.observe(0.5, 2.0, None, false, &policy),
            MemGuardEvent::Recovered { .. }
        ));
        assert_eq!(st.observe(1.0, 0.4, None, false, &policy), MemGuardEvent::Ok);
        assert_eq!(
            st.observe(1.5, 0.4, None, false, &policy),
            MemGuardEvent::Trigger { hard: true }
        );
        let mut st2 = MemGuardState::default();
        assert_eq!(st2.observe(0.0, 3.0, Some(0.3), true, &policy), MemGuardEvent::Ok);
        assert_eq!(st2.observe(0.5, 3.0, Some(0.3), false, &policy), MemGuardEvent::Ok);
        assert_eq!(
            st2.observe(2.0, 3.0, Some(0.3), true, &policy),
            MemGuardEvent::Trigger { hard: true }
        );
    }

    #[test]
    fn memguard_worker_soft_floor_hold() {
        let policy = MemGuardPolicy {
            warn_gib: 1.0,
            hold_s: 4.0,
            hard_gib: 0.5,
        };
        let mut st = MemGuardState::default();
        assert_eq!(st.observe(0.0, 3.0, Some(0.9), true, &policy), MemGuardEvent::Ok);
        assert_eq!(st.observe(1.0, 3.0, Some(0.9), false, &policy), MemGuardEvent::Ok);
        assert_eq!(st.observe(2.0, 3.0, Some(0.9), true, &policy), MemGuardEvent::Ok);
        assert_eq!(st.observe(3.0, 3.0, Some(0.9), false, &policy), MemGuardEvent::Ok);
        assert!(matches!(
            st.observe(4.0, 3.0, Some(0.9), true, &policy),
            MemGuardEvent::Trigger { hard: false }
        ));
    }

    fn unique_test_dir(tag: &str) -> PathBuf {
        let mut d = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|x| x.as_nanos())
            .unwrap_or(0);
        d.push(format!("adm-tf-engram-{}-{}-{}", tag, std::process::id(), nanos));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn seed_engram_meta(dir: &Path) {
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), "{}").unwrap();
    }

    #[test]
    fn engram_src_heal_removes_truncated_shard_without_aria2() {
        let dir = unique_test_dir("truncated");
        seed_engram_meta(&dir);
        let specs = [("a.bin", 100u64), ("b.bin", 200u64)];
        std::fs::write(dir.join("a.bin"), vec![1u8; 40]).unwrap();
        std::fs::write(dir.join("b.bin"), vec![1u8; 200]).unwrap();

        let c = check_and_heal_engram_src_with(&dir, &specs);
        assert!(!c.ready);
        assert!(!dir.join("a.bin").exists());
        assert!(dir.join("b.bin").exists());
        assert_eq!(c.notes.len(), 1);
        assert!(c.notes[0].contains("大小不符"), "{}", c.notes[0]);
        assert!(c.notes[0].contains("已自动清理"), "{}", c.notes[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_src_heal_keeps_resumable_part_file() {
        let dir = unique_test_dir("resume");
        seed_engram_meta(&dir);
        let specs = [("a.bin", 100u64), ("b.bin", 200u64)];
        std::fs::write(dir.join("a.bin.part"), vec![1u8; 40]).unwrap();
        std::fs::write(dir.join("b.bin"), vec![1u8; 200]).unwrap();

        let c = check_and_heal_engram_src_with(&dir, &specs);
        assert!(!c.ready);
        assert!(dir.join("a.bin.part").exists());
        assert_eq!(c.notes.len(), 1);
        assert!(c.notes[0].contains("断点续传"), "{}", c.notes[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_src_heal_cleans_legacy_aria2_and_oversized_part() {
        let dir = unique_test_dir("legacy");
        let specs = [("a.bin", 100u64), ("b.bin", 100u64), ("c.bin", 100u64)];
        std::fs::write(dir.join("a.bin.aria2"), b"ctl").unwrap();
        std::fs::write(dir.join("b.bin"), b"").unwrap();
        std::fs::write(dir.join("c.bin.part"), vec![1u8; 120]).unwrap();

        let c = check_and_heal_engram_src_with(&dir, &specs);
        assert!(!c.ready);
        assert!(!dir.join("a.bin.aria2").exists());
        assert!(!dir.join("b.bin").exists());
        assert!(!dir.join("c.bin.part").exists());
        assert_eq!(c.notes.len(), 1);
        assert!(c.notes[0].contains("超出预期大小"), "{}", c.notes[0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_src_heal_cleans_stale_part_when_shard_complete() {
        let dir = unique_test_dir("stale-part");
        seed_engram_meta(&dir);
        let specs = [("a.bin", 100u64)];
        std::fs::write(dir.join("a.bin"), vec![1u8; 100]).unwrap();
        std::fs::write(dir.join("a.bin.part"), vec![1u8; 10]).unwrap();
        std::fs::write(dir.join("a.bin.aria2"), b"ctl").unwrap();

        let c = check_and_heal_engram_src_with(&dir, &specs);
        assert!(c.ready);
        assert!(!dir.join("a.bin.part").exists());
        assert!(!dir.join("a.bin.aria2").exists());
        assert!(c.notes.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ref_bundle_materializes_without_network() {
        let dir = unique_test_dir("bundle");
        let layout = TensorfoldLayout::new(&dir, "test-model", 4096);
        let n = materialize_ref_bundle_files(&layout).unwrap();
        assert_eq!(n + 1, crate::pages::tensorfold_ref_bundle::REF_BUNDLE_FILES.len());
        assert!(layout.tf_ref_dir().join("src/tensorfold/families/deepseek_v41/cuda/rope.py").is_file());
        assert!(layout.tools_ref_dir().join("triton_fill.py").is_file());
        assert!(layout.tools_ref_dir().join("dsv41_triton_options.json").is_file());
        assert!(layout.tools_ref_dir().join("dsv41_triton/dsv41_zig_triton/stream_rb.py").is_file());
        assert!(layout.tools_ref_dir().join("dsv41_m1_capture.py").is_file());
        assert!(layout.refs_dir.join("bundle.stamp").is_file());
        assert!(!layout.refs_dir.join("bundle.extract.tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ref_bundle_manifest_matches_files() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/docker/dsv41-tensorfold/ref-bundle");
        let sums = std::fs::read_to_string(root.join("SHA256SUMS")).unwrap();
        let mut count = 0usize;
        for line in sums.lines() {
            let mut it = line.split_whitespace();
            let (Some(want), Some(rel)) = (it.next(), it.next()) else { continue };
            let data = std::fs::read(root.join(rel)).unwrap_or_else(|e| panic!("{}: {}", rel, e));
            assert_eq!(hex64(&Sha256::digest(&data)), want, "{}", rel);
            count += 1;
        }
        assert_eq!(count + 1, crate::pages::tensorfold_ref_bundle::REF_BUNDLE_FILES.len());
    }

    #[test]
    fn engram_src_heal_reports_ready_only_with_meta_and_exact_sizes() {
        let dir = unique_test_dir("ready");
        let specs = [("a.bin", 100u64), ("b.bin", 200u64)];
        std::fs::write(dir.join("a.bin"), vec![1u8; 100]).unwrap();
        std::fs::write(dir.join("b.bin"), vec![1u8; 200]).unwrap();
        // 缺元数据 → 仍需下载
        assert!(!check_and_heal_engram_src_with(&dir, &specs).ready);
        seed_engram_meta(&dir);
        let c = check_and_heal_engram_src_with(&dir, &specs);
        assert!(c.ready);
        assert!(c.notes.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_top_files_size_sums_top_level_files_only() {
        let dir = unique_test_dir("topsize");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.bin"), vec![0u8; 10]).unwrap();
        std::fs::write(dir.join("b.bin"), vec![0u8; 25]).unwrap();
        std::fs::write(dir.join("sub/c.bin"), vec![0u8; 100]).unwrap();
        assert_eq!(dir_top_files_size(&dir), 35);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eta_from_percent_needs_progress_and_time() {
        let started = std::time::Instant::now();
        assert_eq!(eta_from_percent(started, 0), None);
        assert_eq!(eta_from_percent(started, 100), None);
        assert_eq!(eta_from_percent(started, 50), None); // elapsed < 1s 时不给估算
    }
}
