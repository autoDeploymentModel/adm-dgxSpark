use serde::{Deserialize, Serialize};

#[derive(Serialize, Clone)]
pub struct SystemInfo {
    pub total_ram: u64,
    pub used_ram: u64,
    pub total_vram: u64,
    pub used_vram: u64,
    pub has_gpu: bool,
    pub cpu_usage: f32,
    pub cpu_physical_cores: usize,
    pub cpu_logical_cores: usize,
}

#[derive(Serialize, Clone)]
pub struct ModelStatus {
    /// 模型已完全就绪（启动流程已结束）；启动中为 false
    pub running: bool,
    /// 启动流程进行中（`start_in_progress`，含 TensorFold 拉起容器前校验与发布运行态后就绪等待）
    pub starting: bool,
    pub model_id: Option<String>,
    pub pid: Option<u32>,
    pub port: Option<u16>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct LaunchParams {
    pub ctx_size: Option<i32>,
    /// 监听端口（设置页「模型启动参数」；缺省/0 时各引擎回落默认端口）
    pub port: Option<u16>,
    /// 监听地址，如 "127.0.0.1" / "0.0.0.0"
    pub host: Option<String>,
}


#[derive(Serialize, Deserialize, Clone)]
pub struct RemoteModel {
    pub model_id: String,
    /// 旧格式：单文件下载地址（GGUF），新格式模型为空
    #[serde(default)]
    pub model_url: String,
    /// 下载清单（统一下载入口，两种格式不可混用）：
    /// 1. HF 仓库条目：`org/name`（整仓）或 `org/name/<仓库内路径或通配模式>`（hfd.sh + `--include`，
    ///    同仓库多条条目合并去重，如 `Comfy-Org/MiniMax-H3/diffusion_models/*`）；
    /// 2. 完整文件 URL（http/https）：逐文件下载（`.part` 续传，huggingface.co 自动走镜像/代理）
    #[serde(default)]
    pub model_download_files: Vec<String>,
    /// 适配机型列表（如 "dgx-spark-128G"）；空数组 = 所有机型可用
    #[serde(default)]
    pub model_support_devices: Vec<String>,
    /// vLLM Docker 镜像（完整名，如 "eugr/spark-vllm-b12x:latest"）；由内置 model.json 唯一指定
    #[serde(default)]
    pub vllm_image: String,
    /// vLLM 启动参数（如 ["--max-model-len 262144"]）；每条为完整 `--key value` 或 `--flag`，清单覆盖本地同名参数
    #[serde(default)]
    pub vllm_flags: Vec<String>,
    /// vLLM 容器环境变量（如 ["VLLM_USE_AOT_COMPILE=1"]）；每条 `KEY=VALUE`，注入 docker `-e`，与 vllm_flags 同级（模型清单优先级最高）
    #[serde(default)]
    pub vllm_env: Vec<String>,
    /// 附加挂载的模型目录 model_id 列表（如投机解码 drafter）；启动时逐条追加
    /// `-v <models>/<id>:/models/<id>:ro`（多机 worker 为远端 `<model_root>/<id>`），
    /// 目录不存在直接报「请先下载/同步」。缺省/空数组 = 不追加任何挂载，其他模型零影响。
    #[serde(default)]
    pub vllm_extra_mounts: Vec<String>,
    /// 推理引擎类型：空/"vllm" = vLLM（缺省），"sglang" = SGLang
    #[serde(default)]
    pub engine: String,
    /// 引擎镜像（当前引擎专用）；为空回退 vllm_image（旧配置零改动）
    #[serde(default)]
    pub engine_image: String,
    /// 容器内启动命令覆盖（逐段一个参数，如 ["sglang","serve"]）；缺省按引擎内置
    /// （vLLM = `vllm serve`，SGLang = `python3 -m sglang.launch_server`）。
    /// 用于扩散/视频类服务（SGLang diffusion 的 `sglang serve`）等非 LLM 启动入口。
    #[serde(default)]
    pub engine_command: Vec<String>,
    /// 追加就绪关键字（stdout 子串命中即视为就绪），与引擎内置标志并列生效
    #[serde(default)]
    pub engine_ready_patterns: Vec<String>,
    /// HTTP 就绪探活开关：true = 启动后轮询 `http://127.0.0.1:<port>/health`，
    /// 返回 200 视为就绪（SGLang 扩散服务 warmup 未完成时返回 503）。
    /// 用于没有固定就绪 banner 的引擎；纯 LLM 模型保持 false（行为不变）。
    #[serde(default)]
    pub engine_ready_probe: bool,
    /// 就绪探活路径（engine_ready_probe=true 时生效）；空 = `/health`。
    /// ComfyUI 用 `/system_stats`；路径需以 `/` 开头，非否则按 `/health` 处理。
    #[serde(default)]
    pub engine_ready_path: String,
    /// 首页模型列表隐藏该条目（应用/服务型条目，如 ComfyUI 服务）：
    /// 仅「视频生成」页等专用页面读取其配置，模型列表不渲染卡片
    #[serde(default)]
    pub hidden_in_list: bool,
    /// 互斥组（如 "h3"）：同组模型不可同时运行；空 = 不参与互斥判断。
    /// 前端启动前检查并提示先停止同组运行中的模型（后端仍以「已有模型在运行」兜底）
    #[serde(default)]
    pub exclusive_group: String,
    #[serde(default)]
    pub model_size: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub model_description: String,
    #[serde(default)]
    pub need_ram: String,
    #[serde(default)]
    pub support_tools: bool,
    #[serde(default)]
    pub support_reasoning: bool,
    #[serde(default)]
    pub support_images: bool,
    /// 支持音视频生成（扩散类视频模型，如 MiniMax-H3）：前端显示「音视频生成」标签，
    /// 测试页不再加载对话 UI（引导改用 /v1/videos API）
    #[serde(default)]
    pub support_video: bool,
    /// 叠加模型规格（缺省 = 普通整模型）：基座 `base_model` 已下载完成时，只从公开整包仓库
    /// 按 HTTP Range 取回需要替换的张量并叠加到基座副本，生成独立的 `<data>/models/<model_id>`；
    /// 基座未就绪时 `download_model` 直接报错并提示先下载基座（不静默重下整包）。
    #[serde(default)]
    pub model_overlay: Option<ModelOverlaySpec>,
}

/// 模型叠加规格（`RemoteModel.model_overlay`）：用少量替换张量把基座权重变成另一个独立模型。
///
/// 目前用于 EXL3 量化模型的 `attn.wo_b` abliteration 叠加层（DeepSeek-V4.1-Flash-1214 → -Ablit）。
/// `tensor_template` 中的 `{layer}` 替换为层号、`{tensor}` 替换为 `tensors` 中的名字；
/// 例如 `layers.{layer}.attn.wo_b.{tensor}` + `["mul1","suh","svh","trellis"]`。
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct ModelOverlaySpec {
    /// 已下载完成的基座 model_id（`<data>/models/<base_model>/.done` + 权重文件齐全）
    #[serde(default)]
    pub base_model: String,
    /// 替换张量来源仓库（公开整包仓库，`org/name`；不写仓库内路径）
    #[serde(default)]
    pub repo: String,
    /// 来源仓库 revision（commit SHA）；空 = main
    #[serde(default)]
    pub revision: String,
    /// 张量名模板：`{layer}` = 层号，`{tensor}` = `tensors` 中的后缀
    #[serde(default)]
    pub tensor_template: String,
    /// 每层要替换的张量名后缀（同一层内可跨分片，按基座 index 定位）
    #[serde(default)]
    pub tensors: Vec<String>,
    /// 替换层号闭区间（含首尾）
    #[serde(default)]
    pub layer_min: u32,
    #[serde(default)]
    pub layer_max: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Settings {
    pub launch_params: LaunchParams,
    /// vLLM 详细参数配置（Docker 部署用）
    #[serde(default)]
    pub vllm_args: VllmArgs,
    /// 多机互联配置（DGX Spark 集群，2+ 节点）；enabled=false 时走单机路径
    #[serde(default)]
    pub multi_node_args: MultiNodeArgs,
    /// 调试模式：开启后在软件根目录记录 API/SSE 交互日志（每次重启自动清空）
    #[serde(default)]
    pub debug_logging: bool,
    /// 界面语言（"zh" 中文 / "en" English，空或未知回退中文）
    #[serde(default)]
    pub language: String,
    /// 本地代理地址（模型文件 / Docker 镜像下载用，如 "http://127.0.0.1:1080"；空 = 直连）
    #[serde(default)]
    pub proxy_url: String,
}

/// 多机互联配置（DGX Spark 集群）
/// 注意：手动实现 Default（不用 derive）——derive 生成的 Default 会把 dist_init_port
/// 置 0，导致 config.json 缺字段 / dgx 直连写回默认值时校验报「master 端口不能为 0」。
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MultiNodeArgs {
    /// 总开关：false = 走现有单机代码路径
    #[serde(default)]
    pub enabled: bool,
    /// 节点清单（按下标即 rank；[0] 必须是本机 is_self=true）
    #[serde(default)]
    pub nodes: Vec<NodeInfo>,
    /// 分布式 master 端口（所有节点通过节点 0 的该端口握手，对齐 fork `launch-cluster.sh`
    /// 的 MASTER_PORT；默认 9090，不得与服务端口/常用端口（如 Redis 6379）冲突）。
    /// 反序列化时显式 0 视为「未设置」→ 回落默认值（旧配置 / 历史 derive Default 遗留），
    /// 使该不变式只在类型边界维护一次，读取方无需各自兜底。
    #[serde(default = "default_dist_init_port", deserialize_with = "de_dist_init_port")]
    pub dist_init_port: u16,
    /// 互连网卡（NCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME，空 = 自动）
    #[serde(default)]
    pub iface: String,
    /// SSH 私钥路径（-i 指定；空 = 使用 ssh-agent / 默认 key）
    #[serde(default)]
    pub ssh_key_path: String,
    /// 额外容器环境变量（每行 KEY=VALUE，注入 docker run -e KEY=VALUE；如 NCCL_DEBUG=TRACE / NCCL_SOCKET_NTHREADS=1）
    #[serde(default)]
    pub extra_env: String,
    /// 是否启用双轨 RoCEv2（PCIe twin 双网口）：旧配置缺字段等价默认开启
    #[serde(default = "default_true")]
    pub dual_rail: bool,
    /// 第二轨 A（本机）IPv4（/24，不带掩码）
    #[serde(default = "default_rail2_ip_a")]
    pub rail2_ip_a: String,
    /// 第二轨 B（对端）IPv4（/24，不带掩码）
    #[serde(default = "default_rail2_ip_b")]
    pub rail2_ip_b: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NodeInfo {
    pub ip: String,
    pub ssh_user: String,
    /// SSH 端口（默认 22）
    #[serde(default = "default_ssh_port")]
    pub ssh_port: u16,
    /// 本机标记（仅 nodes[0] 可为 true）
    #[serde(default)]
    pub is_self: bool,
    /// 该节点本地的模型目录（须已下载好模型）
    #[serde(default)]
    pub model_dir: String,
}

fn default_dist_init_port() -> u16 {
    9090
}

fn default_true() -> bool {
    true
}

fn default_rail2_ip_a() -> String {
    "192.168.178.11".to_string()
}

fn default_rail2_ip_b() -> String {
    "192.168.178.12".to_string()
}

/// `dist_init_port` 反序列化：0 视为「未设置」→ 默认值（字段缺失走 `default_dist_init_port`）
fn de_dist_init_port<'de, D>(d: D) -> Result<u16, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match u16::deserialize(d)? {
        0 => default_dist_init_port(),
        v => v,
    })
}

impl Default for MultiNodeArgs {
    fn default() -> Self {
        Self {
            enabled: false,
            nodes: Vec::new(),
            dist_init_port: default_dist_init_port(),
            iface: String::new(),
            ssh_key_path: String::new(),
            extra_env: String::new(),
            dual_rail: true,
            rail2_ip_a: default_rail2_ip_a(),
            rail2_ip_b: default_rail2_ip_b(),
        }
    }
}

impl Default for NodeInfo {
    fn default() -> Self {
        Self {
            ip: String::new(),
            ssh_user: String::new(),
            ssh_port: default_ssh_port(),
            is_self: false,
            model_dir: String::new(),
        }
    }
}
fn default_ssh_port() -> u16 {
    22
}

/// vLLM serve 详细参数（设置页可调，启动时拼成 `--key value`）
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct VllmArgs {
    /// docker --shm-size
    #[serde(default = "default_vllm_shm")]
    pub shm_size: String,
    /// 分布式执行后端（ray/mp，空 = 单机）
    #[serde(default)]
    pub distributed_executor_backend: String,
    /// 额外参数（每行一个 `key=value`，原样拼成 --key value 追加到命令尾部）
    #[serde(default)]
    pub extra_args: String,
    /// 额外环境变量（每行一个 `KEY=VALUE`，注入 docker run -e KEY=VALUE）
    #[serde(default)]
    pub extra_env: String,
}

fn default_vllm_shm() -> String {
    "64g".to_string()
}

#[derive(Serialize, Clone)]
pub struct PartFileProgress {
    pub model_id: String,
    pub existing_size: u64,
}

#[derive(Serialize, Clone)]
pub struct LocalModel {
    pub model_id: String,
    pub files: Vec<String>,
    pub has_done: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 多机 master 端口：字段缺失 / 显式 0 都回落默认值，显式非 0 值原样保留
    #[test]
    fn multi_node_dist_init_port_normalized() {
        let missing: MultiNodeArgs = serde_json::from_str("{}").unwrap();
        assert_eq!(missing.dist_init_port, 9090);

        let zero: MultiNodeArgs = serde_json::from_str(r#"{"dist_init_port":0}"#).unwrap();
        assert_eq!(zero.dist_init_port, 9090);

        let custom: MultiNodeArgs = serde_json::from_str(r#"{"dist_init_port":12345}"#).unwrap();
        assert_eq!(custom.dist_init_port, 12345);

        assert_eq!(MultiNodeArgs::default().dist_init_port, 9090);
    }

    /// 双轨字段：旧配置缺字段反序列化等价默认（开启双轨 + 默认第二轨 IP）
    #[test]
    fn multi_node_dual_rail_defaults_backward_compatible() {
        let old: MultiNodeArgs = serde_json::from_str("{}").unwrap();
        assert!(old.dual_rail);
        assert_eq!(old.rail2_ip_a, "192.168.178.11");
        assert_eq!(old.rail2_ip_b, "192.168.178.12");

        let custom: MultiNodeArgs = serde_json::from_str(
            r#"{"dual_rail":false,"rail2_ip_a":"10.0.0.1","rail2_ip_b":"10.0.0.2"}"#,
        )
        .unwrap();
        assert!(!custom.dual_rail);
        assert_eq!(custom.rail2_ip_a, "10.0.0.1");
        assert_eq!(custom.rail2_ip_b, "10.0.0.2");

        let d = MultiNodeArgs::default();
        assert!(d.dual_rail);
        assert_eq!(d.rail2_ip_a, "192.168.178.11");
        assert_eq!(d.rail2_ip_b, "192.168.178.12");
    }
}
