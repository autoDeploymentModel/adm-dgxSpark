// 全局类型声明 —— 仅供编辑器与 `pnpm typecheck`（tsc --noEmit）使用，不参与运行时。
// 前端不编译：这里只描述 index.html 暴露的全局与 Tauri IPC 的形状。

export {};

/** SSE 事件 tensorfold-prepare 的 payload（step: 0 预检、1 镜像、2 权重、3 Engram、4 资产、5 指纹） */
export interface TensorfoldPreparePayload {
  model_id: string;
  step: number;
  phase: "start" | "skip" | "run" | "done" | "error";
  detail: string;
  percent?: number;
}

/** RPC tensorfold_setup_status 的返回（字段全部 camelCase，见 doc 规格 §4.4.1） */
export interface TensorfoldSetupStatus {
  image: { name: string; local: boolean; worker: boolean };
  weights: { localReady: boolean; workerReady: boolean; missing: string[] };
  engram: { srcReady: boolean; packedR0: boolean; packedR1: boolean; revision: string };
  assets: { ready: boolean; context: number; dir: string };
  prepared: { ready: boolean; fingerprintMatch: boolean };
  nodes: { configured: boolean; workerOk: boolean };
  link: {
    ok: boolean;
    headAddr: string;
    workerAddr: string;
    headDev: string;
    workerDev: string;
    headRails: string[];
    workerRails: string[];
    gidIndex: number;
    detail: string;
  };
  memory: { headAvailGib: number; workerAvailGib: number };
  disk: { headFreeGib: number; workerFreeGib: number };
  running: boolean;
}

declare global {
  interface Window {
    /** Tauri invoke（index.html 初始化时暴露给所有视图模块） */
    __adm_invoke: (cmd: string, args?: Record<string, unknown>) => Promise<any>;
    /** 订阅后端事件（api.js listen），返回取消订阅函数 */
    __adm_listen: (event: string, handler: (event: { payload: any }) => void) => () => void;
    /** 独立 SSE 订阅大体量主题（如 model-log），返回取消订阅函数 */
    __adm_listen_isolated: (event: string, handler: (event: { payload: any }) => void) => () => void;
    /** 跨视图共享状态（systemInfo / runningModelId / modelList 等） */
    __adm_state: {
      systemInfo: any;
      runningModelId: string | null;
      runningModelPort: number | null;
      startingModelId: string | null;
      /** 最近一次模型异常退出的结论（model-stopped.reason，OOM/崩溃等） */
      lastModelExitReason?: string;
      pullProgress: Record<string, number>;
      /** 启动流程当前阶段文本（model_id → 文本；TensorFold 自动准备/启动时显示在「启动」按钮上） */
      startStatusText?: Record<string, string>;
      /** TensorFold 准备/启动实时视图（model_id → 阶段/动作/百分比/ETA 等，用于卡片状态块与倒计时刷新） */
      startViews?: Record<string, {
        step: number | null;
        phase: string;
        detail: string;
        percent: number | null;
        speed: number | null;
        etaAt: number | null;
        activityStartedAt: number;
        samples: Array<{ t: number; pct: number }>;
        updatedAt?: number;
      }>;
      localModels: any[];
      partFiles: Record<string, any>;
      downloadingModels: Record<string, any>;
      /** 下载中当前阶段 / 动作（download-progress.file，如叠加层规划 i/N、当前分片或张量） */
      downloadingDetail?: Record<string, string>;
      modelList: any[];
      preprocessUnused?: never;
      /** TensorFold 每条目的 tensorfold_setup_status 缓存（model_id → status） */
      tensorfoldStatus: Record<string, TensorfoldSetupStatus>;
      modelTypes: any[];
      currentTypeFilter: string;
      currentDeviceFilter: string;
      [key: string]: any;
    };
    /** i18n 辅助（由 i18n.js 注入） */
    ADM: {
      i18n?: {
        t: (str: string) => string;
        tV: (str: string, vars?: Record<string, string | number>) => string;
        setLanguage: (l: string) => void;
        getLanguage: () => string;
        syncLanguageFromSettings: (settings: any) => void;
        applyToDOM: (root: any) => void;
      };
    };
    /** SSE 实时通道是否连通（api.js 维护） */
    streamOk?: boolean;
    openUrl: (url: string) => void;
  }
}
