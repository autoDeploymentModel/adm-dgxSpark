// 全局类型声明 —— 仅供编辑器与 `pnpm typecheck`（tsc --noEmit）使用，不参与运行时。
// 前端不编译：这里只描述 index.html 暴露的全局与 Tauri IPC 的形状。

export {};

declare global {
  interface Window {
    /** Tauri invoke（index.html 初始化时暴露给所有视图模块） */
    __adm_invoke: (cmd: string, args?: Record<string, unknown>) => Promise<any>;
    /** Tauri event.listen（返回 unlisten 函数的 Promise） */
    __adm_listen: (event: string, handler: (event: { payload: any }) => void) => Promise<() => void>;
    /** 跨视图共享状态（systemInfo / runningModelId / modelList 等） */
    __adm_state: {
      systemInfo: any;
      runningModelId: string | null;
      runningModelPort: number | null;
      startingModelId: string | null;
      pullProgress: Record<string, number>;
      localModels: any[];
      partFiles: Record<string, any>;
      downloadingModels: Record<string, any>;
      modelList: any[];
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
