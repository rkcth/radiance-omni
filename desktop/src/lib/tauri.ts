import type {
  AppConfig,
  AppIntegrationSnippet,
  AttachmentInput,
  BootstrapPayload,
  ConversationSummary,
  DownloadProgress,
  EngineSnapshot,
  ExternalAppKind,
  HoldMode,
  MessageRecord,
  PairingSessionInfo,
  StreamEventPayload,
  TelemetrySnapshot,
  ThinkingLevel,
  WorkloadPreset,
} from "../types";

export interface SendMessageInput {
  conversation_id: string;
  content: string;
  model_id: string;
  mode_profile: string;
  thinking_level: ThinkingLevel;
  attachments: AttachmentInput[];
  steer_if_active: boolean;
}

export interface SendMessageResponse {
  user_message: MessageRecord;
  assistant_message: MessageRecord;
  run_id: string;
  context_revision: number;
}

export interface StreamFinishedPayload {
  conversation_id: string;
  message_id: string;
  run_id: string;
  context_revision: number;
  status: "completed" | "stopped" | "held" | "steered" | "error";
  thinking_duration_ms: number;
  error: string | null;
}

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function invokeCmd<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  if (!isTauriRuntime()) {
    throw new Error(`Tauri IPC unavailable in browser preview for ${cmd}`);
  }
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

export function createBrowserPreviewBootstrap(): BootstrapPayload {
  return {
    config: {
      onboarding_completed: false,
      connection_mode: "local",
      preferred_port: 8002,
      allow_external_apps: true,
      active_model_id: "muse-glimmer-1.5-30b-32g",
      active_model_path: null,
      models_dir: "~/.local/share/radiance-omni-desktop/models",
      mode_profile: "auto",
      thinking_level: "normal",
      workload_preset: "balanced",
      remote_server: null,
      offline_mode: false,
      developer_drawer_open: false,
    },
    hardware: {
      gpu_vendor: "amd",
      gpu_name: "AMD Radeon AI PRO R9700",
      gpu_count: 1,
      vram_per_gpu_gb: 32,
      total_vram_gb: 32,
      ram_gb: 64,
      free_disk_gb: 312,
    },
    engine: {
      status: "ready",
      port: 8002,
      base_url: "http://127.0.0.1:8002",
      active_model_id: "muse-glimmer-1.5-30b-32g",
      active_model_path: null,
      pid: null,
      port_fallback_notice: null,
      advisory: null,
      binary_found: true,
    },
    catalog: [
      {
        entry: {
          id: "muse-glimmer-1.5-30b-32g",
          display_name: "Muse Glimmer 1.5 (30B)",
          family: "muse-glimmer",
          tagline: "Best all-around for coding, daily chat, vision, and EN/DE writing.",
          filename: "muse-glimmer-1.5-30b-32g.omni",
          download_url: "https://example.invalid/muse.omni",
          sha256: "",
          size_bytes: 25_200_000_000,
          min_vram_gb: 24,
          recommended_vram_gb: 30,
          min_total_memory_gb: 32,
          supports_vision: true,
          supports_tools: true,
          profiles: ["auto", "auto_uncensored", "prose_en", "prose_de"],
          priority_rank: 10,
        },
        fit_tier: "fast_gpu",
        fit_badge: "Fast · Fits completely in GPU",
        is_hero: true,
        installed: true,
        installed_path: "/models/muse-glimmer-1.5-30b-32g.omni",
      },
      {
        entry: {
          id: "gemma-4-31b-it",
          display_name: "Gemma 4 (31B)",
          family: "gemma4",
          tagline: "Natural writing, strong reasoning, and vision out of the box.",
          filename: "gemma-4-31b-it.omni",
          download_url: "https://example.invalid/gemma4.omni",
          sha256: "",
          size_bytes: 21_900_000_000,
          min_vram_gb: 22,
          recommended_vram_gb: 28,
          min_total_memory_gb: 32,
          supports_vision: true,
          supports_tools: true,
          profiles: ["auto", "auto_uncensored"],
          priority_rank: 20,
        },
        fit_tier: "fast_gpu",
        fit_badge: "Fast · Fits completely in GPU",
        is_hero: false,
        installed: false,
        installed_path: null,
      },
      {
        entry: {
          id: "nemochonk-nano-95b",
          display_name: "NemoChonk (95B)",
          family: "nemochonk",
          tagline: "Flagship intelligence for complex engineering and deep analysis.",
          filename: "nemochonk-nano-95b.omni",
          download_url: "https://example.invalid/nemo.omni",
          sha256: "",
          size_bytes: 55_200_000_000,
          min_vram_gb: 24,
          recommended_vram_gb: 60,
          min_total_memory_gb: 64,
          supports_vision: false,
          supports_tools: true,
          profiles: ["auto", "auto_uncensored", "prose_en", "prose_de"],
          priority_rank: 5,
        },
        fit_tier: "smart_gpu_ram",
        fit_badge: "Smartest · Uses GPU + System RAM",
        is_hero: false,
        installed: false,
        installed_path: null,
      },
    ],
    conversations: [],
  };
}

export const desktopApi = {
  async getBootstrap(): Promise<BootstrapPayload> {
    if (!isTauriRuntime()) return createBrowserPreviewBootstrap();
    return invokeCmd<BootstrapPayload>("get_bootstrap");
  },

  async updateConfig(config: AppConfig): Promise<AppConfig> {
    if (!isTauriRuntime()) return config;
    return invokeCmd<AppConfig>("update_config", { config });
  },

  async switchModel(
    modelId: string,
    modelPath: string,
    preset?: WorkloadPreset,
  ): Promise<EngineSnapshot> {
    if (!isTauriRuntime()) {
      return {
        status: "ready",
        port: 8002,
        base_url: "http://127.0.0.1:8002",
        active_model_id: modelId,
        active_model_path: modelPath,
        pid: 1000,
        port_fallback_notice: null,
        advisory: null,
        binary_found: true,
      };
    }
    return invokeCmd<EngineSnapshot>("switch_model", {
      modelId,
      modelPath,
      preset: preset ?? null,
    });
  },

  async createConversation(title?: string): Promise<ConversationSummary> {
    if (!isTauriRuntime()) {
      const now = new Date().toISOString();
      return {
        id: `conv-${Date.now()}`,
        title: title || "New Chat",
        model_id: "muse-glimmer-1.5-30b-32g",
        mode: "auto",
        thinking_level: "normal",
        pinned: false,
        created_at: now,
        updated_at: now,
        message_count: 0,
      };
    }
    return invokeCmd<ConversationSummary>("create_conversation", { title: title ?? null });
  },

  async listConversations(query?: string): Promise<ConversationSummary[]> {
    if (!isTauriRuntime()) return [];
    return invokeCmd<ConversationSummary[]>("list_conversations", { query: query ?? null });
  },

  async deleteConversation(conversationId: string): Promise<void> {
    if (!isTauriRuntime()) return;
    await invokeCmd<void>("delete_conversation", { conversationId });
  },

  async getMessages(conversationId: string): Promise<MessageRecord[]> {
    if (!isTauriRuntime()) return [];
    return invokeCmd<MessageRecord[]>("get_messages", { conversationId });
  },

  async sendOrSteerMessage(input: SendMessageInput): Promise<SendMessageResponse> {
    if (!isTauriRuntime()) {
      const now = new Date().toISOString();
      const userMessage: MessageRecord = {
        id: `u-${Date.now()}`,
        conversation_id: input.conversation_id,
        role: "user",
        content: input.content,
        thinking: "",
        thinking_duration_ms: 0,
        tool_pills: [],
        attachments: input.attachments.map((a, idx) => ({
          ...a,
          id: `att-${idx}-${Date.now()}`,
          conversation_id: input.conversation_id,
          message_id: null,
          created_at: now,
        })),
        status: "completed",
        model_id: input.model_id,
        mode: input.mode_profile,
        thinking_level: input.thinking_level,
        context_revision: 1,
        created_at: now,
      };
      const assistantMessage: MessageRecord = {
        id: `a-${Date.now() + 1}`,
        conversation_id: input.conversation_id,
        role: "assistant",
        content:
          "Connected in preview mode. Start the local Radiance engine or connect a remote server to stream live tokens.",
        thinking: "Checking local engine status...",
        thinking_duration_ms: 420,
        tool_pills: [],
        attachments: [],
        status: "completed",
        model_id: input.model_id,
        mode: input.mode_profile,
        thinking_level: input.thinking_level,
        context_revision: 1,
        created_at: now,
      };
      return {
        user_message: userMessage,
        assistant_message: assistantMessage,
        run_id: `run-preview-${Date.now()}`,
        context_revision: 1,
      };
    }
    return invokeCmd<SendMessageResponse>("send_or_steer_message", { input });
  },

  async holdConversation(
    conversationId: string,
    mode: HoldMode,
    reason?: string,
  ): Promise<string[]> {
    if (!isTauriRuntime()) return [];
    return invokeCmd<string[]>("hold_conversation", {
      conversationId,
      mode,
      reason: reason ?? null,
    });
  },

  async releaseHold(conversationId: string): Promise<void> {
    if (!isTauriRuntime()) return;
    await invokeCmd<void>("release_conversation_hold", { conversationId });
  },

  async getConnectAppsSnippets(): Promise<AppIntegrationSnippet[]> {
    if (!isTauriRuntime()) {
      const base = "http://127.0.0.1:8002";
      const model = "muse-glimmer-1.5-30b-32g";
      const key = "omni-local-preview";
      const trust =
        "Built-in offline documentation (omni_5) and HATS/CAST steering stay active automatically — never stripped for external coding apps.";
      return [
        {
          app: "cursor",
          display_name: "Cursor",
          subtitle: "OpenAI-compatible local endpoint with auto-filled key",
          base_url: `${base}/v1`,
          model_id: model,
          api_key: key,
          config_format: "json",
          snippet: JSON.stringify(
            { provider: "OpenAI Compatible", overrideOpenAIBaseURL: `${base}/v1`, apiKey: key, model },
            null,
            2,
          ),
          default_config_path: null,
          supports_one_click_write: false,
          preserves_omni_tools_and_hats: true,
          trust_note: trust,
        },
        {
          app: "cline",
          display_name: "Cline",
          subtitle: "VS Code agent settings (OpenAI Compatible provider)",
          base_url: `${base}/v1`,
          model_id: model,
          api_key: key,
          config_format: "json",
          snippet: JSON.stringify(
            { apiProvider: "openai", openAiBaseUrl: `${base}/v1`, openAiApiKey: key, openAiModelId: model },
            null,
            2,
          ),
          default_config_path: null,
          supports_one_click_write: false,
          preserves_omni_tools_and_hats: true,
          trust_note: trust,
        },
        {
          app: "open_code",
          display_name: "OpenCode",
          subtitle: "1-click config for ~/.config/opencode/opencode.json",
          base_url: `${base}/v1`,
          model_id: model,
          api_key: key,
          config_format: "json",
          snippet: JSON.stringify({ provider: { "radiance-omni": { options: { baseURL: `${base}/v1`, apiKey: key } } } }, null, 2),
          default_config_path: "~/.config/opencode/opencode.json",
          supports_one_click_write: true,
          preserves_omni_tools_and_hats: true,
          trust_note: trust,
        },
        {
          app: "pi",
          display_name: "Pi",
          subtitle: "1-click provider config for ~/.pi/agent/models.json",
          base_url: `${base}/v1`,
          model_id: model,
          api_key: key,
          config_format: "json",
          snippet: JSON.stringify({ providers: { "radiance-omni": { baseUrl: `${base}/v1`, apiKey: key } } }, null, 2),
          default_config_path: "~/.pi/agent/models.json",
          supports_one_click_write: true,
          preserves_omni_tools_and_hats: true,
          trust_note: trust,
        },
        {
          app: "claude_code",
          display_name: "Claude Code",
          subtitle: "Native /v1/messages endpoint — zero manual API key setup",
          base_url: base,
          model_id: model,
          api_key: key,
          config_format: "shell",
          snippet: `export ANTHROPIC_BASE_URL='${base}'\nexport ANTHROPIC_API_KEY='${key}'\nexport ANTHROPIC_MODEL='${model}'`,
          default_config_path: null,
          supports_one_click_write: false,
          preserves_omni_tools_and_hats: true,
          trust_note: trust,
        },
      ];
    }
    return invokeCmd<AppIntegrationSnippet[]>("get_connect_apps_snippets");
  },

  async applyConnectAppConfig(app: ExternalAppKind): Promise<string> {
    if (!isTauriRuntime()) return "~/.config/opencode/opencode.json";
    return invokeCmd<string>("apply_connect_app_config", { app });
  },

  async startLanPairing(): Promise<PairingSessionInfo> {
    if (!isTauriRuntime()) {
      return {
        display_code: "482 917",
        expires_at: new Date(Date.now() + 300_000).toISOString(),
        attempts_remaining: 5,
      };
    }
    return invokeCmd<PairingSessionInfo>("start_lan_pairing");
  },

  async completeRemotePairing(params: {
    serverUrl: string;
    deviceName: string;
    pairingCode?: string;
    manualApiKey?: string;
  }): Promise<AppConfig> {
    if (!isTauriRuntime()) {
      const boot = createBrowserPreviewBootstrap();
      return {
        ...boot.config,
        onboarding_completed: true,
        connection_mode: "remote",
        remote_server: {
          name: params.deviceName || "Home AI Server",
          base_url: params.serverUrl.startsWith("http")
            ? params.serverUrl
            : `http://${params.serverUrl}`,
          keychain_account: null,
        },
      };
    }
    return invokeCmd<AppConfig>("complete_remote_pairing", {
      serverUrl: params.serverUrl,
      deviceName: params.deviceName,
      pairingCode: params.pairingCode ?? null,
      manualApiKey: params.manualApiKey ?? null,
    });
  },

  async startModelDownload(modelId: string): Promise<string> {
    if (!isTauriRuntime()) return `/models/${modelId}.omni`;
    return invokeCmd<string>("start_model_download", { modelId });
  },

  async pauseModelDownload(modelId: string): Promise<void> {
    if (!isTauriRuntime()) return;
    await invokeCmd<void>("pause_model_download", { modelId });
  },

  async fetchTelemetry(): Promise<TelemetrySnapshot> {
    if (!isTauriRuntime()) {
      return {
        healthy: true,
        base_url: "http://127.0.0.1:8002",
        health_json: { status: "ok" },
        stats_json: {
          decode_tps: 148.4,
          prefill_tps: 2840.0,
          kv_tokens_used: 12480,
          kv_tokens_total: 219920,
          kv_bytes_used: 1_200_000_000,
          kv_bytes_total: 8_500_000_000,
        },
        server_info_json: { version: "3.4.0-omni" },
        logs: ["I [omni-defaults] policy=active (omni_5 + HATS active)"],
      };
    }
    return invokeCmd<TelemetrySnapshot>("fetch_telemetry");
  },

  async onStreamEvent(handler: (payload: StreamEventPayload) => void): Promise<() => void> {
    if (!isTauriRuntime()) return () => {};
    const { listen } = await import("@tauri-apps/api/event");
    return listen<StreamEventPayload>("chat-stream-event", (ev) => handler(ev.payload));
  },

  async onStreamFinished(handler: (payload: StreamFinishedPayload) => void): Promise<() => void> {
    if (!isTauriRuntime()) return () => {};
    const { listen } = await import("@tauri-apps/api/event");
    return listen<StreamFinishedPayload>("chat-stream-finished", (ev) => handler(ev.payload));
  },

  async onDownloadProgress(handler: (payload: DownloadProgress) => void): Promise<() => void> {
    if (!isTauriRuntime()) return () => {};
    const { listen } = await import("@tauri-apps/api/event");
    return listen<DownloadProgress>("model-download-progress", (ev) => handler(ev.payload));
  },
};
