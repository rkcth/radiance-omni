import { useCallback, useEffect, useRef, useState } from "react";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { CommandPalette, type PaletteAction } from "./components/CommandPalette";
import { ConnectAppsModal } from "./components/ConnectAppsModal";
import { DeveloperDrawer } from "./components/DeveloperDrawer";
import { ModelsModal } from "./components/ModelsModal";
import { Onboarding } from "./components/Onboarding";
import { Sidebar } from "./components/Sidebar";
import { getAvailableModeOptions } from "./lib/copy";
import { desktopApi, type StreamFinishedPayload } from "./lib/tauri";
import type {
  AppConfig,
  AttachmentInput,
  BootstrapPayload,
  ClassifiedModel,
  ConversationSummary,
  DownloadProgress,
  EngineSnapshot,
  HealthAdvisory,
  MessageRecord,
  StreamEventPayload,
  ThinkingLevel,
  WorkloadPreset,
} from "./types";

function applyStreamEventToMessage(m: MessageRecord, payload: StreamEventPayload): MessageRecord {
  const ev = payload.event;
  if (ev.kind === "content_delta") {
    return { ...m, content: m.content + ev.text };
  }
  if (ev.kind === "thinking_delta") {
    return { ...m, thinking: m.thinking + ev.text };
  }
  if (ev.kind === "omni_tool_pill") {
    const exists = m.tool_pills.some((p) => p.id === ev.pill.id);
    return {
      ...m,
      tool_pills: exists
        ? m.tool_pills.map((p) => (p.id === ev.pill.id ? ev.pill : p))
        : [...m.tool_pills, ev.pill],
    };
  }
  return m;
}

export function App() {
  const [bootstrap, setBootstrap] = useState<BootstrapPayload | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [engine, setEngine] = useState<EngineSnapshot | null>(null);
  const [catalog, setCatalog] = useState<ClassifiedModel[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageRecord[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [connectAppsOpen, setConnectAppsOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isHeld, setIsHeld] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);

  // Refs for cancellation-safe listener scoping, early-delta buffering, and async request ordering.
  const activeConvIdRef = useRef<string | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const pendingEventsRef = useRef<Map<string, StreamEventPayload[]>>(new Map());
  const pendingFinishRef = useRef<Map<string, StreamFinishedPayload>>(new Map());
  const selectReqSeqRef = useRef(0);
  const searchReqSeqRef = useRef(0);

  useEffect(() => {
    activeConvIdRef.current = activeConvId;
  }, [activeConvId]);

  const loadBootstrap = useCallback(async () => {
    const data = await desktopApi.getBootstrap();
    setBootstrap(data);
    setConfig(data.config);
    setEngine(data.engine);
    setCatalog(data.catalog);
    setConversations(data.conversations);
    if (data.conversations.length > 0 && !activeConvIdRef.current) {
      const firstId = data.conversations[0].id;
      activeConvIdRef.current = firstId;
      setActiveConvId(firstId);
      const msgs = await desktopApi.getMessages(firstId);
      if (activeConvIdRef.current === firstId) {
        setMessages(msgs);
      }
    }
  }, []);

  useEffect(() => {
    void loadBootstrap();
  }, [loadBootstrap]);

  // Register Tauri event listeners ONCE on mount with StrictMode-safe disposal guard.
  useEffect(() => {
    let disposed = false;
    const unsubs: (() => void)[] = [];

    const register = (p: Promise<() => void>) => {
      void p.then((unsub) => {
        if (disposed) {
          unsub();
        } else {
          unsubs.push(unsub);
        }
      });
    };

    register(
      desktopApi.onStreamEvent((payload) => {
        if (activeConvIdRef.current !== payload.conversation_id) return;
        setMessages((prev) => {
          const found = prev.some((m) => m.id === payload.message_id);
          if (!found) {
            // Buffer fast first tokens that arrive before `sendOrSteerMessage` promise resolves.
            const queue = pendingEventsRef.current.get(payload.message_id) ?? [];
            queue.push(payload);
            pendingEventsRef.current.set(payload.message_id, queue);
            return prev;
          }
          return prev.map((m) =>
            m.id === payload.message_id ? applyStreamEventToMessage(m, payload) : m,
          );
        });
      }),
    );

    register(
      desktopApi.onStreamFinished((payload) => {
        if (activeRunIdRef.current === payload.run_id) {
          setIsStreaming(false);
          setIsHeld(payload.status === "held");
          activeRunIdRef.current = null;
        }
        if (activeConvIdRef.current !== payload.conversation_id) return;
        setMessages((prev) => {
          const found = prev.some((m) => m.id === payload.message_id);
          if (!found) {
            pendingFinishRef.current.set(payload.message_id, payload);
            return prev;
          }
          return prev.map((m) =>
            m.id === payload.message_id
              ? {
                  ...m,
                  status: payload.status,
                  thinking_duration_ms:
                    payload.thinking_duration_ms > 0
                      ? payload.thinking_duration_ms
                      : m.thinking_duration_ms,
                }
              : m,
          );
        });
      }),
    );

    register(
      desktopApi.onDownloadProgress((prog) => {
        setDownloadProgress(prog);
        if (prog.phase === "ready") {
          void loadBootstrap();
        }
      }),
    );

    return () => {
      disposed = true;
      for (const unsub of unsubs) {
        unsub();
      }
    };
  }, [loadBootstrap]);

  // Global keyboard shortcuts: Cmd/Ctrl+Shift+D (Developer Drawer), Cmd/Ctrl+K (Quick Actions)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        setConfig((prev) => {
          if (!prev) return prev;
          const next = { ...prev, developer_drawer_open: !prev.developer_drawer_open };
          void desktopApi.updateConfig(next);
          return next;
        });
      } else if (mod && !e.shiftKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === "Escape" && isStreaming && activeConvId) {
        void desktopApi.holdConversation(activeConvId, "cancel", "User pressed Escape");
        activeRunIdRef.current = null;
        setIsStreaming(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeConvId, isStreaming]);

  const persistConfig = async (patch: Partial<AppConfig>) => {
    if (!config) return;
    const next = { ...config, ...patch };
    setConfig(next);
    await desktopApi.updateConfig(next);
  };

  const handleNewChat = async () => {
    const conv = await desktopApi.createConversation("New Chat");
    setConversations((prev) => [conv, ...prev]);
    activeConvIdRef.current = conv.id;
    activeRunIdRef.current = null;
    setActiveConvId(conv.id);
    setMessages([]);
    setIsStreaming(false);
    setIsHeld(false);
  };

  const handleSelectConversation = async (id: string) => {
    const seq = ++selectReqSeqRef.current;
    activeConvIdRef.current = id;
    activeRunIdRef.current = null;
    setActiveConvId(id);
    setIsStreaming(false);
    setIsHeld(false);
    const msgs = await desktopApi.getMessages(id);
    if (selectReqSeqRef.current === seq && activeConvIdRef.current === id) {
      setMessages(msgs);
    }
  };

  const handleDeleteConversation = async (id: string) => {
    await desktopApi.deleteConversation(id);
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeConvId === id) {
      activeConvIdRef.current = null;
      activeRunIdRef.current = null;
      setActiveConvId(null);
      setMessages([]);
    }
  };

  const handleSearchChange = async (q: string) => {
    setSearchQuery(q);
    const seq = ++searchReqSeqRef.current;
    const list = await desktopApi.listConversations(q.trim() || undefined);
    if (searchReqSeqRef.current === seq && (list.length > 0 || q.trim().length > 0)) {
      setConversations(list);
    }
  };

  const reconcileModeForModel = (model: ClassifiedModel, currentMode: string): string => {
    if (model.entry.profiles.includes(currentMode)) return currentMode;
    return model.entry.profiles[0] ?? "auto";
  };

  const handleDownloadAndActivateModel = async (model: ClassifiedModel) => {
    const path = model.installed
      ? model.installed_path ?? model.entry.filename
      : await desktopApi.startModelDownload(model.entry.id);
    const snap = await desktopApi.switchModel(model.entry.id, path, config?.workload_preset);
    setEngine(snap);
    const nextMode = reconcileModeForModel(model, config?.mode_profile ?? "auto");
    await persistConfig({
      onboarding_completed: true,
      active_model_id: model.entry.id,
      active_model_path: path,
      mode_profile: nextMode,
    });
    await loadBootstrap();
  };

  // Selecting an uninstalled model from the top bar opens ModelsModal for explicit size confirmation.
  const handleSelectModelFromTopBar = async (model: ClassifiedModel) => {
    if (!model.installed) {
      setModelsOpen(true);
      return;
    }
    await handleDownloadAndActivateModel(model);
  };

  const handleWorkloadPresetChange = async (preset: WorkloadPreset) => {
    await persistConfig({ workload_preset: preset });
    if (
      config &&
      config.connection_mode === "local" &&
      config.active_model_id &&
      config.active_model_path
    ) {
      try {
        const snap = await desktopApi.switchModel(
          config.active_model_id,
          config.active_model_path,
          preset,
        );
        setEngine(snap);
      } catch {
        /* surface advisory in DeveloperDrawer / HealthBanner on next telemetry refresh */
      }
    }
  };

  const handleSendMessage = async (
    content: string,
    attachments: AttachmentInput[],
    validatedMode: string,
  ) => {
    if (!config) return;
    let convId = activeConvId;
    if (!convId) {
      const conv = await desktopApi.createConversation(content.slice(0, 48));
      setConversations((prev) => [conv, ...prev]);
      convId = conv.id;
      activeConvIdRef.current = conv.id;
      setActiveConvId(conv.id);
    }

    const shouldSteer = isStreaming || isHeld;
    const prevMessages = messages;
    if (shouldSteer) {
      setMessages((prev) =>
        prev.map((m) =>
          m.status === "streaming" || m.status === "held" ? { ...m, status: "steered" } : m,
        ),
      );
    }

    setIsHeld(false);
    setIsStreaming(true);

    try {
      const res = await desktopApi.sendOrSteerMessage({
        conversation_id: convId,
        content,
        model_id: config.active_model_id ?? catalog[0]?.entry.id ?? "default",
        mode_profile: validatedMode,
        thinking_level: config.thinking_level,
        attachments,
        steer_if_active: shouldSteer,
      });

      activeRunIdRef.current = res.run_id;

      // Replay any early deltas/finish that arrived before `sendOrSteerMessage` resolved.
      let asst = res.assistant_message;
      const buffered = pendingEventsRef.current.get(asst.id);
      if (buffered) {
        pendingEventsRef.current.delete(asst.id);
        for (const ev of buffered) {
          asst = applyStreamEventToMessage(asst, ev);
        }
      }
      const bufferedFinish = pendingFinishRef.current.get(asst.id);
      if (bufferedFinish) {
        pendingFinishRef.current.delete(asst.id);
        asst = {
          ...asst,
          status: bufferedFinish.status,
          thinking_duration_ms:
            bufferedFinish.thinking_duration_ms > 0
              ? bufferedFinish.thinking_duration_ms
              : asst.thinking_duration_ms,
        };
      }

      if (activeConvIdRef.current === convId) {
        setMessages((prev) => [...prev, res.user_message, asst]);
      }
      if (asst.status !== "streaming") {
        activeRunIdRef.current = null;
        setIsStreaming(false);
        setIsHeld(asst.status === "held");
      }
    } catch (err) {
      // Restore prior state cleanly so UI never locks in streaming mode.
      setMessages(prevMessages);
      setIsStreaming(false);
      setIsHeld(false);
      activeRunIdRef.current = null;
      throw err;
    }
  };

  const handlePauseHold = async () => {
    if (!activeConvId) return;
    await desktopApi.holdConversation(activeConvId, "finish_and_hold", "User clicked Pause");
    setIsHeld(true);
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) => (m.status === "streaming" ? { ...m, status: "held" } : m)),
    );
  };

  const handleResumeHold = async () => {
    if (!activeConvId) return;
    await desktopApi.releaseHold(activeConvId);
    setIsHeld(false);
  };

  const handleStop = async () => {
    if (!activeConvId) return;
    await desktopApi.holdConversation(activeConvId, "cancel", "User clicked Stop");
    activeRunIdRef.current = null;
    setIsStreaming(false);
    setIsHeld(false);
    setMessages((prev) =>
      prev.map((m) => (m.status === "streaming" ? { ...m, status: "stopped" } : m)),
    );
  };

  const handleAdvisoryAction = (adv: HealthAdvisory) => {
    if (adv.code === "gpu_oom") {
      setModelsOpen(true);
    } else {
      void persistConfig({ developer_drawer_open: true });
    }
  };

  if (!bootstrap || !config || !engine) {
    return (
      <div className="flex h-screen items-center justify-center bg-background text-sm text-muted-foreground">
        Starting Radiance Omni...
      </div>
    );
  }

  if (!config.onboarding_completed) {
    return (
      <Onboarding
        hardware={bootstrap.hardware}
        catalog={catalog}
        downloadProgress={downloadProgress}
        onStartLocalModel={handleDownloadAndActivateModel}
        onConnectRemote={async (params) => {
          const updatedConfig = await desktopApi.completeRemotePairing(params);
          setConfig(updatedConfig);
        }}
        onSkipToChat={() => void persistConfig({ onboarding_completed: true })}
      />
    );
  }

  const activeCatalogModel =
    catalog.find((m) => m.entry.id === config.active_model_id) ?? catalog[0];
  const dynamicModeActions: PaletteAction[] = getAvailableModeOptions(
    activeCatalogModel?.entry.profiles,
  ).map((opt) => ({
    id: `mode-${opt.id}`,
    label: `Switch Mode → ${opt.label}`,
    keywords: `mode ${opt.id} ${opt.label} ${opt.description}`,
    run: () => void persistConfig({ mode_profile: opt.id }),
  }));

  const paletteActions: PaletteAction[] = [
    {
      id: "new-chat",
      label: "New Chat",
      keywords: "new conversation reset",
      run: () => void handleNewChat(),
    },
    ...dynamicModeActions,
    {
      id: "connect-apps",
      label: "Connect Apps (Cursor, Cline, OpenCode, Pi, Claude Code)",
      keywords: "cursor cline opencode pi claude code api url",
      run: () => setConnectAppsOpen(true),
    },
    {
      id: "models",
      label: "Manage & Download Models",
      keywords: "models switch download storage",
      run: () => setModelsOpen(true),
    },
    {
      id: "dev-drawer",
      label: config.developer_drawer_open ? "Hide Developer Drawer" : "Open Developer Drawer",
      keywords: "metrics logs telemetry kv vram debug",
      run: () => void persistConfig({ developer_drawer_open: !config.developer_drawer_open }),
    },
  ];

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-background text-foreground">
      <Sidebar
        open={sidebarOpen}
        conversations={conversations}
        activeConversationId={activeConvId}
        searchQuery={searchQuery}
        onSearchChange={(q) => void handleSearchChange(q)}
        onNewChat={() => void handleNewChat()}
        onSelectConversation={(id) => void handleSelectConversation(id)}
        onDeleteConversation={(id) => void handleDeleteConversation(id)}
        onOpenModels={() => setModelsOpen(true)}
        onOpenConnectApps={() => setConnectAppsOpen(true)}
      />

      <ChatWorkspace
        config={config}
        engine={engine}
        catalog={catalog}
        messages={messages}
        isStreaming={isStreaming}
        isHeld={isHeld}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        onSelectModel={(m) => void handleSelectModelFromTopBar(m)}
        onModeChange={(mode) => void persistConfig({ mode_profile: mode })}
        onThinkingChange={(level: ThinkingLevel) =>
          void persistConfig({ thinking_level: level })
        }
        onSendMessage={handleSendMessage}
        onPauseHold={() => void handlePauseHold()}
        onResumeHold={() => void handleResumeHold()}
        onStop={() => void handleStop()}
        onOpenConnectApps={() => setConnectAppsOpen(true)}
        onToggleDeveloperDrawer={() =>
          void persistConfig({ developer_drawer_open: !config.developer_drawer_open })
        }
        onAdvisoryAction={handleAdvisoryAction}
        onDismissAdvisory={() => setEngine((prev) => (prev ? { ...prev, advisory: null } : prev))}
      />

      <DeveloperDrawer
        open={config.developer_drawer_open}
        engine={engine}
        workloadPreset={config.workload_preset}
        onWorkloadPresetChange={(preset) => void handleWorkloadPresetChange(preset)}
        onClose={() => void persistConfig({ developer_drawer_open: false })}
      />

      <ModelsModal
        open={modelsOpen}
        hardware={bootstrap.hardware}
        catalog={catalog}
        activeModelId={config.active_model_id}
        downloadProgress={downloadProgress}
        onClose={() => setModelsOpen(false)}
        onDownload={(m) => void handleDownloadAndActivateModel(m)}
        onPauseDownload={(id) => void desktopApi.pauseModelDownload(id)}
        onSwitchModel={(m) => {
          void handleDownloadAndActivateModel(m);
          setModelsOpen(false);
        }}
      />

      <ConnectAppsModal open={connectAppsOpen} onClose={() => setConnectAppsOpen(false)} />

      <CommandPalette
        open={paletteOpen}
        actions={paletteActions}
        onClose={() => setPaletteOpen(false)}
      />
    </div>
  );
}
