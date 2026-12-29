import { useRef, useState } from "react";
import {
  ArrowUp,
  ChevronDown,
  Computer,
  FileText,
  Globe,
  PanelLeft,
  Paperclip,
  Pause,
  Play,
  Plug,
  Square,
  TerminalSquare,
  X,
} from "lucide-react";
import {
  getAvailableModeOptions,
  STARTER_PROMPTS,
  THINKING_OPTIONS,
} from "../lib/copy";
import {
  extractAttachmentFromFile,
  MAX_ATTACHMENTS_PER_MESSAGE,
} from "../lib/markdown";
import type {
  AppConfig,
  AttachmentInput,
  ClassifiedModel,
  EngineSnapshot,
  HealthAdvisory,
  MessageRecord,
  ThinkingLevel,
} from "../types";
import { HealthBanner } from "./HealthBanner";
import { MessageBubble } from "./MessageBubble";

interface ChatWorkspaceProps {
  config: AppConfig;
  engine: EngineSnapshot;
  catalog: ClassifiedModel[];
  messages: MessageRecord[];
  isStreaming: boolean;
  isHeld: boolean;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onSelectModel: (model: ClassifiedModel) => void;
  onModeChange: (mode: string) => void;
  onThinkingChange: (level: ThinkingLevel) => void;
  onSendMessage: (
    content: string,
    attachments: AttachmentInput[],
    validatedMode: string,
  ) => Promise<void>;
  onPauseHold: () => void;
  onResumeHold: () => void;
  onStop: () => void;
  onOpenConnectApps: () => void;
  onToggleDeveloperDrawer: () => void;
  onAdvisoryAction: (advisory: HealthAdvisory) => void;
  onDismissAdvisory: () => void;
}

export function ChatWorkspace({
  config,
  engine,
  catalog,
  messages,
  isStreaming,
  isHeld,
  sidebarOpen,
  onToggleSidebar,
  onSelectModel,
  onModeChange,
  onThinkingChange,
  onSendMessage,
  onPauseHold,
  onResumeHold,
  onStop,
  onOpenConnectApps,
  onToggleDeveloperDrawer,
  onAdvisoryAction,
  onDismissAdvisory,
}: ChatWorkspaceProps) {
  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<AttachmentInput[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [composerError, setComposerError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeCatalogModel =
    catalog.find((m) => m.entry.id === config.active_model_id) ?? catalog[0];
  const modeOptions = getAvailableModeOptions(activeCatalogModel?.entry.profiles);
  const activeMode = modeOptions.some((m) => m.id === config.mode_profile)
    ? config.mode_profile
    : modeOptions[0]?.id ?? "auto";

  const addFiles = async (fileList: FileList | File[]) => {
    setComposerError(null);
    const remaining = Math.max(0, MAX_ATTACHMENTS_PER_MESSAGE - attachments.length);
    const files = Array.from(fileList).slice(0, remaining);
    if (Array.from(fileList).length > remaining) {
      setComposerError(
        `You can attach up to ${MAX_ATTACHMENTS_PER_MESSAGE} files per message.`,
      );
    }
    const added: AttachmentInput[] = [];
    for (const file of files) {
      try {
        added.push(await extractAttachmentFromFile(file));
      } catch (e) {
        setComposerError(e instanceof Error ? e.message : String(e));
      }
    }
    if (added.length > 0) {
      setAttachments((prev) => [...prev, ...added]);
    }
  };

  const handleSubmit = async () => {
    if (sending) return;
    const trimmed = draft.trim();
    if (!trimmed && attachments.length === 0) return;

    const toSendText = trimmed || "Please review the attached file(s).";
    const toSendAtts = attachments;
    setComposerError(null);
    setSending(true);
    setDraft("");
    setAttachments([]);
    try {
      await onSendMessage(toSendText, toSendAtts, activeMode);
    } catch (e) {
      // Restore draft & attachments on failure so user work is NEVER lost!
      setDraft(trimmed);
      setAttachments(toSendAtts);
      setComposerError(e instanceof Error ? e.message : String(e));
    } finally {
      setSending(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  return (
    <div
      className="relative flex flex-1 flex-col overflow-hidden bg-background"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        if (e.dataTransfer.files.length > 0) {
          void addFiles(e.dataTransfer.files);
        }
      }}
    >
      {/* Top Bar */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-border px-3.5">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleSidebar}
            aria-label="Toggle sidebar"
            aria-expanded={sidebarOpen}
            className="rounded-lg p-1.5 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <PanelLeft className="h-4 w-4" />
          </button>

          {/* Model Switcher */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setModelMenuOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-lg border border-border bg-card px-3 py-1.5 text-xs font-medium hover:bg-accent"
            >
              <span>{activeCatalogModel?.entry.display_name ?? "Select Model"}</span>
              <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" />
            </button>
            {modelMenuOpen && (
              <div className="absolute left-0 top-10 z-30 w-72 rounded-xl border border-border bg-popover p-1.5 shadow-lg">
                {catalog.map((m) => (
                  <button
                    key={m.entry.id}
                    type="button"
                    onClick={() => {
                      setModelMenuOpen(false);
                      onSelectModel(m);
                    }}
                    className={`flex w-full flex-col rounded-lg px-2.5 py-2 text-left text-xs hover:bg-accent ${
                      m.entry.id === activeCatalogModel?.entry.id ? "bg-accent/70 font-medium" : ""
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span>{m.entry.display_name}</span>
                      {m.installed ? (
                        <span className="text-[10px] text-ok">Installed</span>
                      ) : (
                        <span className="text-[10px] text-muted-foreground">Download…</span>
                      )}
                    </div>
                    <span className="text-[11px] text-muted-foreground">{m.fit_badge}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Local / Remote Location Pill */}
          <span className="hidden items-center gap-1.5 rounded-full border border-border bg-secondary/70 px-2.5 py-1 text-[11px] text-muted-foreground sm:inline-flex">
            {config.connection_mode === "remote" ? (
              <>
                <Globe className="h-3 w-3 text-primary" />
                {config.remote_server?.name ?? "Remote Server"}
              </>
            ) : (
              <>
                <Computer className="h-3 w-3 text-ok" />
                This Computer
              </>
            )}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenConnectApps}
            className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-card px-2.5 py-1.5 text-xs font-medium hover:bg-accent"
          >
            <Plug className="h-3.5 w-3.5 text-primary" />
            Connect Apps
          </button>
          <button
            type="button"
            onClick={onToggleDeveloperDrawer}
            title="Developer Drawer (Ctrl/Cmd+Shift+D)"
            aria-label="Toggle Developer Drawer"
            className={`rounded-lg border p-1.5 transition ${
              config.developer_drawer_open
                ? "border-primary bg-primary/15 text-primary"
                : "border-border bg-card text-muted-foreground hover:bg-accent hover:text-foreground"
            }`}
          >
            <TerminalSquare className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Drag & Drop Overlay */}
      {isDragging && (
        <div className="pointer-events-none absolute inset-0 z-40 flex items-center justify-center bg-background/80 backdrop-blur-xs">
          <div className="rounded-2xl border-2 border-dashed border-primary bg-card px-8 py-6 text-center">
            <p className="text-base font-medium">Drop files to attach locally</p>
            <p className="mt-1 text-xs text-muted-foreground">
              PDFs, CSVs, code files, text docs, and images stay 100% on your machine.
            </p>
          </div>
        </div>
      )}

      {/* Centered Chat Column */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-6">
          <HealthBanner
            advisory={engine.advisory}
            portFallbackNotice={engine.port_fallback_notice}
            onPrimaryAction={onAdvisoryAction}
            onDismiss={onDismissAdvisory}
          />

          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-16 text-center">
              <h2 className="text-xl font-semibold tracking-tight">How can I help today?</h2>
              <p className="mt-1.5 text-sm text-muted-foreground">
                Ask anything, drop in a PDF or CSV, or keep typing while I reply to steer me live.
              </p>
              <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-3">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setDraft(prompt)}
                    className="rounded-xl border border-border bg-card p-3.5 text-left text-xs text-muted-foreground transition hover:border-primary/40 hover:bg-accent/40 hover:text-foreground"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => <MessageBubble key={msg.id} message={msg} />)
          )}
        </div>
      </div>

      {/* Composer */}
      <div className="shrink-0 border-t border-border/70 bg-background px-4 py-3.5">
        <div className="mx-auto w-full max-w-3xl space-y-2.5">
          {composerError && (
            <div
              role="alert"
              className="flex items-center justify-between gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-foreground"
            >
              <span>{composerError}</span>
              <button
                type="button"
                aria-label="Dismiss composer error"
                onClick={() => setComposerError(null)}
                className="rounded p-0.5 text-muted-foreground hover:text-foreground"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {/* Mid-Flight Steering & Pause/Stop Bar */}
          {(isStreaming || isHeld) && (
            <div className="flex items-center justify-between rounded-xl border border-primary/30 bg-primary/8 px-3.5 py-2 text-xs">
              <span className="text-foreground">
                {isHeld
                  ? "Response paused cleanly. Resume or type a new direction below."
                  : "Streaming reply — keep typing and press Enter to steer mid-flight."}
              </span>
              <div className="flex items-center gap-1.5">
                {isHeld ? (
                  <button
                    type="button"
                    onClick={onResumeHold}
                    className="inline-flex items-center gap-1 rounded-lg border border-border bg-card px-2.5 py-1 text-xs font-medium hover:bg-accent"
                  >
                    <Play className="h-3 w-3" />
                    Resume
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onPauseHold}
                    className="inline-flex items-center gap-1 rounded-lg border border-border bg-card px-2.5 py-1 text-xs font-medium hover:bg-accent"
                  >
                    <Pause className="h-3 w-3" />
                    Pause
                  </button>
                )}
                <button
                  type="button"
                  onClick={onStop}
                  className="inline-flex items-center gap-1 rounded-lg border border-destructive/40 bg-destructive/15 px-2.5 py-1 text-xs font-medium text-foreground hover:bg-destructive/25"
                >
                  <Square className="h-3 w-3" />
                  Stop
                </button>
              </div>
            </div>
          )}

          {/* Pending Attachments */}
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {attachments.map((att, idx) => (
                <div
                  key={`${att.filename}-${idx}`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-card px-2.5 py-1 text-xs"
                >
                  {att.image_base64_preview ? (
                    <img
                      src={att.image_base64_preview}
                      alt={att.filename}
                      className="h-4 w-4 rounded object-cover"
                    />
                  ) : (
                    <FileText className="h-3.5 w-3.5 text-primary" />
                  )}
                  <span className="max-w-[160px] truncate">{att.filename}</span>
                  <button
                    type="button"
                    aria-label={`Remove ${att.filename}`}
                    onClick={() => setAttachments((prev) => prev.filter((_, i) => i !== idx))}
                    className="text-muted-foreground hover:text-foreground"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Input Box */}
          <div className="rounded-2xl border border-input bg-card p-2.5 shadow-xs focus-within:ring-2 focus-within:ring-ring/50">
            <textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                isStreaming || isHeld
                  ? "Type a correction to steer mid-flight..."
                  : "Message Radiance Omni, or drop a PDF, CSV, code file, or image..."
              }
              className="w-full resize-none bg-transparent px-1.5 py-1 text-sm placeholder:text-muted-foreground focus:outline-none"
            />

            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files) void addFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1 rounded-lg border border-border bg-secondary/70 px-2.5 py-1 text-xs text-muted-foreground hover:bg-accent hover:text-foreground"
                >
                  <Paperclip className="h-3.5 w-3.5" />
                  Attach
                </button>

                {/* Plain-English Mode Selector */}
                <label className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                  <span>Mode:</span>
                  <select
                    aria-label="Mode"
                    value={activeMode}
                    onChange={(e) => onModeChange(e.target.value)}
                    className="rounded-lg border border-border bg-secondary/70 px-2 py-1 text-xs text-foreground focus:outline-none"
                  >
                    {modeOptions.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>

                {/* Plain-English Thinking Selector */}
                <label className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                  <span>Thinking:</span>
                  <select
                    aria-label="Thinking"
                    value={config.thinking_level}
                    onChange={(e) => onThinkingChange(e.target.value as ThinkingLevel)}
                    className="rounded-lg border border-border bg-secondary/70 px-2 py-1 text-xs text-foreground focus:outline-none"
                  >
                    {THINKING_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <button
                type="button"
                onClick={() => void handleSubmit()}
                disabled={sending || (!draft.trim() && attachments.length === 0)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-primary px-3.5 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-40"
              >
                <ArrowUp className="h-3.5 w-3.5" />
                {isStreaming || isHeld ? "Steer" : "Send"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
