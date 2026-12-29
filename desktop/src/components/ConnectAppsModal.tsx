import { useEffect, useState } from "react";
import { Check, Copy, ShieldCheck, Smartphone, Sparkles, X } from "lucide-react";
import { desktopApi } from "../lib/tauri";
import type {
  AppIntegrationSnippet,
  ExternalAppKind,
  PairingSessionInfo,
} from "../types";

interface ConnectAppsModalProps {
  open: boolean;
  onClose: () => void;
}

export function ConnectAppsModal({ open, onClose }: ConnectAppsModalProps) {
  const [snippets, setSnippets] = useState<AppIntegrationSnippet[]>([]);
  const [selectedApp, setSelectedApp] = useState<ExternalAppKind>("cursor");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [appliedPath, setAppliedPath] = useState<string | null>(null);
  const [pairing, setPairing] = useState<PairingSessionInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setAppliedPath(null);
    setError(null);
    void desktopApi
      .getConnectAppsSnippets()
      .then((list) => {
        setSnippets(list);
        if (list.length > 0 && !list.some((s) => s.app === selectedApp)) {
          setSelectedApp(list[0].app);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [open, selectedApp]);

  if (!open) return null;

  const active = snippets.find((s) => s.app === selectedApp) ?? snippets[0];

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      /* ignore in headless env */
    }
  };

  const handleApply = async (app: ExternalAppKind) => {
    setError(null);
    setAppliedPath(null);
    try {
      const path = await desktopApi.applyConnectAppConfig(app);
      setAppliedPath(path);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleStartPairing = async () => {
    setError(null);
    try {
      const info = await desktopApi.startLanPairing();
      setPairing(info);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Connect Apps"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-xs"
    >
      <div className="flex max-h-[88vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-border bg-card shadow-2xl">
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <div>
            <h2 className="text-base font-semibold">Connect Other Apps</h2>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Use your running Radiance Omni model in Cursor, Cline, OpenCode, Pi, or Claude Code —
              zero manual API key setup.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Connect Apps"
            className="rounded-lg p-1.5 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {/* App Selector Tabs */}
          <div className="flex flex-wrap gap-1.5">
            {snippets.map((s) => (
              <button
                key={s.app}
                type="button"
                onClick={() => {
                  setSelectedApp(s.app);
                  setAppliedPath(null);
                }}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  s.app === selectedApp
                    ? "border-primary bg-primary/15 text-primary"
                    : "border-border bg-secondary/60 text-muted-foreground hover:bg-accent hover:text-foreground"
                }`}
              >
                {s.display_name}
              </button>
            ))}
          </div>

          {error && (
            <div className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-foreground">
              {error}
            </div>
          )}

          {active && (
            <div className="space-y-3 rounded-xl border border-border bg-background/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold">{active.display_name}</h3>
                  <p className="text-xs text-muted-foreground">{active.subtitle}</p>
                </div>
                <div className="flex items-center gap-2">
                  {active.supports_one_click_write && (
                    <button
                      type="button"
                      onClick={() => void handleApply(active.app)}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      Auto-Configure {active.display_name}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void handleCopy(active.app, active.snippet)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-secondary px-3 py-1.5 text-xs font-medium hover:bg-accent"
                  >
                    {copiedId === active.app ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    {copiedId === active.app ? "Copied" : "Copy Config"}
                  </button>
                </div>
              </div>

              {appliedPath && (
                <p className="rounded-lg bg-ok/15 px-3 py-1.5 text-xs text-ok">
                  Saved cleanly to {appliedPath} (previous config backed up).
                </p>
              )}

              <div className="grid gap-2 text-xs sm:grid-cols-2">
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-3 py-2">
                  <span className="truncate font-mono text-[11px]">{active.base_url}</span>
                  <button
                    type="button"
                    onClick={() => void handleCopy("url", active.base_url)}
                    className="ml-2 shrink-0 text-[11px] text-primary hover:underline"
                  >
                    {copiedId === "url" ? "Copied" : "Copy URL"}
                  </button>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-3 py-2">
                  <span className="truncate font-mono text-[11px]">{active.model_id}</span>
                  <button
                    type="button"
                    onClick={() => void handleCopy("model", active.model_id)}
                    className="ml-2 shrink-0 text-[11px] text-primary hover:underline"
                  >
                    {copiedId === "model" ? "Copied" : "Copy Model"}
                  </button>
                </div>
              </div>

              <pre className="overflow-x-auto rounded-lg border border-border bg-card p-3 font-mono text-xs leading-relaxed text-foreground">
                <code>{active.snippet}</code>
              </pre>

              <p className="flex items-start gap-2 rounded-lg bg-secondary/60 px-3 py-2 text-[11px] text-muted-foreground">
                <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ok" />
                <span>{active.trust_note}</span>
              </p>
            </div>
          )}

          {/* 6-Digit LAN / Tailscale Pairing Section */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-secondary/35 p-4">
            <div className="space-y-0.5">
              <p className="flex items-center gap-1.5 text-xs font-semibold">
                <Smartphone className="h-3.5 w-3.5 text-primary" />
                Pair Another Computer Over LAN or Tailscale
              </p>
              <p className="text-[11px] text-muted-foreground">
                Generate a 1-time 6-digit code (valid 5 minutes) instead of copying long API tokens.
              </p>
            </div>
            {pairing ? (
              <div className="flex items-center gap-2.5">
                <span className="rounded-lg border border-primary/40 bg-primary/10 px-3 py-1.5 font-mono text-base font-semibold tracking-widest text-primary">
                  {pairing.display_code}
                </span>
                <button
                  type="button"
                  onClick={() => void handleStartPairing()}
                  className="text-xs text-muted-foreground hover:text-foreground hover:underline"
                >
                  Refresh
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => void handleStartPairing()}
                className="rounded-lg border border-border bg-card px-3 py-1.5 text-xs font-medium hover:bg-accent"
              >
                Pair Another Device
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
