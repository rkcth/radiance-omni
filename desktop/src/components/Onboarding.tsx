import { useState } from "react";
import { Check, Cpu, Download, Globe, Loader2, Sparkles } from "lucide-react";
import { formatBytesGb, formatHardwareSummary } from "../lib/copy";
import type { ClassifiedModel, DownloadProgress, HardwareInfo } from "../types";
import { Logo } from "./Logo";

interface OnboardingProps {
  hardware: HardwareInfo;
  catalog: ClassifiedModel[];
  downloadProgress: DownloadProgress | null;
  onStartLocalModel: (model: ClassifiedModel) => Promise<void>;
  onConnectRemote: (params: {
    serverUrl: string;
    deviceName: string;
    pairingCode?: string;
  }) => Promise<void>;
  onSkipToChat: () => void;
}

export function Onboarding({
  hardware,
  catalog,
  downloadProgress,
  onStartLocalModel,
  onConnectRemote,
  onSkipToChat,
}: OnboardingProps) {
  const defaultMode = hardware.total_vram_gb >= 12 ? "local" : "remote";
  const [choice, setChoice] = useState<"local" | "remote">(defaultMode);
  const [serverUrl, setServerUrl] = useState("home-rig:8002");
  const [deviceName, setDeviceName] = useState("Home AI Server");
  const [pairingCode, setPairingCode] = useState("");
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [remoteBusy, setRemoteBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const hero = catalog.find((m) => m.is_hero) ?? catalog[0];
  const runnerUps = catalog.filter((m) => m.entry.id !== hero?.entry.id && m.fit_tier !== "too_large").slice(0, 2);

  const handleLocalStart = async (model: ClassifiedModel) => {
    setError(null);
    setBusyModelId(model.entry.id);
    try {
      await onStartLocalModel(model);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyModelId(null);
    }
  };

  const handleRemoteConnect = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setRemoteBusy(true);
    try {
      await onConnectRemote({
        serverUrl,
        deviceName,
        pairingCode: pairingCode.trim() || undefined,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemoteBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-background px-6 py-10">
      <div className="w-full max-w-3xl space-y-8">
        <div className="flex flex-col items-center text-center">
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/15 text-primary">
            <Logo className="h-7 w-7" />
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">Welcome to Radiance Omni</h1>
          <p className="mt-1.5 text-sm text-muted-foreground">
            Private, fast AI running on your own hardware — ready in two clicks.
          </p>
        </div>

        {/* Step 1: 2-Card Fork */}
        <section className="space-y-3">
          <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Step 1 of 2 · Where should AI run?
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            <button
              type="button"
              onClick={() => setChoice("local")}
              className={`flex flex-col items-start rounded-xl border p-4 text-left transition ${
                choice === "local"
                  ? "border-primary bg-primary/8 ring-1 ring-primary"
                  : "border-border bg-card hover:bg-accent/40"
              }`}
            >
              <div className="flex w-full items-center justify-between">
                <span className="flex items-center gap-2 font-medium">
                  <Cpu className="h-4 w-4 text-primary" />
                  Run on this computer
                </span>
                {choice === "local" && <Check className="h-4 w-4 text-primary" />}
              </div>
              <p className="mt-2 text-xs text-muted-foreground">{formatHardwareSummary(hardware)}</p>
            </button>

            <button
              type="button"
              onClick={() => setChoice("remote")}
              className={`flex flex-col items-start rounded-xl border p-4 text-left transition ${
                choice === "remote"
                  ? "border-primary bg-primary/8 ring-1 ring-primary"
                  : "border-border bg-card hover:bg-accent/40"
              }`}
            >
              <div className="flex w-full items-center justify-between">
                <span className="flex items-center gap-2 font-medium">
                  <Globe className="h-4 w-4 text-primary" />
                  Connect to my AI server
                </span>
                {choice === "remote" && <Check className="h-4 w-4 text-primary" />}
              </div>
              <p className="mt-2 text-xs text-muted-foreground">
                Use a GPU PC or home server over your local network or Tailscale.
              </p>
            </button>
          </div>
        </section>

        {error && (
          <div
            role="alert"
            className="rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-2.5 text-sm text-foreground"
          >
            {error}
          </div>
        )}

        {/* Step 2: Local Hero Model Picker OR Remote Pairing */}
        {choice === "local" ? (
          <section className="space-y-4">
            <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Step 2 of 2 · Choose your first model
            </p>

            {hero && (
              <div className="rounded-2xl border border-primary/40 bg-card p-5 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-primary/15 px-2.5 py-0.5 text-xs font-medium text-primary">
                    <Sparkles className="h-3.5 w-3.5" />
                    Best for your computer
                  </span>
                  <span className="rounded-full bg-ok/15 px-2.5 py-0.5 text-xs font-medium text-ok">
                    {hero.fit_badge}
                  </span>
                </div>

                <h2 className="mt-3 text-lg font-semibold">{hero.entry.display_name}</h2>
                <p className="mt-1 text-sm text-muted-foreground">{hero.entry.tagline}</p>
                <p className="mt-2 text-xs text-muted-foreground">
                  Download size: {formatBytesGb(hero.entry.size_bytes)} · Includes offline docs,
                  exact calculator, and built-in writing modes.
                </p>

                {downloadProgress && downloadProgress.model_id === hero.entry.id && (
                  <div className="mt-3 space-y-1.5">
                    <div className="flex justify-between text-xs text-muted-foreground">
                      <span>
                        {downloadProgress.phase === "verifying"
                          ? "Verifying download..."
                          : "Downloading..."}
                      </span>
                      <span className="num">
                        {formatBytesGb(downloadProgress.downloaded_bytes)} /{" "}
                        {formatBytesGb(downloadProgress.total_bytes)}
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-secondary">
                      <div
                        className="h-full bg-primary transition-all"
                        style={{
                          width: `${Math.min(
                            100,
                            (downloadProgress.downloaded_bytes /
                              Math.max(1, downloadProgress.total_bytes)) *
                              100,
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                  <button
                    type="button"
                    disabled={busyModelId !== null}
                    onClick={() => handleLocalStart(hero)}
                    className="inline-flex items-center gap-2 rounded-xl bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground shadow-sm hover:opacity-90 disabled:opacity-60"
                  >
                    {busyModelId === hero.entry.id ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Download className="h-4 w-4" />
                    )}
                    {hero.installed
                      ? "Start Chatting"
                      : `Download & Start (${formatBytesGb(hero.entry.size_bytes)})`}
                  </button>

                  <button
                    type="button"
                    onClick={onSkipToChat}
                    className="text-xs text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
                  >
                    Open chat workspace now
                  </button>
                </div>
              </div>
            )}

            {runnerUps.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs text-muted-foreground">Other great options for your computer:</p>
                <div className="grid gap-3 sm:grid-cols-2">
                  {runnerUps.map((m) => (
                    <div
                      key={m.entry.id}
                      className="flex flex-col justify-between rounded-xl border border-border bg-card p-4"
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <h3 className="text-sm font-medium">{m.entry.display_name}</h3>
                          <span className="num text-xs text-muted-foreground">
                            {formatBytesGb(m.entry.size_bytes)}
                          </span>
                        </div>
                        <p className="mt-1 text-xs text-muted-foreground">{m.fit_badge}</p>
                        <p className="mt-1.5 text-xs text-muted-foreground">{m.entry.tagline}</p>
                      </div>
                      <button
                        type="button"
                        disabled={busyModelId !== null}
                        onClick={() => handleLocalStart(m)}
                        className="mt-3 w-full rounded-lg border border-border bg-secondary px-3 py-1.5 text-xs font-medium hover:bg-accent disabled:opacity-50"
                      >
                        {m.installed ? "Use This Model" : "Download & Start"}
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        ) : (
          <form
            onSubmit={handleRemoteConnect}
            className="space-y-4 rounded-2xl border border-border bg-card p-5"
          >
            <div>
              <h2 className="text-base font-semibold">Connect to a remote AI server</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                Enter your home server address (LAN or Tailscale). If pairing is enabled, enter the
                6-digit code shown on your server.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">Server Address</span>
                <input
                  type="text"
                  required
                  value={serverUrl}
                  onChange={(e) => setServerUrl(e.target.value)}
                  placeholder="home-rig:8002 or 100.64.0.12:8002"
                  className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring"
                />
              </label>
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">Friendly Name</span>
                <input
                  type="text"
                  value={deviceName}
                  onChange={(e) => setDeviceName(e.target.value)}
                  placeholder="Home GPU Rig"
                  className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring"
                />
              </label>
            </div>
            <label className="block space-y-1 text-xs">
              <span className="text-muted-foreground">
                6-Digit Pairing Code (optional for open LAN servers)
              </span>
              <input
                type="text"
                value={pairingCode}
                onChange={(e) => setPairingCode(e.target.value)}
                placeholder="482 917"
                className="w-48 rounded-lg border border-input bg-background px-3 py-2 font-mono text-sm tracking-widest focus:outline-none focus:ring-2 focus:ring-ring"
              />
            </label>
            <div className="flex items-center justify-between pt-1">
              <button
                type="submit"
                disabled={remoteBusy}
                className="inline-flex items-center gap-2 rounded-xl bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-60"
              >
                {remoteBusy && <Loader2 className="h-4 w-4 animate-spin" />}
                Connect & Start Chatting
              </button>
              <button
                type="button"
                onClick={onSkipToChat}
                className="text-xs text-muted-foreground hover:text-foreground hover:underline"
              >
                Skip for now
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
