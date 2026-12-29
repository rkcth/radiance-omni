import { useEffect, useState } from "react";
import { Activity, ExternalLink, RefreshCw, Terminal, X } from "lucide-react";
import { WORKLOAD_PRESETS } from "../lib/copy";
import { desktopApi } from "../lib/tauri";
import type { EngineSnapshot, TelemetrySnapshot, WorkloadPreset } from "../types";

interface DeveloperDrawerProps {
  open: boolean;
  engine: EngineSnapshot;
  workloadPreset: WorkloadPreset;
  onWorkloadPresetChange: (preset: WorkloadPreset) => void;
  onClose: () => void;
}

export function DeveloperDrawer({
  open,
  engine,
  workloadPreset,
  onWorkloadPresetChange,
  onClose,
}: DeveloperDrawerProps) {
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [showDashboardFrame, setShowDashboardFrame] = useState(false);

  const refresh = async () => {
    try {
      const snap = await desktopApi.fetchTelemetry();
      setTelemetry(snap);
    } catch {
      /* ignore transient poll error */
    }
  };

  useEffect(() => {
    if (!open) return;
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [open]);

  if (!open) return null;

  const stats = (telemetry?.stats_json ?? {}) as Record<string, unknown>;
  const decodeTps = typeof stats.decode_tps === "number" ? stats.decode_tps : null;
  const prefillTps = typeof stats.prefill_tps === "number" ? stats.prefill_tps : null;
  const kvUsed = typeof stats.kv_tokens_used === "number" ? stats.kv_tokens_used : 0;
  const kvTotal = typeof stats.kv_tokens_total === "number" ? stats.kv_tokens_total : 0;
  const kvPct = kvTotal > 0 ? Math.min(100, Math.round((kvUsed / kvTotal) * 100)) : 0;
  const vramUsed = typeof stats.kv_bytes_used === "number" ? stats.kv_bytes_used : 0;
  const vramTotal = typeof stats.kv_bytes_total === "number" ? stats.kv_bytes_total : 0;
  const vramPct = vramTotal > 0 ? Math.min(100, Math.round((vramUsed / vramTotal) * 100)) : 0;
  const baseUrl = telemetry?.base_url ?? engine.base_url;

  return (
    <aside
      aria-label="Developer Drawer"
      className="flex h-full w-96 shrink-0 flex-col border-l border-border bg-card text-card-foreground"
    >
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-primary" />
          <h2 className="text-xs font-semibold uppercase tracking-wider">Developer Drawer</h2>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => void refresh()}
            aria-label="Refresh telemetry"
            className="rounded-md p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Developer Drawer"
            className="rounded-md p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4 text-xs">
        {/* Live Health & Throughput */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-medium text-muted-foreground">Engine Health</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                telemetry?.healthy ? "bg-ok/15 text-ok" : "bg-warn/15 text-warn"
              }`}
            >
              {telemetry?.healthy ? "Healthy" : engine.status}
            </span>
          </div>
          <p className="font-mono text-[11px] text-muted-foreground">{baseUrl}</p>

          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-border bg-background/70 p-2.5">
              <p className="text-[11px] text-muted-foreground">Decode</p>
              <p className="num mt-0.5 text-base font-semibold">
                {decodeTps !== null ? `${decodeTps.toFixed(1)} tok/s` : "—"}
              </p>
            </div>
            <div className="rounded-lg border border-border bg-background/70 p-2.5">
              <p className="text-[11px] text-muted-foreground">Prefill</p>
              <p className="num mt-0.5 text-base font-semibold">
                {prefillTps !== null ? `${Math.round(prefillTps)} tok/s` : "—"}
              </p>
            </div>
          </div>
        </section>

        {/* KV & VRAM Bars */}
        <section className="space-y-3">
          <div className="space-y-1">
            <div className="flex justify-between text-[11px]">
              <span className="text-muted-foreground">KV Context Cache</span>
              <span className="num">
                {kvTotal > 0
                  ? `${Math.round(kvUsed / 1000)}K / ${Math.round(kvTotal / 1000)}K (${kvPct}%)`
                  : "—"}
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-secondary">
              <div className="h-full bg-primary transition-all" style={{ width: `${kvPct}%` }} />
            </div>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px]">
              <span className="text-muted-foreground">KV VRAM Footprint</span>
              <span className="num">
                {vramTotal > 0
                  ? `${(vramUsed / 1e9).toFixed(2)} / ${(vramTotal / 1e9).toFixed(2)} GB`
                  : "—"}
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-secondary">
              <div className="h-full bg-ok transition-all" style={{ width: `${vramPct}%` }} />
            </div>
          </div>
        </section>

        {/* Workload Presets */}
        <section className="space-y-2">
          <span className="font-medium text-muted-foreground">Workload Preset</span>
          <div className="space-y-1.5">
            {WORKLOAD_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onWorkloadPresetChange(p.id)}
                className={`flex w-full flex-col rounded-lg border px-3 py-2 text-left transition ${
                  workloadPreset === p.id
                    ? "border-primary bg-primary/10"
                    : "border-border bg-background/60 hover:bg-accent/50"
                }`}
              >
                <span className="font-medium">{p.label}</span>
                <span className="text-[11px] text-muted-foreground">{p.description}</span>
              </button>
            ))}
          </div>
        </section>

        {/* Embedded Radiance Web Telemetry Dashboard */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-medium text-muted-foreground">Radiance Telemetry Dashboard</span>
            <a
              href={`${baseUrl}/`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
            >
              Open full <ExternalLink className="h-3 w-3" />
            </a>
          </div>
          <button
            type="button"
            onClick={() => setShowDashboardFrame((v) => !v)}
            className="w-full rounded-lg border border-border bg-secondary px-3 py-1.5 text-xs font-medium hover:bg-accent"
          >
            {showDashboardFrame ? "Hide Embedded Dashboard" : "Embed Live Dashboard View"}
          </button>
          {showDashboardFrame && (
            <iframe
              title="Radiance Web Telemetry Dashboard"
              src={`${baseUrl}/`}
              className="h-64 w-full rounded-lg border border-border bg-background"
            />
          )}
        </section>

        {/* Raw Engine Logs */}
        <section className="space-y-2">
          <div className="flex items-center gap-1.5 font-medium text-muted-foreground">
            <Terminal className="h-3.5 w-3.5" />
            <span>Engine Logs</span>
          </div>
          <pre className="max-h-48 overflow-auto rounded-lg border border-border bg-background p-2.5 font-mono text-[11px] leading-relaxed text-muted-foreground">
            {telemetry && telemetry.logs.length > 0
              ? telemetry.logs.join("\n")
              : "No local engine logs captured yet."}
          </pre>
        </section>
      </div>
    </aside>
  );
}
