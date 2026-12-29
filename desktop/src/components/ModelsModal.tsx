import { Check, Download, HardDrive, Pause, Play, X } from "lucide-react";
import { formatBytesGb } from "../lib/copy";
import type { ClassifiedModel, DownloadProgress, HardwareInfo } from "../types";

interface ModelsModalProps {
  open: boolean;
  hardware: HardwareInfo;
  catalog: ClassifiedModel[];
  activeModelId: string | null;
  downloadProgress: DownloadProgress | null;
  onClose: () => void;
  onDownload: (model: ClassifiedModel) => void;
  onPauseDownload: (modelId: string) => void;
  onSwitchModel: (model: ClassifiedModel) => void;
}

export function ModelsModal({
  open,
  hardware,
  catalog,
  activeModelId,
  downloadProgress,
  onClose,
  onDownload,
  onPauseDownload,
  onSwitchModel,
}: ModelsModalProps) {
  if (!open) return null;

  const installedBytes = catalog
    .filter((m) => m.installed)
    .reduce((sum, m) => sum + m.entry.size_bytes, 0);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Models"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-xs"
    >
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-border bg-card shadow-2xl">
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <div>
            <h2 className="text-base font-semibold">Models</h2>
            <p className="mt-0.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <HardDrive className="h-3.5 w-3.5" />
              Storage: {formatBytesGb(installedBytes)} used · {Math.round(hardware.free_disk_gb)} GB
              free
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Models"
            className="rounded-lg p-1.5 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {catalog.map((item) => {
            const isActive = item.entry.id === activeModelId;
            const dl =
              downloadProgress && downloadProgress.model_id === item.entry.id
                ? downloadProgress
                : null;
            const isDownloading = dl?.phase === "downloading" || dl?.phase === "verifying";

            return (
              <div
                key={item.entry.id}
                className={`rounded-xl border p-4 ${
                  isActive ? "border-primary bg-primary/5" : "border-border bg-background/50"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-semibold">{item.entry.display_name}</h3>
                      {item.is_hero && (
                        <span className="rounded-full bg-primary/15 px-2 py-0.5 text-[10px] font-medium text-primary">
                          Best for your computer
                        </span>
                      )}
                      {isActive && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-2 py-0.5 text-[10px] font-medium text-ok">
                          <Check className="h-3 w-3" />
                          Active
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {item.fit_badge} · {formatBytesGb(item.entry.size_bytes)}
                    </p>
                    <p className="text-xs text-muted-foreground">{item.entry.tagline}</p>
                  </div>

                  <div className="flex items-center gap-2">
                    {item.installed ? (
                      <button
                        type="button"
                        disabled={isActive}
                        onClick={() => onSwitchModel(item)}
                        className="rounded-lg bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
                      >
                        {isActive ? "Active" : "Switch"}
                      </button>
                    ) : isDownloading ? (
                      <button
                        type="button"
                        onClick={() => onPauseDownload(item.entry.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-border bg-secondary px-3 py-1.5 text-xs font-medium hover:bg-accent"
                      >
                        <Pause className="h-3.5 w-3.5" />
                        Pause
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => onDownload(item)}
                        className="inline-flex items-center gap-1 rounded-lg border border-border bg-secondary px-3 py-1.5 text-xs font-medium hover:bg-accent"
                      >
                        {dl?.phase === "paused" ? (
                          <>
                            <Play className="h-3.5 w-3.5" />
                            Resume
                          </>
                        ) : (
                          <>
                            <Download className="h-3.5 w-3.5" />
                            Download
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>

                {dl && dl.phase !== "ready" && (
                  <div className="mt-3 space-y-1">
                    <div className="flex justify-between text-[11px] text-muted-foreground">
                      <span>
                        {dl.phase === "verifying"
                          ? "Verifying download..."
                          : dl.phase === "paused"
                            ? "Download paused"
                            : "Downloading..."}
                      </span>
                      <span className="num">
                        {formatBytesGb(dl.downloaded_bytes)} / {formatBytesGb(dl.total_bytes)}
                      </span>
                    </div>
                    <div className="h-1.5 overflow-hidden rounded-full bg-secondary">
                      <div
                        className="h-full bg-primary transition-all"
                        style={{
                          width: `${Math.min(
                            100,
                            (dl.downloaded_bytes / Math.max(1, dl.total_bytes)) * 100,
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
