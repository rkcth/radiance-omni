import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronRight, X } from "lucide-react";
import type { HealthAdvisory } from "../types";

interface HealthBannerProps {
  advisory: HealthAdvisory | null;
  portFallbackNotice?: string | null;
  onPrimaryAction?: (advisory: HealthAdvisory) => void;
  onDismiss?: () => void;
}

export function HealthBanner({
  advisory,
  portFallbackNotice,
  onPrimaryAction,
  onDismiss,
}: HealthBannerProps) {
  const [showTech, setShowTech] = useState(false);

  if (!advisory && !portFallbackNotice) return null;

  return (
    <div className="space-y-2">
      {portFallbackNotice && (
        <div
          role="status"
          className="flex items-center justify-between gap-3 rounded-lg border border-border bg-secondary/70 px-3.5 py-2 text-xs text-muted-foreground"
        >
          <span>{portFallbackNotice}</span>
        </div>
      )}

      {advisory && (
        <div
          role="alert"
          className="rounded-xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm"
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
              <div className="space-y-1">
                <p className="font-medium text-foreground">{advisory.title}</p>
                <p className="text-xs text-muted-foreground">{advisory.detail}</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {onPrimaryAction && (
                <button
                  type="button"
                  onClick={() => onPrimaryAction(advisory)}
                  className="rounded-lg bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
                >
                  {advisory.primary_action}
                </button>
              )}
              {onDismiss && (
                <button
                  type="button"
                  onClick={onDismiss}
                  aria-label="Dismiss alert"
                  className="rounded-md p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>

          {advisory.technical_excerpt && (
            <div className="mt-2 border-t border-border/60 pt-2">
              <button
                type="button"
                onClick={() => setShowTech((v) => !v)}
                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
              >
                {showTech ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
                Show technical details
              </button>
              {showTech && (
                <pre className="mt-1.5 overflow-x-auto rounded-md bg-background/80 p-2 font-mono text-[11px] text-muted-foreground">
                  {advisory.technical_excerpt}
                </pre>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
