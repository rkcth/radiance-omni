import type { HardwareInfo, ThinkingLevel, WorkloadPreset } from "../types";

export interface ModeOption {
  id: string;
  label: string;
  description: string;
}

const MODE_LABELS: Record<string, { label: string; description: string }> = {
  auto: {
    label: "Balanced",
    description: "Best all-around mode for daily chat, coding, and accuracy",
  },
  auto_uncensored: {
    label: "Uncensored",
    description: "Direct answers for creative writing and open research",
  },
  prose_en: {
    label: "Writing (EN)",
    description: "Natural English prose without generic AI phrasing",
  },
  prose_de: {
    label: "Writing (DE)",
    description: "Natural German literary prose",
  },
};

/**
 * Translates embedded `.omni` profile IDs into plain-English mode pills.
 * Adapts automatically to the active model (e.g., Gemma 4 shows Balanced & Uncensored only).
 */
export function getAvailableModeOptions(profiles: string[] | undefined): ModeOption[] {
  const source = profiles && profiles.length > 0 ? profiles : ["auto", "auto_uncensored"];
  return source.map((id) => {
    const known = MODE_LABELS[id];
    return {
      id,
      label: known ? known.label : id,
      description: known ? known.description : "Model behavior mode",
    };
  });
}

export const THINKING_OPTIONS: { id: ThinkingLevel; label: string; hint: string }[] = [
  { id: "off", label: "Off", hint: "Fastest direct answers" },
  { id: "normal", label: "Normal", hint: "Balanced reasoning depth" },
  { id: "deep", label: "Deep", hint: "Thorough step-by-step analysis" },
];

export const WORKLOAD_PRESETS: { id: WorkloadPreset; label: string; description: string }[] = [
  {
    id: "balanced",
    label: "Balanced",
    description: "Fast daily chat & coding with verified memory defaults",
  },
  {
    id: "peak_quality",
    label: "Peak Quality",
    description: "Full-precision memory cache for maximum fidelity",
  },
  {
    id: "long_context",
    label: "Long Context",
    description: "Optimized for large documents and huge repositories",
  },
];

export function plainEnglishToolPillLabel(toolName: string): string {
  switch (toolName) {
    case "omni_kb_search":
    case "omni_kb_get":
      return "Checked offline docs";
    case "omni_math":
      return "Calculated result";
    case "omni_lua":
      return "Ran code check";
    case "omni_sym":
      return "Inspected code symbols";
    default:
      return "Used built-in tool";
  }
}

export function formatBytesGb(bytes: number): string {
  if (bytes <= 0) return "0 GB";
  const gb = bytes / 1e9;
  return gb >= 10 ? `${gb.toFixed(1)} GB` : `${gb.toFixed(2)} GB`;
}

export function formatDurationSeconds(ms: number): string {
  const sec = Math.max(0.1, ms / 1000);
  return `${sec.toFixed(1)}s`;
}

export function formatHardwareSummary(hw: HardwareInfo): string {
  const parts: string[] = [];
  if (hw.gpu_count > 0 && hw.total_vram_gb > 0) {
    const prefix = hw.gpu_count > 1 ? `${hw.gpu_count}x ` : "";
    parts.push(`${prefix}${hw.gpu_name}`);
    parts.push(`${Math.round(hw.total_vram_gb)} GB GPU`);
  } else if (hw.gpu_vendor === "apple") {
    parts.push("Apple Silicon");
  } else {
    parts.push("No large GPU detected");
  }
  parts.push(`${Math.round(hw.ram_gb)} GB RAM`);
  parts.push(`${Math.round(hw.free_disk_gb)} GB free`);
  return parts.join(" · ");
}

export const STARTER_PROMPTS = [
  "Summarize a PDF or CSV — drag any file right into this window",
  "Review a piece of code and suggest a cleaner, faster implementation",
  "Write a clear project update email in natural, concise English",
];
