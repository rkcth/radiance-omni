import { describe, expect, it } from "vitest";
import {
  formatBytesGb,
  formatHardwareSummary,
  getAvailableModeOptions,
  plainEnglishToolPillLabel,
} from "../lib/copy";

describe("plain-English copy helpers (zero jargon on primary surfaces)", () => {
  it("maps 4-profile bundles to Balanced, Uncensored, Writing (EN), Writing (DE)", () => {
    const opts = getAvailableModeOptions(["auto", "auto_uncensored", "prose_en", "prose_de"]);
    expect(opts.map((o) => o.label)).toEqual([
      "Balanced",
      "Uncensored",
      "Writing (EN)",
      "Writing (DE)",
    ]);
  });

  it("adapts cleanly for Gemma-4-31B-it (Balanced and Uncensored only)", () => {
    const opts = getAvailableModeOptions(["auto", "auto_uncensored"]);
    expect(opts.map((o) => o.label)).toEqual(["Balanced", "Uncensored"]);
  });

  it("translates omni_5 tools into plain English without raw identifiers", () => {
    expect(plainEnglishToolPillLabel("omni_kb_search")).toBe("Checked offline docs");
    expect(plainEnglishToolPillLabel("omni_kb_get")).toBe("Checked offline docs");
    expect(plainEnglishToolPillLabel("omni_math")).toBe("Calculated result");
    expect(plainEnglishToolPillLabel("omni_lua")).toBe("Ran code check");
    expect(plainEnglishToolPillLabel("omni_sym")).toBe("Inspected code symbols");
  });

  it("formats hardware and disk sizes cleanly", () => {
    expect(formatBytesGb(25_200_000_000)).toBe("25.2 GB");
    const summary = formatHardwareSummary({
      gpu_vendor: "amd",
      gpu_name: "AMD Radeon AI PRO R9700",
      gpu_count: 1,
      vram_per_gpu_gb: 32,
      total_vram_gb: 32,
      ram_gb: 64,
      free_disk_gb: 312,
    });
    expect(summary).toContain("AMD Radeon AI PRO R9700");
    expect(summary).toContain("32 GB GPU");
    expect(summary).toContain("64 GB RAM");
  });
});
