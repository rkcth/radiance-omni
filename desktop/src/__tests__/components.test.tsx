import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ConnectAppsModal } from "../components/ConnectAppsModal";
import { MessageBubble } from "../components/MessageBubble";
import { Onboarding } from "../components/Onboarding";
import { createBrowserPreviewBootstrap } from "../lib/tauri";

describe("Radiance Omni Desktop UI", () => {
  it("renders 2-click onboarding with 1 Hero card and zero quant jargon", () => {
    const boot = createBrowserPreviewBootstrap();
    render(
      <Onboarding
        hardware={boot.hardware}
        catalog={boot.catalog}
        downloadProgress={null}
        onStartLocalModel={vi.fn(async () => {})}
        onConnectRemote={vi.fn(async () => {})}
        onSkipToChat={vi.fn()}
      />,
    );

    expect(screen.getByText("Welcome to Radiance Omni")).toBeInTheDocument();
    expect(screen.getByText("Run on this computer")).toBeInTheDocument();
    expect(screen.getByText("Connect to my AI server")).toBeInTheDocument();
    expect(screen.getByText("Best for your computer")).toBeInTheDocument();
    expect(screen.getByText("Muse Glimmer 1.5 (30B)")).toBeInTheDocument();
    // Zero quant/engine jargon on primary onboarding
    expect(screen.queryByText(/GGUF|EXL3|KTQ|IQR-v4|kv-cache-dtype/i)).not.toBeInTheDocument();
  });

  it("renders collapsible thought process, code copy button, and plain-English omni_5 pills", () => {
    render(
      <MessageBubble
        message={{
          id: "m1",
          conversation_id: "c1",
          role: "assistant",
          content: "Here is the fix:\n```python\nprint(42)\n```",
          thinking: "Verifying arithmetic with exact solver.",
          thinking_duration_ms: 2400,
          tool_pills: [
            {
              id: "p1",
              tool_name: "omni_math",
              label: "Calculated result",
              summary: "Verified Q4 total",
              detail: "42",
              duration_ms: 11,
              status: "done",
            },
          ],
          attachments: [],
          status: "completed",
          model_id: "muse-glimmer-1.5-30b-32g",
          mode: "auto",
          thinking_level: "normal",
          context_revision: 1,
          created_at: new Date().toISOString(),
        }}
      />,
    );

    expect(screen.getByText("Thought process (2.4s)")).toBeInTheDocument();
    expect(screen.queryByText("Verifying arithmetic with exact solver.")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Thought process (2.4s)"));
    expect(screen.getByText("Verifying arithmetic with exact solver.")).toBeInTheDocument();

    expect(screen.getByText("Calculated result")).toBeInTheDocument();
    expect(screen.getByText("Copy code")).toBeInTheDocument();
  });

  it("renders Connect Apps modal with all 5 apps and omni_5/HATS preservation guarantee", async () => {
    render(<ConnectAppsModal open={true} onClose={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Cursor" })).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "Cline" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "OpenCode" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Pi" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Claude Code" })).toBeInTheDocument();
    expect(screen.getByText(/stay active automatically/i)).toBeInTheDocument();
  });

  it("keeps Developer Drawer hidden by default and toggles cleanly via shortcut", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("Open chat workspace now")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByText("Open chat workspace now"));

    await waitFor(() => {
      expect(screen.getByText("How can I help today?")).toBeInTheDocument();
    });
    expect(screen.queryByLabelText("Developer Drawer")).not.toBeInTheDocument();

    // Open with Cmd/Ctrl+Shift+D
    fireEvent.keyDown(window, { key: "D", ctrlKey: true, shiftKey: true });
    await waitFor(() => {
      expect(screen.getByLabelText("Developer Drawer")).toBeInTheDocument();
    });
  });
});
