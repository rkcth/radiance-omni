import { useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileText,
  SearchCode,
  Sparkles,
  Wrench,
} from "lucide-react";
import { formatDurationSeconds, plainEnglishToolPillLabel } from "../lib/copy";
import { parseMarkdownBlocks } from "../lib/markdown";
import type { MessageRecord, ToolPillLog } from "../types";

interface MessageBubbleProps {
  message: MessageRecord;
}

function ToolIcon({ toolName }: { toolName: string }) {
  switch (toolName) {
    case "omni_kb_search":
    case "omni_kb_get":
      return <BookOpen className="h-3.5 w-3.5 text-primary" />;
    case "omni_math":
      return <Calculator className="h-3.5 w-3.5 text-primary" />;
    case "omni_lua":
      return <Code2 className="h-3.5 w-3.5 text-primary" />;
    case "omni_sym":
      return <SearchCode className="h-3.5 w-3.5 text-primary" />;
    default:
      return <Wrench className="h-3.5 w-3.5 text-primary" />;
  }
}

function CollapsibleToolPill({ pill }: { pill: ToolPillLog }) {
  const [expanded, setExpanded] = useState(false);
  const label = pill.label || plainEnglishToolPillLabel(pill.tool_name);

  return (
    <div className="rounded-lg border border-border bg-secondary/50 text-xs">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left hover:bg-accent/40"
      >
        <span className="flex items-center gap-2">
          <ToolIcon toolName={pill.tool_name} />
          <span className="font-medium text-foreground">{label}</span>
          {pill.summary && pill.summary !== label && (
            <span className="text-muted-foreground">· {pill.summary}</span>
          )}
        </span>
        <span className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
          {pill.duration_ms !== null && <span className="num">{pill.duration_ms} ms</span>}
          {pill.detail &&
            (expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />)}
        </span>
      </button>
      {expanded && pill.detail && (
        <div className="border-t border-border/70 px-3 py-2 text-[11px] text-muted-foreground">
          {pill.detail}
        </div>
      )}
    </div>
  );
}

function CodeBlock({ language, content }: { language: string; content: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* clipboard may be unavailable in headless test env */
    }
  };

  return (
    <div className="my-2 overflow-hidden rounded-xl border border-border bg-background/90">
      <div className="flex items-center justify-between border-b border-border bg-secondary/60 px-3 py-1.5 text-[11px] text-muted-foreground">
        <span className="font-mono uppercase">{language}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-accent hover:text-foreground"
        >
          {copied ? <Check className="h-3 w-3 text-ok" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy code"}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-xs leading-relaxed text-foreground">
        <code>{content}</code>
      </pre>
    </div>
  );
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const [thoughtOpen, setThoughtOpen] = useState(false);
  const isUser = message.role === "user";
  const blocks = parseMarkdownBlocks(message.content);

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] space-y-2 rounded-2xl bg-primary/15 px-4 py-3 text-sm text-foreground">
          {message.attachments.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {message.attachments.map((att) => (
                <div
                  key={att.id}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-background/80 px-2.5 py-1 text-xs"
                >
                  {att.image_base64_preview ? (
                    <img
                      src={att.image_base64_preview}
                      alt={att.filename}
                      className="h-5 w-5 rounded object-cover"
                    />
                  ) : (
                    <FileText className="h-3.5 w-3.5 text-primary" />
                  )}
                  <span className="max-w-[180px] truncate">{att.filename}</span>
                </div>
              ))}
            </div>
          )}
          <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        </div>
      </div>
    );
  }

  const isStreaming = message.status === "streaming";
  const hasMeasuredDuration = message.thinking_duration_ms > 0;
  const thoughtHeading = isStreaming
    ? "Thinking..."
    : hasMeasuredDuration
      ? `Thought process (${formatDurationSeconds(message.thinking_duration_ms)})`
      : "Thought process";

  return (
    <div className="space-y-2.5">
      {/* Collapsible Thought Process Header */}
      {message.thinking.trim().length > 0 && (
        <div className="rounded-xl border border-border/80 bg-card/60 text-xs">
          <button
            type="button"
            onClick={() => setThoughtOpen((v) => !v)}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-muted-foreground hover:text-foreground"
          >
            {thoughtOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <Sparkles className="h-3.5 w-3.5 text-primary" />
            <span>{thoughtHeading}</span>
          </button>
          {thoughtOpen && (
            <div className="border-t border-border/60 px-3.5 py-2.5 whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">
              {message.thinking}
            </div>
          )}
        </div>
      )}

      {/* Clean Collapsible omni_5 Offline Action Pills (ZERO raw JSON!) */}
      {message.tool_pills.length > 0 && (
        <div className="space-y-1.5">
          {message.tool_pills.map((pill) => (
            <CollapsibleToolPill key={pill.id} pill={pill} />
          ))}
        </div>
      )}

      {/* Main Answer Markdown */}
      <div className="space-y-2 text-sm leading-relaxed text-foreground">
        {blocks.length === 0 && isStreaming ? (
          <span className="inline-block h-4 w-2 animate-pulse rounded bg-primary/70" />
        ) : (
          blocks.map((block, idx) => {
            if (block.type === "code") {
              return <CodeBlock key={idx} language={block.language} content={block.content} />;
            }
            if (block.type === "heading") {
              const cls =
                block.level === 1
                  ? "text-lg font-semibold mt-3"
                  : block.level === 2
                    ? "text-base font-semibold mt-2.5"
                    : "text-sm font-semibold mt-2";
              return (
                <p key={idx} className={cls}>
                  {block.text}
                </p>
              );
            }
            if (block.type === "list") {
              return (
                <ul key={idx} className="list-disc space-y-1 pl-5">
                  {block.items.map((item, j) => (
                    <li key={j}>{item}</li>
                  ))}
                </ul>
              );
            }
            return (
              <p key={idx} className="whitespace-pre-wrap">
                {block.text}
              </p>
            );
          })
        )}
      </div>

      {/* Visible error state so failed streams never appear as blank turns */}
      {message.status === "error" && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-foreground"
        >
          <AlertCircle className="h-3.5 w-3.5 shrink-0 text-destructive" />
          <span>
            Could not complete this reply. Check that your local or remote AI engine is running,
            then try again.
          </span>
        </div>
      )}

      {/* Subtle status footer when interrupted or held */}
      {(message.status === "stopped" || message.status === "held" || message.status === "steered") && (
        <p className="text-[11px] text-muted-foreground">
          {message.status === "held"
            ? "Paused cleanly — resume or send a follow-up whenever you are ready."
            : message.status === "steered"
              ? "Redirected mid-flight."
              : "Stopped."}
        </p>
      )}
    </div>
  );
}
