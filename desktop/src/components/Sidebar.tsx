import { Box, MessageSquare, Plug, Plus, Search, Trash2 } from "lucide-react";
import type { ConversationSummary } from "../types";
import { Logo } from "./Logo";

interface SidebarProps {
  open: boolean;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  onOpenModels: () => void;
  onOpenConnectApps: () => void;
}

export function Sidebar({
  open,
  conversations,
  activeConversationId,
  searchQuery,
  onSearchChange,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onOpenModels,
  onOpenConnectApps,
}: SidebarProps) {
  if (!open) return null;

  return (
    <aside className="flex h-full w-64 shrink-0 flex-col border-r border-sidebar-border bg-sidebar text-sidebar-foreground">
      <div className="flex items-center gap-2.5 px-4 py-3.5">
        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-primary/15 text-primary">
          <Logo className="h-4 w-4" />
        </div>
        <span className="text-sm font-semibold tracking-tight">Radiance Omni</span>
      </div>

      <div className="space-y-2 px-3 pb-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-3 py-2 text-xs font-medium text-primary-foreground hover:opacity-90"
        >
          <Plus className="h-4 w-4" />
          New Chat
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-muted-foreground" />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search chats..."
            aria-label="Search chats"
            className="w-full rounded-lg border border-sidebar-border bg-background/70 py-1.5 pl-8 pr-2.5 text-xs placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-ring"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-2 pb-3">
        {conversations.length === 0 ? (
          <p className="px-3 py-6 text-center text-xs text-muted-foreground">
            No conversations yet. Start chatting!
          </p>
        ) : (
          <ul className="space-y-0.5">
            {conversations.map((conv) => {
              const active = conv.id === activeConversationId;
              return (
                <li key={conv.id} className="group relative flex items-center">
                  <button
                    type="button"
                    onClick={() => onSelectConversation(conv.id)}
                    className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 pr-8 text-left text-xs transition ${
                      active
                        ? "bg-accent font-medium text-accent-foreground"
                        : "text-muted-foreground hover:bg-accent/50 hover:text-foreground"
                    }`}
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-70" />
                    <span className="truncate">{conv.title}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeleteConversation(conv.id)}
                    aria-label={`Delete ${conv.title}`}
                    className="absolute right-1.5 hidden rounded p-1 text-muted-foreground hover:bg-destructive/15 hover:text-destructive group-hover:block"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="space-y-1 border-t border-sidebar-border p-2.5">
        <button
          type="button"
          onClick={onOpenModels}
          className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium text-sidebar-foreground hover:bg-accent/60"
        >
          <Box className="h-4 w-4 text-muted-foreground" />
          Models
        </button>
        <button
          type="button"
          onClick={onOpenConnectApps}
          className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs font-medium text-sidebar-foreground hover:bg-accent/60"
        >
          <span className="flex items-center gap-2.5">
            <Plug className="h-4 w-4 text-muted-foreground" />
            Connect Apps
          </span>
          <span className="h-2 w-2 rounded-full bg-ok" title="Ready for Cursor, Cline, OpenCode, Pi" />
        </button>
      </div>
    </aside>
  );
}
