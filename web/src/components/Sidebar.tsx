import { Download, LogOut, MessageSquarePlus, PanelLeftClose, X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { cn, formatRelativeTime } from "@/lib/utils";
import type { Role, SessionSummary } from "@/types/api";

interface SidebarProps {
  role: Role;
  sessions: SessionSummary[];
  selectedSessionId: string | null;
  activeSessionId: string | null;
  busy: boolean;
  mobileOpen: boolean;
  desktopOpen: boolean;
  onCloseMobile: () => void;
  onToggleDesktop: () => void;
  onNewSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onLogout: () => void;
}

export function Sidebar({
  role,
  sessions,
  selectedSessionId,
  activeSessionId,
  busy,
  mobileOpen,
  desktopOpen,
  onCloseMobile,
  onToggleDesktop,
  onNewSession,
  onSelectSession,
  onLogout,
}: SidebarProps) {
  const roleLabel = role === "owner" ? "管理员" : "成员";

  const content = (
    <div className="flex h-full flex-col bg-zinc-50 text-zinc-900">
      <div className="flex h-14 shrink-0 items-center justify-between border-b px-3 safe-pt">
        <span className="px-1 text-sm font-semibold tracking-tight">对话历史</span>
        <div className="flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon"
            className="hidden h-9 w-9 md:inline-flex"
            onClick={onToggleDesktop}
            title="收起侧边栏"
            aria-label="收起侧边栏"
          >
            <PanelLeftClose className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-10 w-10 md:hidden"
            onClick={onCloseMobile}
            aria-label="关闭侧边栏"
          >
            <X className="h-5 w-5" />
          </Button>
        </div>
      </div>

      <div className="shrink-0 p-3">
        <Button
          onClick={() => {
            onNewSession();
            onCloseMobile();
          }}
          disabled={busy}
          className="min-h-11 w-full justify-start gap-2"
          variant="outline"
        >
          <MessageSquarePlus className="h-4 w-4" />
          <span>新建对话</span>
        </Button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 pb-2" aria-label="会话列表">
        {sessions.length === 0 ? (
          <p className="px-3 py-6 text-center text-xs text-muted-foreground">暂无会话，点击上方新建对话开始聊天。</p>
        ) : (
          <ul className="space-y-1">
            {sessions.map((session) => {
              const isSelected = session.id === selectedSessionId;
              const isActive = session.id === activeSessionId;
              const title = session.title.trim() || `会话 ${session.short_id}`;
              return (
                <li key={session.id}>
                  <button
                    type="button"
                    onClick={() => {
                      onSelectSession(session.id);
                      onCloseMobile();
                    }}
                    className={cn(
                      "flex min-h-11 w-full flex-col items-start rounded-lg px-3 py-2 text-left transition-colors cursor-pointer",
                      isSelected ? "bg-zinc-200/80 text-zinc-900" : "text-zinc-700 hover:bg-zinc-200/45",
                    )}
                  >
                    <div className="flex w-full items-center gap-1.5">
                      <span className="truncate text-sm font-medium">{title}</span>
                      {isActive ? (
                        <Badge variant="outline" className="ml-auto shrink-0 bg-background px-1.5 py-0 text-[10px]">
                          当前
                        </Badge>
                      ) : null}
                    </div>
                    <div className="mt-0.5 flex w-full items-center gap-2 text-[11px] text-muted-foreground">
                      <span>{session.turns} 轮</span>
                      <span>·</span>
                      <span>{formatRelativeTime(session.updated_at)}</span>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </nav>

      <div className="shrink-0 space-y-2 border-t p-3 safe-pb">
        {selectedSessionId ? (
          <a
            href={api.exportSessionUrl(selectedSessionId)}
            download
            className="inline-flex min-h-11 w-full items-center gap-2 rounded-lg px-3 text-sm text-zinc-700 transition-colors hover:bg-zinc-200/60"
          >
            <Download className="h-4 w-4 shrink-0" />
            <span>导出 Markdown</span>
          </a>
        ) : null}

        <div className="flex items-center justify-between gap-2 px-1">
          <Badge variant={role === "owner" ? "default" : "secondary"}>{roleLabel}</Badge>
          <Button
            variant="ghost"
            size="sm"
            onClick={onLogout}
            className="min-h-10 gap-1.5 text-zinc-600 hover:text-zinc-900"
          >
            <LogOut className="h-4 w-4" />
            <span>退出</span>
          </Button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* 桌面端固定可折叠侧边栏 */}
      <aside
        className={cn(
          "hidden h-full shrink-0 border-r transition-[width] duration-200 md:block",
          desktopOpen ? "w-72" : "w-0 overflow-hidden border-r-0",
        )}
      >
        <div className="h-full w-72">{content}</div>
      </aside>

      {/* 手机端抽屉式侧边栏 */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-40 flex md:hidden" role="dialog" aria-modal="true" aria-label="会话侧边栏">
          <button
            type="button"
            className="fixed inset-0 bg-black/35 backdrop-blur-[1px]"
            aria-label="关闭侧边栏遮罩"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 h-full w-72 max-w-[85vw] border-r bg-zinc-50 shadow-xl">{content}</aside>
        </div>
      ) : null}
    </>
  );
}
