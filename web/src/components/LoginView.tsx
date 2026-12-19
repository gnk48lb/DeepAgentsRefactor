import { MessageSquare, ShieldAlert } from "lucide-react";
import { type FormEvent, useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ApiError, api } from "@/lib/api";
import type { Role } from "@/types/api";

interface LoginViewProps {
  onSuccess: (role: Role) => void;
  notice?: string | null;
}

export function LoginView({ onSuccess, notice }: LoginViewProps) {
  const [code, setCode] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleChange = (value: string) => {
    const cleaned = value.replace(/\s+/g, "").toUpperCase();
    setCode(cleaned.slice(0, 12));
    if (error) setError(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const compact = code.replace(/-/g, "").trim();
    if (!compact) {
      setError("请输入 8 位一次性登录码。");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const me = await api.login(compact);
      onSuccess(me.role);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          setError("登录码无效或已过期，请在 QQ 发送 /web 重新获取。");
        } else {
          setError(err.message);
        }
      } else {
        setError("网络请求失败，请稍后重试。");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex h-dvh w-full items-center justify-center bg-zinc-50 px-4 safe-pt safe-pb">
      <div className="w-full max-w-sm rounded-2xl border bg-background p-6 shadow-sm sm:p-8">
        <div className="mb-6 flex flex-col items-center text-center">
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-50">
            <MessageSquare className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900">GNK48 助理</h1>
          <p className="mt-1.5 text-sm text-muted-foreground">在 QQ 中发送 /web 获取 8 位一次性登录码</p>
        </div>

        {notice ? (
          <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-sm text-amber-800">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{notice}</span>
          </div>
        ) : null}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label htmlFor="login-code" className="text-sm font-medium text-zinc-700">
              登录码
            </label>
            <Input
              id="login-code"
              value={code}
              onChange={(e) => handleChange(e.target.value)}
              placeholder="例如 XXXX-XXXX"
              autoComplete="one-time-code"
              autoCapitalize="characters"
              spellCheck={false}
              autoFocus
              disabled={submitting}
              className="h-12 text-center font-mono text-lg tracking-widest uppercase"
            />
          </div>

          {error ? (
            <p role="alert" className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
              {error}
            </p>
          ) : null}

          <Button type="submit" size="lg" className="w-full" disabled={submitting}>
            {submitting ? "正在验证…" : "登录"}
          </Button>
        </form>
      </div>
    </div>
  );
}
