import { Check, Copy, Download, FileText, ImageIcon, Upload } from "lucide-react";
import { isValidElement, type ReactNode, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";

import { api } from "@/lib/api";
import { cn, formatFileSize, sanitizeExternalUrl } from "@/lib/utils";
import type { FilePart, ImagePart, MessagePart, TextPart } from "@/types/api";

interface PreviewPayload {
  src: string;
  alt: string;
  downloadUrl: string;
}

interface MessagePartsProps {
  parts: MessagePart[];
  isUser: boolean;
  onPreviewImage: (preview: PreviewPayload) => void;
}

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // 忽略剪贴板权限拒绝
    }
  };

  return (
    <div className="my-2.5 overflow-hidden rounded-xl border bg-zinc-950 text-zinc-100">
      <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-400">
        <span className="font-mono">{language || "text"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex min-h-7 items-center gap-1 rounded px-2 text-xs text-zinc-300 transition-colors hover:bg-zinc-800 hover:text-white cursor-pointer"
          aria-label="复制代码"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? "已复制" : "复制"}</span>
        </button>
      </div>
      <pre className="m-0 overflow-x-auto p-3 text-xs leading-relaxed sm:text-[13px]">
        <code className="font-mono">{code}</code>
      </pre>
    </div>
  );
}

function extractCodeElement(children: ReactNode): { language: string; code: string } | null {
  if (!isValidElement<{ className?: string; children?: ReactNode }>(children)) return null;
  const className = children.props.className ?? "";
  const match = /language-([^\s]+)/.exec(className);
  const raw = String(children.props.children ?? "").replace(/\n$/, "");
  return { language: match ? match[1] : "", code: raw };
}

const markdownComponents: Components = {
  a({ href, children }) {
    const safeHref = sanitizeExternalUrl(href);
    if (!safeHref) {
      return <span>{children}</span>;
    }
    return (
      <a href={safeHref} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  },
  pre({ children }) {
    const info = extractCodeElement(children);
    if (info) {
      return <CodeBlock language={info.language} code={info.code} />;
    }
    return <pre className="overflow-x-auto rounded-lg bg-zinc-100 p-3 text-xs">{children}</pre>;
  },
  code({ className, children, ...props }) {
    const isBlock = typeof className === "string" && className.includes("language-");
    if (isBlock) {
      return (
        <code className={className} {...props}>
          {children}
        </code>
      );
    }
    return (
      <code className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[0.875em] text-zinc-900" {...props}>
        {children}
      </code>
    );
  },
  img({ alt }) {
    // 禁止渲染 Markdown 中的外部任意图片地址，避免追踪像素或违反 CSP
    return (
      <span className="inline-flex items-center gap-1 rounded border bg-muted px-2 py-0.5 text-xs text-muted-foreground">
        <ImageIcon className="h-3.5 w-3.5" />
        <span>{alt || "图片"}</span>
      </span>
    );
  },
};

function TextPartView({ part, isUser }: { part: TextPart; isUser: boolean }) {
  if (part.format === "markdown" && !isUser) {
    return (
      <div className="markdown-body">
        <ReactMarkdown remarkPlugins={[remarkGfm, remarkBreaks]} skipHtml components={markdownComponents}>
          {part.text}
        </ReactMarkdown>
      </div>
    );
  }
  return <div className="whitespace-pre-wrap break-words text-[15px] leading-relaxed">{part.text}</div>;
}

function ImagePartView({
  part,
  isUser,
  onPreviewImage,
}: {
  part: ImagePart;
  isUser: boolean;
  onPreviewImage: (preview: PreviewPayload) => void;
}) {
  if (part.qq_only) {
    return (
      <div className="inline-flex items-center gap-1.5 rounded-xl border border-dashed bg-muted/60 px-3 py-2 text-xs text-muted-foreground">
        <ImageIcon className="h-4 w-4 shrink-0" />
        <span>仅 QQ 可见{part.count > 1 ? `（${part.count} 张）` : ""}</span>
      </div>
    );
  }

  if (!part.artifact_id) {
    return (
      <div
        className={cn(
          "inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs",
          isUser ? "bg-white/15 text-zinc-100" : "border bg-muted/60 text-muted-foreground",
        )}
      >
        <ImageIcon className="h-4 w-4 shrink-0" />
        <span>{part.count > 1 ? `已附 ${part.count} 张图片` : part.alt || "已附图片"}</span>
      </div>
    );
  }

  const url = api.artifactUrl(part.artifact_id);
  return (
    <div
      className={cn(
        "group relative inline-block max-w-full overflow-hidden rounded-xl border",
        isUser ? "border-white/15 bg-zinc-800/80" : "bg-muted/30",
      )}
    >
      <button
        type="button"
        onClick={() => onPreviewImage({ src: url, alt: part.alt || "图片", downloadUrl: url })}
        className={cn(
          "block cursor-zoom-in focus-visible:outline-none focus-visible:ring-2",
          isUser ? "focus-visible:ring-white/60" : "focus-visible:ring-ring",
        )}
        aria-label={`放大查看 ${part.alt || "图片"}`}
      >
        <img
          src={url}
          alt={part.alt || "图片"}
          className={cn("w-auto max-w-full object-contain", isUser ? "max-h-52" : "max-h-80")}
          loading="lazy"
        />
      </button>
      <a
        href={url}
        download
        className="absolute right-2 bottom-2 inline-flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-white opacity-90 transition-opacity hover:bg-black/80 sm:opacity-0 sm:group-hover:opacity-100"
        aria-label={`下载 ${part.alt || "图片"}`}
        title="下载图片"
      >
        <Download className="h-4 w-4" />
      </a>
    </div>
  );
}

function FilePartView({ part, isUser }: { part: FilePart; isUser: boolean }) {
  const sizeLabel = formatFileSize(part.size);

  if (part.qq_only) {
    return (
      <div className="inline-flex max-w-full items-center gap-2 rounded-xl border border-dashed bg-muted/60 px-3 py-2 text-xs text-muted-foreground">
        <FileText className="h-4 w-4 shrink-0" />
        <span className="truncate">{part.name}</span>
        <span className="shrink-0 rounded-full bg-background px-2 py-0.5 text-[11px]">仅 QQ 可见</span>
      </div>
    );
  }

  if (part.direction === "upload" || !part.artifact_id) {
    return (
      <div
        className={cn(
          "inline-flex max-w-full items-center gap-2 rounded-xl border px-3 py-2 text-xs",
          isUser ? "border-white/15 bg-white/10 text-zinc-100" : "bg-muted/60 text-zinc-700",
        )}
      >
        {part.direction === "upload" ? (
          <Upload className={cn("h-4 w-4 shrink-0", isUser ? "text-zinc-300" : "text-muted-foreground")} />
        ) : (
          <FileText className={cn("h-4 w-4 shrink-0", isUser ? "text-zinc-300" : "text-muted-foreground")} />
        )}
        <span className="truncate font-medium">{part.name}</span>
        {sizeLabel ? (
          <span className={cn("shrink-0", isUser ? "text-zinc-300/80" : "text-muted-foreground")}>{sizeLabel}</span>
        ) : null}
      </div>
    );
  }

  const url = api.artifactUrl(part.artifact_id);
  return (
    <a
      href={url}
      download
      className="flex min-h-12 max-w-sm items-center gap-3 rounded-xl border bg-background px-3.5 py-2.5 text-sm text-zinc-900 shadow-xs transition-colors hover:bg-muted/60"
    >
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-700">
        <FileText className="h-4 w-4" />
      </div>
      <div className="min-w-0 flex-1">
        <div className="truncate font-medium">{part.name}</div>
        {sizeLabel ? <div className="text-xs text-muted-foreground">{sizeLabel}</div> : null}
      </div>
      <Download className="h-4 w-4 shrink-0 text-muted-foreground" />
    </a>
  );
}

export function MessageParts({ parts, isUser, onPreviewImage }: MessagePartsProps) {
  return (
    <div className="flex flex-col gap-2">
      {parts.map((part, idx) => {
        if (part.type === "text") {
          return <TextPartView key={idx} part={part} isUser={isUser} />;
        }
        if (part.type === "image") {
          return <ImagePartView key={idx} part={part} isUser={isUser} onPreviewImage={onPreviewImage} />;
        }
        if (part.type === "file") {
          return <FilePartView key={idx} part={part} isUser={isUser} />;
        }
        if (part.type === "progress") {
          return (
            <div key={idx} className="text-xs text-muted-foreground">
              {part.text}
            </div>
          );
        }
        return null;
      })}
    </div>
  );
}
