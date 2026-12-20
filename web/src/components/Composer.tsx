import { AlertCircle, ImagePlus, Loader2, Paperclip, Send, Square, X } from "lucide-react";
import {
  type ClipboardEvent,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { splitIncomingFiles } from "@/lib/chatState";
import { cn, formatFileSize } from "@/lib/utils";

const MAX_IMAGES = 4;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);

interface PendingImage {
  id: string;
  file: File;
  previewUrl: string;
}

interface ComposerProps {
  running: boolean;
  sending: boolean;
  uploadingFiles: boolean;
  error: string | null;
  onDismissError: () => void;
  onSend: (text: string, images: File[]) => Promise<boolean>;
  onUploadFiles: (files: File[]) => Promise<void>;
  onStop: () => Promise<void>;
  onValidationError: (message: string) => void;
}

export function Composer({
  running,
  sending,
  uploadingFiles,
  error,
  onDismissError,
  onSend,
  onUploadFiles,
  onStop,
  onValidationError,
}: ComposerProps) {
  const [draft, setDraft] = useState("");
  const [images, setImages] = useState<PendingImage[]>([]);
  const [dragging, setDragging] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const imagesRef = useRef<PendingImage[]>([]);
  imagesRef.current = images;

  // 卸载时释放全部 previewUrl
  useEffect(() => {
    return () => {
      for (const item of imagesRef.current) {
        URL.revokeObjectURL(item.previewUrl);
      }
    };
  }, []);

  // 自动增高输入框
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [draft]);

  const appendFiles = (fileList: FileList | File[]) => {
    const incoming = Array.from(fileList);
    if (incoming.length === 0) return;

    const currentCount = imagesRef.current.length;
    if (currentCount + incoming.length > MAX_IMAGES) {
      onValidationError(`一次最多上传 ${MAX_IMAGES} 张图片。`);
    }

    const slots = Math.max(0, MAX_IMAGES - currentCount);
    const accepted: PendingImage[] = [];
    for (const file of incoming.slice(0, slots)) {
      if (file.type && !ACCEPTED_TYPES.has(file.type.toLowerCase())) {
        onValidationError("仅支持 PNG、JPEG、GIF、WEBP 图片。");
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        onValidationError(`图片「${file.name || "未命名"}」超过 10 MB 上限。`);
        continue;
      }
      accepted.push({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        previewUrl: URL.createObjectURL(file),
      });
    }
    if (accepted.length > 0) {
      setImages((prev) => [...prev, ...accepted]);
    }
  };

  const removeImage = (id: string) => {
    setImages((prev) => {
      const target = prev.find((item) => item.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((item) => item.id !== id);
    });
  };

  const clearImages = () => {
    setImages((prev) => {
      for (const item of prev) URL.revokeObjectURL(item.previewUrl);
      return [];
    });
  };

  const submitCurrent = async () => {
    if (sending) return;
    const trimmed = draft.trim();
    if (trimmed === "/stop" && images.length === 0) {
      setDraft("");
      await onStop();
      return;
    }
    if (!trimmed && images.length === 0) return;

    const ok = await onSend(
      trimmed,
      images.map((item) => item.file),
    );
    if (ok) {
      setDraft("");
      clearImages();
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    await submitCurrent();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return;
    if (event.key !== "Enter" || event.shiftKey) return;
    // 手机触控屏保留回车换行，通过按钮发送；桌面端 Enter 直接发送
    const isCoarsePointer = typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches;
    if (isCoarsePointer) return;
    event.preventDefault();
    void submitCurrent();
  };

  const handlePaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const pastedFiles = Array.from(event.clipboardData?.items ?? [])
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .map((item) => item.getAsFile())
      .filter((f): f is File => f !== null);
    if (pastedFiles.length > 0) {
      event.preventDefault();
      appendFiles(pastedFiles);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!dragging) setDragging(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (!event.dataTransfer?.files?.length) return;
    const { images: droppedImages, otherFiles } = splitIncomingFiles(Array.from(event.dataTransfer.files));
    if (droppedImages.length > 0) {
      appendFiles(droppedImages);
    }
    if (otherFiles.length > 0) {
      void onUploadFiles(otherFiles);
    }
  };

  const canSend = !sending && (draft.trim().length > 0 || images.length > 0);

  return (
    <footer className="shrink-0 border-t bg-background px-3 pt-2.5 safe-pb sm:px-6">
      <form onSubmit={handleSubmit} className="mx-auto w-full max-w-3xl space-y-2">
        {error ? (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span className="flex-1">{error}</span>
            <button
              type="button"
              onClick={onDismissError}
              className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded hover:bg-red-100 cursor-pointer"
              aria-label="关闭错误提示"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : null}

        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={cn(
            "relative rounded-2xl border bg-background p-2 shadow-xs transition-colors focus-within:border-zinc-400",
            dragging && "border-dashed border-zinc-900 bg-zinc-50",
          )}
        >
          {images.length > 0 ? (
            <div className="mb-2 flex flex-wrap gap-2 px-1 pt-1">
              {images.map((item) => (
                <div key={item.id} className="relative h-16 w-16 overflow-hidden rounded-lg border bg-muted">
                  <img src={item.previewUrl} alt={item.file.name} className="h-full w-full object-cover" />
                  <button
                    type="button"
                    onClick={() => removeImage(item.id)}
                    className="absolute top-0.5 right-0.5 flex h-5 w-5 items-center justify-center rounded-full bg-black/70 text-white hover:bg-black cursor-pointer"
                    aria-label={`移除 ${item.file.name || "图片"}`}
                  >
                    <X className="h-3 w-3" />
                  </button>
                  <span className="absolute right-0 bottom-0 left-0 truncate bg-black/50 px-1 text-[9px] text-white">
                    {formatFileSize(item.file.size)}
                  </span>
                </div>
              ))}
            </div>
          ) : null}

          <div className="flex items-end gap-1.5">
            <input
              ref={imageInputRef}
              type="file"
              accept="image/png,image/jpeg,image/gif,image/webp"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files) appendFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <input
              ref={fileInputRef}
              type="file"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) {
                  void onUploadFiles(Array.from(e.target.files));
                }
                e.target.value = "";
              }}
            />
            <Button
              type="button"
              variant="ghost"
              size="touch"
              onClick={() => imageInputRef.current?.click()}
              disabled={images.length >= MAX_IMAGES}
              className="h-11 w-11 shrink-0 p-0 text-zinc-600 hover:text-zinc-900"
              aria-label="添加图片"
              title="添加图片（支持粘贴或拖拽，最多 4 张）"
            >
              <ImagePlus className="h-5 w-5" />
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="touch"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploadingFiles}
              className="h-11 w-11 shrink-0 p-0 text-zinc-600 hover:text-zinc-900"
              aria-label="上传文件"
              title="上传文件（CSV / PDF / 文档等，供分析或加工）"
            >
              {uploadingFiles ? <Loader2 className="h-5 w-5 animate-spin" /> : <Paperclip className="h-5 w-5" />}
            </Button>

            <Textarea
              ref={textareaRef}
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              onPaste={handlePaste}
              placeholder={
                uploadingFiles
                  ? "正在上传文件…"
                  : running
                    ? "继续输入可补充当前回合…（或点停止）"
                    : "输入消息…（粘贴图片或拖入图片/文件）"
              }
              className="max-h-40 min-h-11 min-w-0 flex-1 px-1.5 py-2.5 text-base"
            />

            {running ? (
              <div className="flex shrink-0 items-center gap-1.5">
                <Button
                  type="submit"
                  size="touch"
                  disabled={!canSend}
                  className="h-11 shrink-0 gap-1 px-3"
                  aria-label="补充消息"
                  title="将补充消息并入当前运行回合"
                >
                  <Send className="h-4 w-4" />
                  <span>补充</span>
                </Button>
                <Button
                  type="button"
                  variant="destructive"
                  size="touch"
                  onClick={() => void onStop()}
                  className="h-11 shrink-0 gap-1 px-3"
                  aria-label="停止当前回合"
                >
                  <Square className="h-4 w-4 fill-current" />
                  <span>停止</span>
                </Button>
              </div>
            ) : (
              <Button
                type="submit"
                size="touch"
                disabled={!canSend}
                className="h-11 w-11 shrink-0 p-0"
                aria-label="发送消息"
              >
                <Send className="h-4 w-4" />
              </Button>
            )}
          </div>
        </div>
      </form>
    </footer>
  );
}
