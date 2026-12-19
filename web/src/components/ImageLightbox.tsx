import { Download, X } from "lucide-react";
import { useEffect } from "react";

import { Button } from "@/components/ui/button";

interface ImageLightboxProps {
  src: string;
  alt: string;
  downloadUrl: string;
  onClose: () => void;
}

export function ImageLightbox({ src, alt, downloadUrl, onClose }: ImageLightboxProps) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-black/85 p-4 backdrop-blur-xs safe-pt safe-pb"
      role="dialog"
      aria-modal="true"
      aria-label="图片预览"
      onClick={onClose}
    >
      <div className="mb-3 flex w-full max-w-5xl items-center justify-between gap-3" onClick={(e) => e.stopPropagation()}>
        <span className="truncate text-sm text-zinc-200">{alt || "图片预览"}</span>
        <div className="flex items-center gap-2">
          <a
            href={downloadUrl}
            download
            className="inline-flex min-h-11 items-center gap-1.5 rounded-lg bg-white/15 px-3 text-sm font-medium text-white transition-colors hover:bg-white/25"
          >
            <Download className="h-4 w-4" />
            <span>下载</span>
          </a>
          <Button
            variant="ghost"
            size="icon"
            className="h-11 w-11 text-white hover:bg-white/15 hover:text-white"
            onClick={onClose}
            aria-label="关闭预览"
          >
            <X className="h-5 w-5" />
          </Button>
        </div>
      </div>

      <img
        src={src}
        alt={alt}
        className="max-h-[82dvh] max-w-full rounded-lg object-contain shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      />
    </div>
  );
}
