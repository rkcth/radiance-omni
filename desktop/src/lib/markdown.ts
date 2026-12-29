import type { AttachmentInput } from "../types";

export type MarkdownBlock =
  | { type: "code"; language: string; content: string }
  | { type: "heading"; level: number; text: string }
  | { type: "list"; items: string[] }
  | { type: "paragraph"; text: string };

/**
 * Lightweight, XSS-safe Markdown block parser (zero dangerouslySetInnerHTML).
 * Splits fenced code blocks cleanly so each block gets a language badge and Copy button.
 */
export function parseMarkdownBlocks(input: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = [];
  const lines = input.replace(/\r\n/g, "\n").split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    const fenceMatch = line.match(/^```([a-zA-Z0-9_+-]*)\s*$/);
    if (fenceMatch) {
      const language = fenceMatch[1] || "text";
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push({ type: "code", language, content: codeLines.join("\n") });
      continue;
    }

    if (line.trim() === "") {
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      blocks.push({
        type: "heading",
        level: headingMatch[1].length,
        text: headingMatch[2].trim(),
      });
      i++;
      continue;
    }

    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, "").trim());
        i++;
      }
      blocks.push({ type: "list", items });
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].startsWith("```") &&
      !/^#{1,3}\s+/.test(lines[i]) &&
      !/^\s*[-*•]\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    if (paraLines.length > 0) {
      blocks.push({ type: "paragraph", text: paraLines.join("\n") });
    }
  }

  return blocks;
}

export function classifyAttachmentKind(filename: string, mimeType: string): string {
  const lower = filename.toLowerCase();
  if (mimeType.startsWith("image/") || /\.(png|jpe?g|webp|gif)$/.test(lower)) return "image";
  if (lower.endsWith(".pdf") || mimeType === "application/pdf") return "pdf";
  if (lower.endsWith(".csv") || mimeType === "text/csv") return "csv";
  if (/\.(ts|tsx|js|jsx|py|rs|cpp|c|h|hpp|go|java|json|yaml|yml|toml|sql|sh)$/.test(lower)) {
    return "code";
  }
  return "text";
}

export const MAX_ATTACHMENTS_PER_MESSAGE = 6;
const MAX_TEXT_SLICE_BYTES = 65_536;
const MAX_EXCERPT_CHARS = 8_000;
const MAX_IMAGE_BYTES = 5 * 1024 * 1024; // 5 MB cap to keep IPC/SQLite snappy

/**
 * Extracts a bounded, safe offline local excerpt or base64 image preview from a dropped File.
 * Uses `file.slice(...)` so multi-GB files never exhaust WebView memory.
 */
export async function extractAttachmentFromFile(file: File): Promise<AttachmentInput> {
  const kind = classifyAttachmentKind(file.name, file.type);

  if (kind === "image") {
    if (file.size > MAX_IMAGE_BYTES) {
      throw new Error(
        `Image "${file.name}" is larger than 5 MB. Please attach a smaller image.`,
      );
    }
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
      reader.onerror = () => reject(new Error(`Could not read image "${file.name}".`));
      reader.readAsDataURL(file);
    });
    return {
      filename: file.name,
      mime_type: file.type || "image/png",
      kind: "image",
      size_bytes: file.size,
      excerpt_text: `[Image attached: ${file.name}]`,
      image_base64_preview: dataUrl,
    };
  }

  // Read only a bounded head slice to prevent OOM on giant files.
  const boundedSlice = file.slice(0, MAX_TEXT_SLICE_BYTES);
  const raw = await boundedSlice.text();
  const excerpt =
    kind === "pdf"
      ? extractPrintablePdfText(raw, file.name).slice(0, MAX_EXCERPT_CHARS)
      : raw.slice(0, MAX_EXCERPT_CHARS);

  return {
    filename: file.name,
    mime_type: file.type || "text/plain",
    kind,
    size_bytes: file.size,
    excerpt_text: excerpt || `[Attached ${kind.toUpperCase()} file: ${file.name}]`,
    image_base64_preview: null,
  };
}

function extractPrintablePdfText(raw: string, filename: string): string {
  // Extract uncompressed literal text runs safely; if the PDF uses FlateDecode compressed
  // streams, return an honest note rather than feeding binary garbage to the model.
  const matches = raw.match(/\(([ -~]{3,})\)/g);
  if (!matches || matches.length === 0) {
    return `[Attached PDF "${filename}" uses compressed streams; paste the text excerpt or export as text/markdown for full analysis.]`;
  }
  const text = matches
    .map((m) => m.slice(1, -1))
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
  return text.length >= 16
    ? text
    : `[Attached PDF "${filename}" contains limited uncompressed text; paste key sections for full analysis.]`;
}
