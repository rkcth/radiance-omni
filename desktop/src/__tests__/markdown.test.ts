import { describe, expect, it } from "vitest";
import { classifyAttachmentKind, parseMarkdownBlocks } from "../lib/markdown";

describe("markdown parser and attachment classifier", () => {
  it("parses headings, paragraphs, bullet lists, and fenced code blocks", () => {
    const md = [
      "# Summary",
      "Found the bug in calc.py.",
      "- Fix tax calculation",
      "- Add unit test",
      "```python",
      "def total(x):",
      "    return x * 1.08",
      "```",
    ].join("\n");

    const blocks = parseMarkdownBlocks(md);
    expect(blocks).toEqual([
      { type: "heading", level: 1, text: "Summary" },
      { type: "paragraph", text: "Found the bug in calc.py." },
      { type: "list", items: ["Fix tax calculation", "Add unit test"] },
      { type: "code", language: "python", content: "def total(x):\n    return x * 1.08" },
    ]);
  });

  it("classifies PDF, CSV, code, image, and text files accurately", () => {
    expect(classifyAttachmentKind("Q4_report.pdf", "application/pdf")).toBe("pdf");
    expect(classifyAttachmentKind("expenses.csv", "text/csv")).toBe("csv");
    expect(classifyAttachmentKind("calc.py", "text/x-python")).toBe("code");
    expect(classifyAttachmentKind("diagram.png", "image/png")).toBe("image");
    expect(classifyAttachmentKind("notes.txt", "text/plain")).toBe("text");
  });
});
