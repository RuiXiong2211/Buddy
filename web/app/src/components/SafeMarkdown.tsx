import type { ReactNode } from "react";

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const pattern = /(`[^`]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let match = pattern.exec(text);
  let part = 0;

  while (match !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${part++}`;
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(<code key={key}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={key}>{token.slice(1, -1)}</em>);
    } else {
      nodes.push(token);
    }
    lastIndex = match.index + token.length;
    match = pattern.exec(text);
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function isBulletLine(line: string): boolean {
  return /^\s*[-*]\s+/.test(line);
}

function isOrderedLine(line: string): boolean {
  return /^\s*\d+\.\s+/.test(line);
}

export function SafeMarkdown({ text }: { text: string }) {
  const normalized = text.replace(/\r\n/g, "\n");
  const lines = normalized.split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let keyIdx = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }

    if (line.trim().startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].trim().startsWith("```")) {
        i += 1;
      }
      blocks.push(
        <pre key={`b-${keyIdx++}`} className="chat-code-block">
          <code>{codeLines.join("\n")}</code>
        </pre>,
      );
      continue;
    }

    if (isBulletLine(line)) {
      const items: string[] = [];
      while (i < lines.length && isBulletLine(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i += 1;
      }
      const listKey = `b-${keyIdx++}`;
      blocks.push(
        <ul key={listKey} className="chat-list">
          {items.map((item, idx) => (
            <li key={`${listKey}-${idx}`}>{renderInline(item, `${listKey}-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    if (isOrderedLine(line)) {
      const items: string[] = [];
      while (i < lines.length && isOrderedLine(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i += 1;
      }
      const listKey = `b-${keyIdx++}`;
      blocks.push(
        <ol key={listKey} className="chat-list">
          {items.map((item, idx) => (
            <li key={`${listKey}-${idx}`}>{renderInline(item, `${listKey}-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trim().startsWith("```") &&
      !isBulletLine(lines[i]) &&
      !isOrderedLine(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const paraKey = `b-${keyIdx++}`;
    blocks.push(
      <p key={paraKey} className="chat-paragraph">
        {paraLines.map((pl, idx) => (
          <span key={`${paraKey}-${idx}`}>
            {idx > 0 && <br />}
            {renderInline(pl, `${paraKey}-${idx}`)}
          </span>
        ))}
      </p>,
    );
  }

  return <div className="chat-markdown">{blocks}</div>;
}
