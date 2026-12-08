export function MessageBody({ text }) {
  const blocks = parseBlocks(text);
  return (
    <div className="prose">
      {blocks.map((block, index) =>
        block.type === "code" ? (
          <pre key={index} className="code-window">
            {block.lang ? <span className="code-lang">{block.lang}</span> : null}
            <code>{block.text}</code>
          </pre>
        ) : (
          <p key={index}>{inline(block.text)}</p>
        ),
      )}
    </div>
  );
}

function parseBlocks(text) {
  const blocks = [];
  const pattern = /```(\w+)?\n?([\s\S]*?)```/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    const before = text.slice(cursor, match.index).trim();
    if (before) blocks.push({ type: "text", text: before });
    blocks.push({
      type: "code",
      lang: match[1] || "",
      text: match[2].replace(/\n$/, ""),
    });
    cursor = match.index + match[0].length;
  }
  const rest = text.slice(cursor).trim();
  if (rest) blocks.push({ type: "text", text: rest });
  if (blocks.length === 0) blocks.push({ type: "text", text: "" });
  return blocks;
}

function inline(text) {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, index) => {
    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={index}>{part.slice(1, -1)}</code>;
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }
    return part;
  });
}
