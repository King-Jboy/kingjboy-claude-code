export async function loadModels(signal) {
  const response = await fetch("/v1/models?view=messages", { signal });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(errorMessage(payload, response.status));
  }
  return (payload.data || []).map((model) => {
    const label = model.display_name || model.id;
    const slash = label.lastIndexOf("/");
    return {
      id: model.id,
      name: shortName(label),
      detail: slash === -1 ? "" : label.slice(0, slash),
    };
  });
}

export async function streamReply({ model, messages, signal, onText, onThinking }) {
  const response = await fetch("/v1/messages", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model,
      max_tokens: 8192,
      stream: true,
      messages: messages.map(({ role, content }) => ({ role, content })),
    }),
    signal,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(errorMessage(payload, response.status));
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const line = frame.split("\n").find((item) => item.startsWith("data:"));
      if (!line) continue;
      const raw = line.slice(5).trim();
      if (!raw || raw === "[DONE]") continue;
      const event = JSON.parse(raw);
      if (event.type === "error") {
        throw new Error(event.error?.message || "The model stopped with an error.");
      }
      const delta = event.delta;
      if (event.type !== "content_block_delta" || !delta) continue;
      if (delta.type === "text_delta" && delta.text) onText(delta.text);
      if (delta.type === "thinking_delta" && delta.thinking) onThinking(delta.thinking);
    }
  }
}

function shortName(value) {
  const parts = value.split("/");
  return parts[parts.length - 1].replace(/:free$/, "");
}

function errorMessage(payload, status) {
  return (
    payload?.error?.message ||
    payload?.detail ||
    `The proxy returned ${status}.`
  );
}
