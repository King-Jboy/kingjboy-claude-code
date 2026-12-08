import { useEffect, useMemo, useRef, useState } from "react";
import { loadModels, streamReply } from "./api.js";
import { MessageBody } from "./markdown.jsx";

const STORAGE_KEY = "fcc-web-chats";

export function App() {
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("");
  const [chats, setChats] = useState(() => readChats());
  const [activeId, setActiveId] = useState(() => readChats()[0]?.id || "");
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const abortRef = useRef(null);
  const scrollerRef = useRef(null);
  const active = chats.find((chat) => chat.id === activeId) || null;
  const selected = models.find((model) => model.id === modelId) || models[0];

  useEffect(() => {
    const controller = new AbortController();
    loadModels(controller.signal)
      .then((next) => {
        setModels(next);
        setModelId((current) => {
          if (current && next.some((model) => model.id === current)) return current;
          const saved = localStorage.getItem("fcc-web-model");
          if (saved && next.some((model) => model.id === saved)) return saved;
          return next[0]?.id || "";
        });
        setError("");
      })
      .catch((reason) => {
        if (reason.name === "AbortError") return;
        setError(reason.message);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  }, [chats]);

  useEffect(() => {
    const node = scrollerRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [active?.messages, busy]);

  const greeting = useMemo(() => {
    const hour = new Date().getHours();
    if (hour < 12) return "Morning";
    if (hour < 18) return "Afternoon";
    return "Evening";
  }, []);

  const visibleChats = chats.filter((chat) =>
    chat.title.toLowerCase().includes(query.trim().toLowerCase()),
  );
  const isEmpty = !active || active.messages.length === 0;

  function startChat() {
    const chat = {
      id: crypto.randomUUID(),
      title: "New chat",
      messages: [],
    };
    setChats((current) => [chat, ...current]);
    setActiveId(chat.id);
    setDraft("");
    setError("");
    setSidebarOpen(false);
  }

  function removeChat(id) {
    setChats((current) => current.filter((chat) => chat.id !== id));
    if (activeId === id) setActiveId("");
  }

  async function send() {
    const text = draft.trim();
    if (!text || busy || !selected) return;
    const chatId = active?.id || crypto.randomUUID();
    const history = active?.messages || [];
    const nextMessages = [...history, { role: "user", content: text }];
    const title =
      history.length === 0 ? text.slice(0, 42) : active?.title || "New chat";
    setChats((current) => {
      const rest = current.filter((chat) => chat.id !== chatId);
      return [
        {
          id: chatId,
          title,
          messages: [
            ...nextMessages,
            { role: "assistant", content: "", thinking: "" },
          ],
        },
        ...rest,
      ];
    });
    setActiveId(chatId);
    setDraft("");
    setError("");
    setBusy(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamReply({
        model: selected.id,
        messages: nextMessages,
        signal: controller.signal,
        onText: (delta) => updateAssistant(chatId, "content", delta),
        onThinking: (delta) => updateAssistant(chatId, "thinking", delta),
      });
    } catch (reason) {
      if (reason.name !== "AbortError") setError(reason.message);
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  }

  function stop() {
    abortRef.current?.abort();
  }

  function updateAssistant(chatId, field, delta) {
    setChats((current) =>
      current.map((chat) => {
        if (chat.id !== chatId) return chat;
        const messages = chat.messages.map((message, index) => {
          if (index !== chat.messages.length - 1 || message.role !== "assistant") {
            return message;
          }
          return { ...message, [field]: `${message[field] || ""}${delta}` };
        });
        return { ...chat, messages };
      }),
    );
  }

  const composer = (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
    >
      {error ? <p className="error">{error}</p> : null}
      <div className="composer-card">
        <textarea
          value={draft}
          rows={2}
          placeholder="How can I help you today?"
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              send();
            }
          }}
        />
        <div className="composer-bar">
          <span className="composer-hint">Enter to send</span>
          <div className="model-picker">
            <button
              type="button"
              aria-haspopup="listbox"
              aria-expanded={menuOpen}
              onClick={() => setMenuOpen((open) => !open)}
              disabled={models.length === 0}
            >
              {selected?.name || "No pinned models"}
            </button>
            {menuOpen && models.length > 0 ? (
              <ul className="model-menu" role="listbox">
                {models.map((model) => (
                  <li key={model.id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={model.id === selected?.id}
                      onClick={() => {
                        setModelId(model.id);
                        localStorage.setItem("fcc-web-model", model.id);
                        setMenuOpen(false);
                      }}
                    >
                      <strong>{model.name}</strong>
                      <span>{model.detail}</span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
          {busy ? (
            <button className="send stop" type="button" onClick={stop} aria-label="Stop">
              <span />
            </button>
          ) : (
            <button
              className="send"
              type="submit"
              aria-label="Send"
              disabled={!draft.trim() || !selected}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 19V6M12 6l-6 6M12 6l6 6" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </form>
  );

  return (
    <div className="shell">
      <aside className={sidebarOpen ? "sidebar open" : "sidebar"}>
        <div className="brand">
          <Spike />
          <span>Claude</span>
        </div>
        <button className="new-chat" type="button" onClick={startChat}>
          <span>+</span> New chat
        </button>
        <label className="search">
          <span className="sr">Search chats</span>
          <input
            value={query}
            placeholder="Search"
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        <p className="section-label">Chats</p>
        <nav className="chat-list">
          {visibleChats.map((chat) => (
            <div
              key={chat.id}
              className={chat.id === activeId ? "chat-row active" : "chat-row"}
            >
              <button
                type="button"
                onClick={() => {
                  setActiveId(chat.id);
                  setSidebarOpen(false);
                }}
              >
                {chat.title}
              </button>
              <button
                className="icon-button"
                type="button"
                aria-label="Delete chat"
                onClick={() => removeChat(chat.id)}
              >
                ×
              </button>
            </div>
          ))}
        </nav>
      </aside>
      {sidebarOpen ? (
        <button
          className="scrim"
          type="button"
          aria-label="Close menu"
          onClick={() => setSidebarOpen(false)}
        />
      ) : null}
      <main className="stage">
        <header className="topbar">
          <button
            className="menu-toggle"
            type="button"
            onClick={() => setSidebarOpen(true)}
          >
            Menu
          </button>
        </header>
        {isEmpty ? (
          <div className="hero">
            <h1>
              <Spike />
              {greeting}
            </h1>
            {composer}
          </div>
        ) : (
          <>
            <section className="thread" ref={scrollerRef}>
              {active.messages.map((message, index) => (
                <article
                  key={`${active.id}-${index}`}
                  className={message.role === "user" ? "turn user" : "turn"}
                >
                  {message.role === "assistant" && message.thinking ? (
                    <details className="thinking">
                      <summary>Thinking</summary>
                      <p>{message.thinking}</p>
                    </details>
                  ) : null}
                  {message.content ? <MessageBody text={message.content} /> : null}
                </article>
              ))}
            </section>
            {composer}
          </>
        )}
      </main>
    </div>
  );
}

function readChats() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function Spike() {
  return (
    <svg className="spike" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M12 1.5 13.4 10.6 22.5 12 13.4 13.4 12 22.5 10.6 13.4 1.5 12 10.6 10.6Z" />
    </svg>
  );
}
