import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ChatApiError, useApi, type ChatMessage } from "../api";
import { useModels } from "../hooks/useModelsStatus";
import type { SessionMode } from "../protocol/messages";
import { InlineLoadModelsButton } from "./InlineLoadModelsButton";
import { SafeMarkdown } from "./SafeMarkdown";

export const CHAT_THINKING_STORAGE_KEY = "va.chat.thinking";

export interface StarterChip {
  label: string;
  prompt: string;
}

export const STARTER_CHIPS: readonly StarterChip[] = [
  {
    label: "Review my notes",
    prompt: "Review my notes against what I said: what is missing, wrong, or unclear?",
  },
  {
    label: "Review my notes and diagram",
    prompt:
      "Review my notes and diagram analysis against what I said: what is missing, wrong, or unclear?",
  },
  {
    label: "What was my weakest answer?",
    prompt: "What was my weakest answer?",
  },
  {
    label: "Where did I ramble?",
    prompt: "Where did I ramble?",
  },
  {
    label: "Summarise my design",
    prompt: "Summarise my design",
  },
  {
    label: "What would a stronger answer to the hardest question look like?",
    prompt: "What would a stronger answer to the hardest question look like?",
  },
];

export const TOASTMASTERS_STARTER_CHIPS: readonly StarterChip[] = [
  {
    label: "What was my strongest point?",
    prompt: "What was my strongest point in this speech?",
  },
  {
    label: "Where could my structure be clearer?",
    prompt: "Where could the structure or transitions of my speech be clearer?",
  },
  {
    label: "How was my opening and closing?",
    prompt: "How effective were my opening and closing, and how could I sharpen them?",
  },
  {
    label: "What should I focus on next time?",
    prompt: "What is the single most impactful thing I should focus on for my next speech?",
  },
];

interface DisplayMessage extends ChatMessage {
  streamingThinking?: boolean;
  streamingAnswer?: boolean;
  thinkingExpanded?: boolean;
}

function readThinkingPreference(): boolean {
  try {
    if (typeof localStorage === "undefined") return true;
    const raw = localStorage.getItem(CHAT_THINKING_STORAGE_KEY);
    if (raw === "false") return false;
    return true;
  } catch {
    return true;
  }
}

function writeThinkingPreference(enabled: boolean): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(CHAT_THINKING_STORAGE_KEY, enabled ? "true" : "false");
    }
  } catch {
    undefined;
  }
}

function formatThoughtSeconds(ms: number | null): string {
  const secs = Math.max(1, Math.round((ms ?? 0) / 1000));
  return `Thought for ${secs} s`;
}

type ChatDisabledCode =
  | "live_session"
  | "models_warming_up"
  | "models_unloaded"
  | "models_loading"
  | "models_unloading";

function isChatDisabledCode(code: string): code is ChatDisabledCode {
  return (
    code === "live_session" ||
    code === "models_warming_up" ||
    code === "models_unloaded" ||
    code === "models_loading" ||
    code === "models_unloading"
  );
}

function disabledMessageFor(code: ChatDisabledCode): string {
  if (code === "live_session") {
    return "Chat is unavailable while a voice session is live.";
  }
  if (code === "models_unloaded") {
    return "Models are unloaded. Load them to chat about this session.";
  }
  if (code === "models_loading") {
    return "Models are loading. Chat will be available once loaded.";
  }
  if (code === "models_unloading") {
    return "Models are unloading. Load them again to chat.";
  }
  return "Models are still warming up. Chat will be available shortly.";
}

export interface ReviewChatPanelProps {
  sessionId: string;
  mode?: SessionMode;
  initialDisabledCode?: ChatDisabledCode | null;
}

export function ReviewChatPanel({
  sessionId,
  mode = "system_design",
  initialDisabledCode = null,
}: ReviewChatPanelProps) {
  const api = useApi();
  const models = useModels();
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [thinkingEnabled, setThinkingEnabled] = useState<boolean>(readThinkingPreference);
  const [streaming, setStreaming] = useState(false);
  const [sendError, setSendError] = useState<{ message: string; retryPrompt: string } | null>(null);
  const [disabledCode, setDisabledCode] = useState<ChatDisabledCode | null>(initialDisabledCode);
  const [truncatedContext, setTruncatedContext] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const streamingRef = useRef(false);
  const mountedRef = useRef(true);
  const messagesRef = useRef<HTMLDivElement | null>(null);
  const confirmClearRef = useRef<HTMLDivElement | null>(null);
  const pinnedToBottomRef = useRef(true);

  const loadHistory = useCallback(() => {
    setLoading(true);
    setLoadError(null);
    void api
      .chatHistory(sessionId)
      .then((items) => {
        if (!mountedRef.current) return;
        setMessages(
          items.map((item) => ({
            ...item,
            thinkingExpanded: false,
          })),
        );
        setLoading(false);
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        setLoadError(err instanceof Error ? err.message : "Could not load chat history.");
        setLoading(false);
      });
  }, [api, sessionId]);

  useEffect(() => {
    mountedRef.current = true;
    loadHistory();
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
    };
  }, [loadHistory]);

  useEffect(() => {
    const state = models.status?.state;
    if (state === "loaded") {
      setDisabledCode((prev) =>
        prev === "models_unloaded" || prev === "models_loading" || prev === "models_unloading"
          ? null
          : prev,
      );
    }
  }, [models.status?.state]);

  const effectiveDisabledCode: ChatDisabledCode | null =
    disabledCode ??
    (models.status?.state === "unloaded"
      ? "models_unloaded"
      : models.status?.state === "loading"
        ? "models_loading"
        : models.status?.state === "unloading"
          ? "models_unloading"
          : null);

  useEffect(() => {
    const node = messagesRef.current;
    if (!node || !pinnedToBottomRef.current) return;
    node.scrollTop = node.scrollHeight;
  }, [messages]);

  useEffect(() => {
    if (!confirmClear) return;
    confirmClearRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, [confirmClear]);

  const handleMessagesScroll = () => {
    const node = messagesRef.current;
    if (!node) return;
    pinnedToBottomRef.current = node.scrollHeight - node.scrollTop - node.clientHeight < 48;
  };

  const toggleThinking = (next: boolean) => {
    setThinkingEnabled(next);
    writeThinkingPreference(next);
  };

  const toggleMessageThinking = (msgId: string) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, thinkingExpanded: !m.thinkingExpanded } : m)),
    );
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const sendMessage = useCallback(
    async (rawText: string) => {
      const prompt = rawText.trim();
      if (!prompt || streamingRef.current || effectiveDisabledCode) return;

      streamingRef.current = true;
      const controller = new AbortController();
      abortRef.current = controller;
      setStreaming(true);
      setSendError(null);
      setConfirmClear(false);

      const nowIso = new Date().toISOString();
      const tempUserId = `u-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const tempAssistantId = `a-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const thinkingStart = Date.now();
      let thinkEndMs: number | null = null;
      let sawThinking = false;
      let sawAnswer = false;
      let sawDone = false;

      setMessages((prev) => [
        ...prev,
        {
          id: tempUserId,
          role: "user",
          content: prompt,
          thinking: null,
          thinking_ms: null,
          created_at: nowIso,
          truncated: false,
        },
        {
          id: tempAssistantId,
          role: "assistant",
          content: "",
          thinking: null,
          thinking_ms: null,
          created_at: nowIso,
          truncated: false,
          streamingThinking: thinkingEnabled,
          streamingAnswer: false,
          thinkingExpanded: false,
        },
      ]);

      try {
        for await (const event of api.chat(sessionId, prompt, {
          thinking: thinkingEnabled,
          signal: controller.signal,
        })) {
          if (!mountedRef.current) return;
          if (event.type === "thinking") {
            sawThinking = true;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      thinking: (m.thinking ?? "") + event.text,
                      streamingThinking: true,
                    }
                  : m,
              ),
            );
          } else if (event.type === "answer") {
            if (!sawAnswer && sawThinking) {
              thinkEndMs = Date.now() - thinkingStart;
            }
            sawAnswer = true;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      content: m.content + event.text,
                      thinking_ms: m.thinking_ms ?? thinkEndMs,
                      streamingThinking: false,
                      streamingAnswer: true,
                      thinkingExpanded: false,
                    }
                  : m,
              ),
            );
          } else if (event.type === "done") {
            sawDone = true;
            if (thinkEndMs === null && sawThinking) {
              thinkEndMs = Date.now() - thinkingStart;
            }
            if (event.truncated_context) {
              setTruncatedContext(true);
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      id: event.message_id || m.id,
                      thinking_ms: m.thinking_ms ?? thinkEndMs ?? event.thinking_ms,
                      truncated: event.truncated,
                      streamingThinking: false,
                      streamingAnswer: false,
                      thinkingExpanded: false,
                    }
                  : m,
              ),
            );
          } else if (event.type === "error") {
            if (isChatDisabledCode(event.code)) {
              setDisabledCode(event.code);
              setInput((prev) => prev || prompt);
            } else {
              setSendError({ message: event.message, retryPrompt: prompt });
            }
            setMessages((prev) =>
              prev.filter((m) => m.id !== tempAssistantId && m.id !== tempUserId),
            );
          }
        }

        if (!mountedRef.current) return;
        if (!sawDone) {
          if (sawThinking || sawAnswer) {
            const elapsed = thinkEndMs ?? (sawThinking ? Date.now() - thinkingStart : null);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      thinking_ms: m.thinking_ms ?? elapsed,
                      truncated: true,
                      streamingThinking: false,
                      streamingAnswer: false,
                      thinkingExpanded: false,
                    }
                  : m,
              ),
            );
          } else {
            setMessages((prev) =>
              prev.filter((m) => m.id !== tempAssistantId && m.id !== tempUserId),
            );
          }
        }
      } catch (err) {
        if (!mountedRef.current) return;
        const isAbort =
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError") ||
          (err instanceof Error && err.name === "AbortError");
        if (isAbort) {
          if (sawThinking || sawAnswer) {
            const elapsed = thinkEndMs ?? (sawThinking ? Date.now() - thinkingStart : null);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      thinking_ms: m.thinking_ms ?? elapsed,
                      truncated: true,
                      streamingThinking: false,
                      streamingAnswer: false,
                      thinkingExpanded: false,
                    }
                  : m,
              ),
            );
          } else {
            setMessages((prev) =>
              prev.filter((m) => m.id !== tempAssistantId && m.id !== tempUserId),
            );
          }
        } else if (err instanceof ChatApiError && isChatDisabledCode(err.code)) {
          setDisabledCode(err.code);
          setInput((prev) => prev || prompt);
          setMessages((prev) =>
            prev.filter((m) => m.id !== tempAssistantId && m.id !== tempUserId),
          );
        } else {
          const msg = err instanceof Error ? err.message : "Could not send chat message.";
          setSendError({ message: msg, retryPrompt: prompt });
          setMessages((prev) =>
            prev.filter((m) => m.id !== tempAssistantId && m.id !== tempUserId),
          );
        }
      } finally {
        streamingRef.current = false;
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
        if (mountedRef.current) {
          setStreaming(false);
        }
      }
    },
    [api, effectiveDisabledCode, sessionId, thinkingEnabled],
  );

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || streamingRef.current || effectiveDisabledCode) return;
    setInput("");
    void sendMessage(trimmed);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  const handleClear = async () => {
    setClearing(true);
    try {
      await api.clearChat(sessionId);
      if (!mountedRef.current) return;
      setMessages([]);
      setTruncatedContext(false);
      setSendError(null);
      setConfirmClear(false);
    } catch (err) {
      if (!mountedRef.current) return;
      setSendError({
        message: err instanceof Error ? err.message : "Could not clear chat.",
        retryPrompt: "",
      });
    } finally {
      if (mountedRef.current) {
        setClearing(false);
      }
    }
  };

  const chips = mode === "toastmasters" ? TOASTMASTERS_STARTER_CHIPS : STARTER_CHIPS;
  const subtitle =
    mode === "toastmasters"
      ? "Uses the transcript of your speech. Audio is not included."
      : "Uses the transcript, your notes, and diagram text analysis. The diagram image and audio are not included.";

  return (
    <section className="card chat-panel stack" style={{ marginTop: 16 }} aria-label="Session chat">
      <div className="chat-header row">
        <div className="grow">
          <h2>Chat</h2>
          <p className="dim chat-subtitle">{subtitle}</p>
        </div>
        <div className="row chat-controls">
          <label className="chat-toggle">
            <input
              type="checkbox"
              checked={thinkingEnabled}
              onChange={(event) => toggleThinking(event.target.checked)}
              disabled={streaming}
            />
            <span>Thinking</span>
          </label>
          <button
            type="button"
            className="btn"
            disabled={streaming || clearing || messages.length === 0}
            onClick={() => setConfirmClear(true)}
          >
            Clear chat
          </button>
        </div>
      </div>

      {confirmClear && (
        <div
          ref={confirmClearRef}
          className="banner warn row chat-confirm"
          role="alert"
          onKeyDown={(event) => {
            if (event.key === "Escape" && !clearing) {
              setConfirmClear(false);
            }
          }}
        >
          <span className="grow">Clear all messages in this chat?</span>
          <button
            type="button"
            className="btn danger"
            disabled={clearing}
            onClick={() => void handleClear()}
          >
            {clearing ? "Clearing…" : "Confirm clear"}
          </button>
          <button
            type="button"
            className="btn"
            disabled={clearing}
            onClick={() => setConfirmClear(false)}
          >
            Cancel
          </button>
        </div>
      )}

      {effectiveDisabledCode && (
        <div className="banner warn row" role="status" data-testid="chat-models-banner">
          <span className="grow">{disabledMessageFor(effectiveDisabledCode)}</span>
          {effectiveDisabledCode === "models_unloaded" ? (
            <InlineLoadModelsButton />
          ) : effectiveDisabledCode === "models_loading" ||
            effectiveDisabledCode === "models_unloading" ? null : (
            <button type="button" className="btn" onClick={() => setDisabledCode(null)}>
              Try again
            </button>
          )}
        </div>
      )}

      {truncatedContext && (
        <div className="banner warn" role="status">
          Earlier turns were omitted to fit the context limit.
        </div>
      )}

      {loadError && (
        <div className="banner bad row" role="alert">
          <span className="grow">{loadError}</span>
          <button type="button" className="btn" onClick={loadHistory}>
            Retry
          </button>
        </div>
      )}

      <div className="chat-messages stack" ref={messagesRef} onScroll={handleMessagesScroll}>
        {loading ? (
          <p className="dim">Loading chat…</p>
        ) : messages.length === 0 ? (
          <div className="chat-empty stack">
            <p className="dim">Ask the local coach about this session, or pick a starter prompt:</p>
            <div className="chat-chips">
              {chips.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  className="chat-chip"
                  disabled={streaming || Boolean(effectiveDisabledCode)}
                  onClick={() => void sendMessage(chip.prompt)}
                >
                  {chip.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <article key={msg.id} className={`chat-msg ${msg.role}`}>
              <div className="chat-msg-role">{msg.role === "user" ? "You" : "Coach"}</div>
              {msg.role === "assistant" && (msg.thinking || msg.streamingThinking) && (
                <div className="chat-thinking">
                  <button
                    type="button"
                    className="chat-thinking-toggle"
                    aria-expanded={Boolean(msg.thinkingExpanded)}
                    onClick={() => toggleMessageThinking(msg.id)}
                  >
                    {msg.streamingThinking
                      ? "Thinking…"
                      : formatThoughtSeconds(msg.thinking_ms)}
                  </button>
                  {msg.thinkingExpanded && (
                    <div className="chat-thinking-body">{msg.thinking || "…"}</div>
                  )}
                </div>
              )}
              <div className="chat-msg-body">
                {msg.role === "assistant" ? (
                  msg.content ? (
                    <SafeMarkdown text={msg.content} />
                  ) : msg.streamingThinking ? null : (
                    <span className="dim">…</span>
                  )
                ) : (
                  <p className="chat-paragraph">{msg.content}</p>
                )}
              </div>
              {msg.truncated && (
                <div className="chat-msg-meta">
                  <span className="pill warn plain">Stopped early</span>
                </div>
              )}
            </article>
          ))
        )}
      </div>

      {sendError && (
        <div className="banner bad row" role="alert">
          <span className="grow">{sendError.message}</span>
          {sendError.retryPrompt && (
            <button
              type="button"
              className="btn"
              onClick={() => void sendMessage(sendError.retryPrompt)}
            >
              Retry
            </button>
          )}
        </div>
      )}

      <div className="chat-composer row">
        <textarea
          className="chat-input grow"
          rows={2}
          placeholder={
            mode === "toastmasters"
              ? "Ask about your speech transcript…"
              : "Ask about your transcript, notes, or diagram analysis…"
          }
          aria-label="Chat message"
          value={input}
          disabled={streaming || Boolean(effectiveDisabledCode)}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={handleKeyDown}
        />
        {streaming ? (
          <button type="button" className="btn danger" onClick={handleStop}>
            Stop
          </button>
        ) : (
          <button
            type="button"
            className="btn primary"
            disabled={!input.trim() || Boolean(effectiveDisabledCode)}
            onClick={handleSubmit}
          >
            Send
          </button>
        )}
      </div>
    </section>
  );
}
