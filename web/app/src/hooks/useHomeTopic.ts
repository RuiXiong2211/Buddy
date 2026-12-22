import { useCallback, useEffect, useRef, useState } from "react";
import type {
  CheckTopicResponse,
  ToastmastersPreset,
  TopicFallbackReason,
  TopicSource,
  VoiceAgentApi,
} from "../api";
import type { SessionMode } from "../protocol/messages";
import { errorMessage, isAbortError } from "../utils/errors";
import { useMountedRef } from "./useMountedRef";

const CHECK_DEBOUNCE_MS = 180;
const SUGGESTION_COUNT = 4;
const TOPIC_OK: CheckTopicResponse = { ok: true };

export function useHomeTopic(api: VoiceAgentApi, mode: SessionMode, preset: ToastmastersPreset) {
  const [topic, setTopic] = useState("");
  const [theme, setTheme] = useState("");
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [source, setSource] = useState<TopicSource>("model");
  const [fallbackReason, setFallbackReason] = useState<TopicFallbackReason | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [loadingSuggestions, setLoadingSuggestions] = useState(false);
  const [check, setCheck] = useState<CheckTopicResponse>(TOPIC_OK);
  const [checking, setChecking] = useState(false);
  const mountedRef = useMountedRef();
  const checkSeqRef = useRef(0);
  const genSeqRef = useRef(0);
  const suggestSeqRef = useRef(0);
  const tmPreset = mode === "toastmasters" ? preset : undefined;

  const reloadSuggestions = useCallback(() => {
    const seq = ++suggestSeqRef.current;
    const isCurrent = () => mountedRef.current && suggestSeqRef.current === seq;
    const controller = new AbortController();
    setLoadingSuggestions(true);
    void api
      .suggestTopics({ mode, preset: tmPreset, count: SUGGESTION_COUNT, signal: controller.signal })
      .then((res) => {
        if (isCurrent()) setSuggestions(res.topics);
      })
      .catch((err) => {
        if (isCurrent() && !isAbortError(err)) setSuggestions([]);
      })
      .finally(() => {
        if (isCurrent()) setLoadingSuggestions(false);
      });
    return () => controller.abort();
  }, [api, mode, mountedRef, tmPreset]);

  useEffect(() => reloadSuggestions(), [reloadSuggestions]);

  useEffect(() => {
    const trimmed = topic.trim();
    const seq = ++checkSeqRef.current;
    if (!trimmed) {
      setChecking(false);
      setCheck(TOPIC_OK);
      return;
    }
    const settle = (result: CheckTopicResponse) => {
      if (!mountedRef.current || checkSeqRef.current !== seq) return;
      setCheck(result);
      setChecking(false);
    };
    setChecking(true);
    const timer = window.setTimeout(() => {
      void api
        .checkTopic({ mode, preset: tmPreset, topic: trimmed })
        .then(settle)
        .catch(() => settle(TOPIC_OK));
    }, CHECK_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [api, mode, mountedRef, tmPreset, topic]);

  async function generate() {
    const seq = ++genSeqRef.current;
    const isCurrent = () => mountedRef.current && genSeqRef.current === seq;
    setGenerating(true);
    setGenError(null);
    try {
      const response = await api.generateTopic({
        mode,
        preset: tmPreset,
        theme: theme.trim() || undefined,
      });
      if (!isCurrent()) return;
      setTopic(response.topic);
      setSource(response.source);
      setFallbackReason(response.source === "list" ? (response.fallbackReason ?? null) : null);
    } catch (error) {
      if (isCurrent()) {
        setGenError(errorMessage(error, "Couldn't write a new topic, try again or type one"));
      }
    } finally {
      if (isCurrent()) setGenerating(false);
    }
  }

  function typeTopic(next: string) {
    setTopic(next);
    setTheme(next);
    setGenError(null);
  }

  function pickTopic(next: string) {
    setTopic(next);
    setTheme("");
    setGenError(null);
  }

  function reset() {
    genSeqRef.current += 1;
    setGenerating(false);
    setTopic("");
    setTheme("");
    setGenError(null);
    setFallbackReason(null);
  }

  return {
    topic,
    typeTopic,
    pickTopic,
    generating,
    genError,
    source,
    fallbackReason,
    suggestions,
    loadingSuggestions,
    reloadSuggestions,
    check,
    checking,
    generate,
    reset,
  };
}

export type HomeTopic = ReturnType<typeof useHomeTopic>;
