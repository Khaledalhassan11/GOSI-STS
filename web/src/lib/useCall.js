// @ts-check
/**
 * The call, as React state.
 *
 * The realtime client itself is the existing, tested `S2sWsRealtimeClient`
 * (demo/ws/s2s-ws-client.js): an EventTarget that owns the socket, the mic
 * and the playback worklet. This hook only subscribes to its events and
 * keeps the parts a component needs to render — the status, the transcript,
 * and how the call ended. Audio levels are deliberately NOT state: the
 * client's visualiser writes them to CSS custom properties every frame, and
 * the orb reads them from there, so a loud room never re-renders the page.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import { S2sWsRealtimeClient } from "../../../demo/ws/s2s-ws-client.js";

/** Where the built worklets are served from (see vite.config.js). */
const WORKLET_BASE = "/app/worklets/";

/**
 * @typedef {"idle" | "connecting" | "listening" | "user-speaking" | "processing"
 *   | "ai-speaking" | "ended" | "error"} CallState
 *
 * @typedef {Object} Message
 * @property {string} key
 * @property {"caller" | "agent"} role
 * @property {string} text
 * @property {boolean} partial
 * @property {boolean} interrupted
 */

/** Client status -> what the page calls it. @type {Record<string, CallState>} */
const STATUS_MAP = {
  "creating-session": "connecting",
  connecting: "connecting",
  queued: "connecting",
  "your-turn": "connecting",
  connected: "listening",
  "user-speaking": "user-speaking",
  processing: "processing",
  "ai-speaking": "ai-speaking",
  error: "error",
};

const LIVE = new Set(["listening", "user-speaking", "processing", "ai-speaking"]);

/** @param {CallState} state */
export function isLive(state) {
  return LIVE.has(state);
}

/**
 * @param {{ config: any, onError?: (message: string) => void }} options
 */
export function useCall({ config, onError }) {
  const [state, setState] = useState(/** @type {CallState} */ ("idle"));
  const [messages, setMessages] = useState(/** @type {Message[]} */ ([]));
  const [error, setError] = useState("");
  const [muted, setMuted] = useState(false);
  const [sources, setSources] = useState(/** @type {any[]} */ ([]));

  const clientRef = useRef(/** @type {any} */ (null));
  const micRef = useRef(/** @type {MediaStream | null} */ (null));
  const hangupRef = useRef(/** @type {number} */ (0));
  // The live client, so the teardown on unmount does not depend on state.
  const liveRef = useRef(false);

  /** Add or replace one side of the conversation, keyed the way the
   *  protocol keys it: user turns by item, agent turns by response. */
  const upsert = useCallback((key, role, text, partial) => {
    if (!key) return;
    setMessages((prev) => {
      const index = prev.findIndex((m) => m.key === key);
      if (index === -1) return [...prev, { key, role, text, partial, interrupted: false }];
      const next = [...prev];
      next[index] = { ...next[index], text, partial };
      return next;
    });
  }, []);

  const teardown = useCallback(async () => {
    if (hangupRef.current) {
      clearTimeout(hangupRef.current);
      hangupRef.current = 0;
    }
    const client = clientRef.current;
    clientRef.current = null;
    liveRef.current = false;
    if (client) {
      try {
        await client.close();
      } catch (err) {
        console.warn("[call] error closing the client:", err);
      }
    }
    if (micRef.current) {
      for (const track of micRef.current.getTracks()) track.stop();
      micRef.current = null;
    }
    setMuted(false);
  }, []);

  /** Stop the call and return to idle. */
  const hangUp = useCallback(async () => {
    await teardown();
    setState("idle");
  }, [teardown]);

  const start = useCallback(
    async (settings) => {
      await teardown();
      setMessages([]);
      setError("");
      setSources([]);
      setState("connecting");

      // The AudioContext must be created inside the click that started the
      // call: iOS refuses to start one later, and the whole call is silent.
      let audioContext = null;
      try {
        const Ctx = window.AudioContext || /** @type {any} */ (window).webkitAudioContext;
        audioContext = new Ctx({ latencyHint: "interactive" });
        if (audioContext.state === "suspended") void audioContext.resume().catch(() => {});
      } catch (err) {
        console.warn("[call] AudioContext init failed:", err);
      }

      const constraints = {
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          ...(settings.micId ? { deviceId: { ideal: settings.micId } } : {}),
        },
      };

      const target = connectionTarget(config);
      const client = new S2sWsRealtimeClient({
        ...target,
        voice: settings.voice,
        startupGreeting: config.startupGreeting || "",
        workletBase: WORKLET_BASE,
        noiseGate: { enabled: settings.gateDb > -66, thresholdDb: settings.gateDb },
        audioOutputId: settings.speakerId || "",
        acquireMic: async () => {
          micRef.current = await navigator.mediaDevices.getUserMedia(constraints);
          return micRef.current;
        },
        ...(audioContext ? { audioContext } : {}),
      });
      clientRef.current = client;
      liveRef.current = true;

      client.addEventListener("status", (event) => {
        const next = STATUS_MAP[event.detail.status];
        if (next) setState((current) => (current === "ended" ? current : next));
        // The voice is working again, so the last fault is over.
        if (next === "ai-speaking") setError("");
      });

      client.addEventListener("transcript", (event) => {
        const d = event.detail;
        const key = d.role === "user" ? d.itemId : d.responseId;
        upsert(key, d.role === "user" ? "caller" : "agent", d.text, d.partial);
      });

      client.addEventListener("response-finished", (event) => {
        const { responseId, status } = event.detail;
        if (status !== "cancelled" || !responseId) return;
        // The caller spoke over the agent: keep what they heard, and mark it.
        setMessages((prev) =>
          prev.map((m) => (m.key === responseId ? { ...m, interrupted: true, partial: false } : m)),
        );
      });

      client.addEventListener("sources", (event) => setSources(event.detail.sources));

      client.addEventListener("call-ended", (event) => {
        // The agent said its farewell. Its audio is still queued in the
        // browser, so let it play out before the line drops.
        setState("ended");
        hangupRef.current = window.setTimeout(() => {
          hangupRef.current = 0;
          void teardown();
        }, Math.max(0, event.detail.drainMs || 0) + 900);
      });

      client.addEventListener("error", (event) => {
        const message = event.detail.error instanceof Error ? event.detail.error.message : String(event.detail.error);
        setError(message);
        setState("error");
        onError?.(message);
        void teardown();
      });

      // Non-fatal: the line is still up. Shown on the page, because when the
      // voice service is what failed the agent cannot say so out loud.
      client.addEventListener("server-error", (event) => {
        const message = event.detail.error instanceof Error ? event.detail.error.message : String(event.detail.error);
        console.warn("[call] server error (non-fatal):", message);
        setError(message);
      });

      try {
        await client.connect();
      } catch (err) {
        if (audioContext) void audioContext.close().catch(() => {});
        const message = err instanceof Error ? err.message : String(err);
        await teardown();
        setError(message);
        setState("error");
        onError?.(message);
      }
    },
    [config, onError, teardown, upsert],
  );

  const toggleMute = useCallback(() => {
    setMuted((wasMuted) => {
      const next = !wasMuted;
      for (const track of micRef.current?.getAudioTracks() ?? []) track.enabled = !next;
      clientRef.current?.setMuted(next);
      return next;
    });
  }, []);

  /** Voice and speaker can change mid-call; the mic needs a fresh start. */
  const applySettings = useCallback((settings) => {
    const client = clientRef.current;
    if (!client) return;
    client.updateSession({ voice: settings.voice });
    client.setNoiseGate?.({ enabled: settings.gateDb > -66, thresholdDb: settings.gateDb });
    void client.setAudioOutputDevice?.(settings.speakerId || "");
  }, []);

  // A tab closed mid-call should not leave the mic running.
  useEffect(() => () => { if (liveRef.current) void teardown(); }, [teardown]);

  return { state, messages, error, muted, sources, start, hangUp, toggleMute, applySettings };
}

/**
 * Where to dial, per the deploy's mode (see demo/server.py /api/config):
 * a URL the deployment pinned, or the same-origin session proxy in front of
 * a load balancer.
 */
function connectionTarget(config) {
  const pinned = (config?.s2sUrl || "").trim();
  if (pinned) return { directUrl: normaliseWsUrl(pinned) };
  if (config?.lb) return { sessionUrl: "api/session" };
  throw new Error("لم يُضبط عنوان الخادم الصوتي في هذا النشر.");
}

/** @param {string} raw */
function normaliseWsUrl(raw) {
  let s = raw.trim();
  if (!/^wss?:\/\//i.test(s)) {
    s = /^https?:\/\//i.test(s) ? s.replace(/^http/i, "ws") : `${location.protocol === "https:" ? "wss" : "ws"}://${s}`;
  }
  try {
    const url = new URL(s);
    if (url.pathname === "" || url.pathname === "/") url.pathname = "/v1/realtime";
    return url.toString();
  } catch {
    return s;
  }
}
