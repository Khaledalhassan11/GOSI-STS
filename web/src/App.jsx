// @ts-check
/**
 * The call page. GOSI's page heading holds the call; under it, what to ask
 * before the call, and what was said and the pages behind it once it starts.
 */

import { useCallback, useEffect, useState } from "react";

import { Conversation, Sources } from "./components/Conversation.jsx";
import { SettingsDialog } from "./components/Settings.jsx";
import { Footer, Header } from "./components/Shell.jsx";
import { Stage } from "./components/Stage.jsx";
import { SupportBanner, TopicCards, TopicPrompts } from "./components/Topics.jsx";
import { isLive, useCall } from "./lib/useCall.js";

const STORAGE = {
  voice: "gosi.voice",
  micId: "gosi.audio.inputId",
  speakerId: "gosi.audio.outputId",
  gateDb: "gosi.noiseGate",
};

function loadSettings() {
  const read = (key, fallback) => {
    try {
      return localStorage.getItem(key) ?? fallback;
    } catch {
      return fallback;
    }
  };
  const gate = Number(read(STORAGE.gateDb, "-50"));
  return {
    voice: read(STORAGE.voice, ""),
    micId: read(STORAGE.micId, ""),
    speakerId: read(STORAGE.speakerId, ""),
    gateDb: Number.isFinite(gate) ? Math.min(-3, Math.max(-66, gate)) : -50,
  };
}

export default function App() {
  const [config, setConfig] = useState(/** @type {any} */ (null));
  const [service, setService] = useState(/** @type {any} */ (null));
  const [loadError, setLoadError] = useState("");
  const [topic, setTopic] = useState("");
  const [settings, setSettings] = useState(loadSettings);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const call = useCall({ config });
  const live = isLive(call.state);

  // Bootstrap: where to dial, and what the assistant knows.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [configRes, serviceRes] = await Promise.all([fetch("api/config"), fetch("api/service")]);
        if (cancelled) return;
        setConfig(configRes.ok ? await configRes.json() : {});
        if (!serviceRes.ok) throw new Error(String(serviceRes.status));
        const payload = await serviceRes.json();
        if (!cancelled) setService(payload);
      } catch (err) {
        if (!cancelled) {
          console.warn("[app] bootstrap failed:", err);
          setLoadError("تعذّر الاتصال بالخادم. تأكد أنه يعمل ثم حدّث الصفحة.");
        }
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const voices = service?.voices || [];
  // A saved voice wins if the server still offers it; otherwise the server's default.
  const persona = voices.find((v) => v.id === settings.voice) || voices.find((v) => v.id === service?.default_voice);
  const agentName = persona?.name || "المساعد";
  const female = persona?.gender === "f";
  const missingKeys = service?.missing_keys || [];
  const scenarios = service?.scenarios || [];
  const talking = live || call.state === "connecting" || call.messages.length > 0;

  const changeSettings = useCallback((patch) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(STORAGE.voice, next.voice);
        localStorage.setItem(STORAGE.micId, next.micId);
        localStorage.setItem(STORAGE.speakerId, next.speakerId);
        localStorage.setItem(STORAGE.gateDb, String(next.gateDb));
      } catch { /* private mode */ }
      call.applySettings(next);
      return next;
    });
  }, [call]);

  const start = useCallback(() => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    void call.start({ ...settings, voice: persona?.id || "" });
  }, [call, persona, settings]);

  return (
    <>
      <Header page="call" passcode={Boolean(config?.passcode)} onSettings={() => setSettingsOpen(true)} />

      {missingKeys.length > 0 && (
        <p role="alert" className="bg-[#ffc65c] px-4 py-2.5 text-center text-[15px] font-medium text-navy">
          مفاتيح الخدمة غير مضبوطة في ملف <span className="ltr">.env</span>، والناقص منها <span className="ltr">{missingKeys.join(", ")}</span>. لن يعمل الاتصال حتى تُضبط.
        </p>
      )}

      <main className={`wrap flex flex-1 flex-col gap-5 py-5 ${talking ? "min-[900px]:h-[calc(100dvh-4.75rem)] min-[900px]:min-h-[46rem] min-[900px]:flex-none" : "pb-14"}`}>
        <Stage call={call} agentName={agentName} female={female} ready={Boolean(config)} onStart={start} onVoice={() => setSettingsOpen(true)} />

        {talking ? (
          <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)] gap-5 min-[900px]:grid-cols-[minmax(0,1fr)_23rem]">
            <Conversation messages={call.messages} agentName={agentName} />
            <div className="space-y-5 min-[900px]:min-h-0 min-[900px]:overflow-y-auto">
              <Sources sources={call.sources} knowledge={service?.knowledge} />
              <TopicPrompts scenarios={scenarios} openKey={topic} onOpen={setTopic} />
            </div>
          </div>
        ) : (
          <div className="mt-6 space-y-14">
            <TopicCards scenarios={scenarios} openKey={topic} onOpen={setTopic} hint={loadError} />
            <SupportBanner scenarios={scenarios} phone={service?.support || "199044"} />
          </div>
        )}
      </main>

      <Footer />

      <SettingsDialog
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={{ ...settings, voice: persona?.id || "" }}
        onChange={changeSettings}
        live={live}
        voices={voices}
      />
    </>
  );
}
