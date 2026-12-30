// @ts-check
/** One call in full: what came of it, the recording, and every turn beside the pages it drew on. */

import { useCallback, useEffect, useRef, useState } from "react";

import { TONE_TEXT, duration, moment } from "../lib/format.js";
import { Chevron } from "./Chevron.jsx";
import { Icon } from "./Icons.jsx";

/** @param {number} seconds */
function stamp(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}

function Field({ label, children }) {
  return (
    <div>
      <dt className="text-[14px] text-soft">{label}</dt>
      <dd className="font-medium">{children || <span className="font-normal text-soft">لم يُذكر</span>}</dd>
    </div>
  );
}

/** @param {{ row: import("../../../demo/dashboard-derive.js").Row, onBack: () => void }} props */
export function CallDetail({ row, onBack }) {
  const audioRef = useRef(/** @type {HTMLAudioElement | null} */ (null));
  const [playingAt, setPlayingAt] = useState(-1);
  const started = moment(row.startedAt);

  const seek = useCallback((/** @type {number} */ at) => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = Math.max(0, at);
    void audio.play().catch(() => {});
  }, []);

  useEffect(() => {
    const onKey = (/** @type {KeyboardEvent} */ event) => { if (event.key === "Escape") onBack(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onBack]);

  return (
    <div className="space-y-5">
      <section className="panel px-6 py-7 sm:px-9">
        <button type="button" onClick={onBack} className="more mb-4"><Icon name="back" className="size-[18px]" /><span className="underline decoration-[1.5px] underline-offset-[6px]">سجل المكالمات</span></button>
        <h1 className="text-[clamp(1.5rem,2.8vw,2.1rem)] font-semibold">{row.headline}</h1>
        <p className="mt-2 flex flex-wrap items-center gap-x-6 gap-y-1 text-[15px] text-soft tabular">
          {row.outcome && <span className={`font-semibold ${TONE_TEXT[row.tone]}`}>{row.outcome}</span>}
          <span className="flex items-center gap-1.5"><Icon name="clock" className="size-[17px] text-mark" />{started.date}، {started.time}</span>
          <span>{duration(row.durationS)}</span>
          {row.agent && <span>{row.agent}</span>}
        </p>
        <audio
          ref={audioRef}
          controls
          preload="metadata"
          aria-label="تسجيل المكالمة"
          src={`/api/dashboard/calls/${encodeURIComponent(row.id)}/audio`}
          onTimeUpdate={(event) => setPlayingAt(event.currentTarget.currentTime)}
          className="mt-6 h-12 w-full"
        />
      </section>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[minmax(0,1fr)_23rem] lg:items-start">
        <section>
          <div className="band"><h2 className="text-xl font-semibold">نص المكالمة</h2></div>
          {!row.turns.length && <p className="bg-panel p-8 text-center text-soft">لا يوجد نص لهذه المكالمة.</p>}
          <ol className="mt-2 space-y-2">
            {row.turns.map((turn, index) => {
              const at = Number(turn.at) || 0;
              const next = Number(row.turns[index + 1]?.at);
              const current = playingAt >= at && (!Number.isFinite(next) || playingAt < next);
              return (
                <li key={index} className={`grid gap-x-5 gap-y-2 px-5 py-5 transition-colors sm:grid-cols-[4.75rem_minmax(0,1fr)] sm:px-8 ${current ? "bg-panel-2" : "bg-panel"}`}>
                  <button type="button" onClick={() => seek(at)} title="تشغيل التسجيل من هنا" className="flex min-h-9 items-center gap-1.5 self-start text-[14.5px] font-semibold text-link hover:underline">
                    <Icon name="play" className="size-4" /><span className="ltr tabular">{stamp(at)}</span>
                  </button>
                  <div className="space-y-2.5 text-[16px] leading-[1.8]">
                    {turn.question && <p className="flex gap-3"><Chevron to="right" className="mt-2 h-4 w-[11px] text-blue" /><span><span className="font-semibold">المتصل: </span>{turn.question}</span></p>}
                    <p className="flex gap-3"><Chevron className="mt-2 h-4 w-[11px] text-mark" /><span><span className="font-semibold">{row.agent || "المساعد"}: </span>{turn.answer || <span className="text-soft">قاطعه المتصل</span>}</span></p>
                    {(turn.sources || []).length > 0 && (
                      <ul className="ps-6 text-[14.5px] text-soft">
                        {(turn.sources || []).map((s) => (
                          <li key={s.title + s.url}><a href={s.url} target="_blank" rel="noreferrer" className="underline decoration-line underline-offset-4 hover:decoration-current">{s.title}</a></li>
                        ))}
                      </ul>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        </section>

        <div className="space-y-5">
          {row.unanswered && (
            <section className="tone-lavender rounded-[20px] px-6 py-6">
              <h2 className="text-[17px] font-semibold">سؤال بقي بلا جواب</h2>
              <p className="mt-1">{row.unanswered}</p>
            </section>
          )}
          {row.nextAction && (
            <section className="tone-silver rounded-[20px] px-6 py-6">
              <h2 className="text-[17px] font-semibold">المطلوب من فريق الخدمة</h2>
              <p className="mt-1">{row.nextAction}</p>
            </section>
          )}
          <section className="panel px-6 py-6">
            <h2 className="mb-3 text-[17px] font-semibold">ملخص المكالمة</h2>
            {row.summarised ? (
              <dl className="space-y-3">
                <Field label="الموضوع">{row.topic}</Field>
                <Field label="التصنيف">{row.category}</Field>
                <Field label="نوع الطلب">{row.requestType}</Field>
                <Field label="انطباع المتصل">{row.sentiment}</Field>
                <Field label="الخدمة أو القناة التي وُجّه إليها">{row.service}</Field>
              </dl>
            ) : (
              <p className="text-soft">لم يُستخرج ملخص هذه المكالمة. سيُعاد استخراجه عند تشغيل الخادم التالي.</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
