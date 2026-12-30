// @ts-check
/** What to ask: GOSI's four service cards, and its line to a human. */

import { SUPPORT_SCENARIO, fillTopics } from "../lib/topics.js";
import { Chevron } from "./Chevron.jsx";
import { Icon } from "./Icons.jsx";

/** @param {{ callers: any[], className?: string }} props */
function Questions({ callers, className = "" }) {
  return callers.map((c) => (
    <div key={c.id} className={className}>
      <h3 className="mb-1 text-[15px] font-semibold">{c.title}</h3>
      <ul className="text-[15px] leading-relaxed">{c.questions.map((q) => <li key={q}>«{q}»</li>)}</ul>
    </div>
  ));
}

/** @param {{ scenarios: any[], openKey: string, onOpen: (key: string) => void, hint: string }} props */
export function TopicCards({ scenarios, openKey, onOpen, hint }) {
  const topics = fillTopics(scenarios);
  const cols = topics.map((t) => (t.key === openKey ? "2.7fr" : "1fr")).join(" ");
  return (
    <section aria-labelledby="topics-title">
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-x-8 gap-y-1">
        <h2 id="topics-title" className="text-[clamp(1.4rem,2.4vw,1.9rem)] font-semibold">عمّ تريد أن تسأل؟</h2>
        <p className="text-[15px] text-soft">اختر موضوعاً لترى أسئلة تقولها بصوتك، أو اسأل ما تشاء.</p>
      </div>
      {!topics.length && <p role={hint ? "alert" : undefined} className="panel p-8 text-center text-soft">{hint || "جارٍ التحميل"}</p>}
      <div className="topics" style={/** @type {any} */ ({ "--cols": cols })}>
        {topics.map((t) => {
          const open = t.key === openKey;
          return (
            <article key={t.key} className={`topic tone-${t.tone}`} data-open={open || undefined}>
              <button type="button" className="topic-head" aria-expanded={open} aria-controls={`topic-${t.key}`} aria-label={t.name} onClick={() => onOpen(open ? "" : t.key)}>
                <span className="topic-title text-[clamp(1.25rem,1.9vw,1.6rem)] font-semibold leading-[1.45]">{t.title}</span>
                <Chevron className="topic-chevron mt-2 h-5 w-3.5" />
              </button>
              {open && (
                <div id={`topic-${t.key}`} className="topic-body enter space-y-3">
                  <Questions callers={t.callers} />
                </div>
              )}
              <img src={`/app/brand/${t.photo}`} alt="" className="topic-photo" loading="lazy" />
            </article>
          );
        })}
      </div>
    </section>
  );
}

/** The same questions during a call, small enough to sit beside the conversation. */
export function TopicPrompts({ scenarios, openKey, onOpen }) {
  const topics = fillTopics(scenarios);
  const current = topics.find((t) => t.key === openKey) || topics[0];
  if (!current) return null;
  return (
    <section aria-label="أسئلة للتجربة" className="panel p-5">
      <h2 className="mb-3 text-[17px] font-semibold">جرّب أن تسأل</h2>
      <div className="mb-4 grid grid-cols-4 gap-1.5" role="group" aria-label="الموضوع">
        {topics.map((t) => (
          <button key={t.key} type="button" title={t.name} aria-label={t.name} aria-pressed={t === current} onClick={() => onOpen(t.key)}
            className={`tone-${t.tone} grid h-9 place-items-center rounded-lg transition-opacity ${t === current ? "" : "opacity-45 hover:opacity-80"}`}>
            <Chevron className={`h-3.5 w-2.5 transition-transform ${t === current ? "-rotate-90" : ""}`} />
          </button>
        ))}
      </div>
      <div className="space-y-4 [&_li]:border-t [&_li]:border-line [&_li]:py-2"><Questions callers={current.callers} /></div>
    </section>
  );
}

/** @param {{ scenarios: any[], phone: string }} props */
export function SupportBanner({ scenarios, phone }) {
  const caller = scenarios.find((s) => s.id === SUPPORT_SCENARIO);
  if (!caller) return null;
  return (
    <section aria-label="مركز الاتصال" className="panel grid overflow-hidden min-[900px]:grid-cols-[minmax(0,1fr)_minmax(0,25rem)]">
      <div className="p-6 sm:p-9">
        <h2 className="text-[clamp(1.4rem,2.4vw,1.9rem)] font-semibold">تحتاج موظفاً أو لديك شكوى؟</h2>
        <p className="mt-1 text-soft">يدلّك المساعد على القناة والفرع وأوقات العمل. اسأله مثلاً:</p>
        <ul className="mt-4 flex flex-wrap gap-x-7 gap-y-2">
          {caller.questions.map((q) => <li key={q} className="flex items-center gap-2.5"><Chevron className="h-3 w-2 text-mark" />«{q}»</li>)}
        </ul>
      </div>
      <a href={`tel:${phone}`} className="arrow-panel flex flex-col justify-center gap-1 p-6 min-[900px]:order-first min-[900px]:col-start-2 min-[900px]:row-start-1 sm:p-9">
        <span className="flex items-center gap-2.5 text-[17px] font-medium"><Icon name="headset" className="size-6" /> مركز الاتصال</span>
        <span className="ltr text-[2.75rem] font-semibold leading-tight tabular">{phone}</span>
      </a>
    </section>
  );
}
