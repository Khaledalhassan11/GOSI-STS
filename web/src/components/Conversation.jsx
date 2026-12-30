// @ts-check
/** The call as it is spoken, and the GOSI pages behind the latest answer. */

import { useEffect, useRef } from "react";

import { Chevron } from "./Chevron.jsx";
import { Icon } from "./Icons.jsx";

/** @param {{ messages: import("../lib/useCall.js").Message[], agentName: string }} props */
export function Conversation({ messages, agentName }) {
  const listRef = useRef(/** @type {HTMLOListElement | null} */ (null));
  const words = messages.reduce((n, m) => n + m.text.length, 0);

  // Follow the conversation inside its own box, without moving the page.
  useEffect(() => {
    const list = listRef.current;
    if (list) list.scrollTop = list.scrollHeight;
  }, [messages.length, words]);

  return (
    <section aria-label="نص المكالمة" className="flex min-h-0 flex-col">
      <div className="band"><h2 className="text-xl font-semibold">نص المكالمة</h2></div>
      <ol ref={listRef} className="panel max-h-[60vh] min-h-56 flex-1 overflow-y-auto rounded-t-none px-6 sm:px-9 min-[900px]:max-h-none">
        {!messages.length && <li className="py-14 text-center text-soft">يظهر الكلام هنا فور أن يُقال. المساعد يرحّب بك أولاً.</li>}
        {messages.map((m) => {
          const agent = m.role === "agent";
          return (
            <li key={m.key} className="enter grid grid-cols-[1.5rem_minmax(0,1fr)] gap-x-3 border-b border-line py-4 last:border-0">
              <Chevron to={agent ? "left" : "right"} className={`mt-2 h-4 w-[11px] ${agent ? "text-mark" : "text-blue"}`} />
              <div className={m.partial ? "opacity-75" : ""}>
                <p className="text-[14px] font-semibold text-soft">{agent ? agentName : "المتصل"}</p>
                <p className="text-[16.5px] leading-[1.8]">{m.text}</p>
                {m.interrupted && <p className="text-[13.5px] text-warn">قاطعه المتصل</p>}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

const KIND = { faq: "سؤال شائع", service: "خدمة", law: "نظام", page: "صفحة", term: "مصطلح", contact: "تواصل", branch: "فرع", news: "خبر", live: "محدَّث من الموقع" };

/** @param {{ sources: any[], knowledge: any }} props */
export function Sources({ sources, knowledge }) {
  const n = knowledge?.counts || {};
  return (
    <section aria-label="مصادر الإجابة" className="panel p-5">
      <h2 className="mb-1 text-[17px] font-semibold">من موقع المؤسسة</h2>
      {sources.length ? (
        <ul>
          {sources.map((s) => (
            <li key={s.title + s.url} className="border-b border-line last:border-0">
              <a href={s.url} target="_blank" rel="noreferrer" className="group flex items-center gap-3 py-3">
                <span className="min-w-0 flex-1">
                  <span className="line-clamp-2 text-[15.5px] font-medium leading-relaxed underline decoration-transparent underline-offset-4 transition-colors group-hover:decoration-current">{s.title}</span>
                  <span className="block truncate text-[13.5px] text-soft">{KIND[s.kind] || ""}{s.group ? `، ${s.group}` : ""}</span>
                </span>
                <Icon name="arrow" className="size-[18px] text-mark transition-transform group-hover:-translate-x-1" />
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-[15px] text-soft">
          {knowledge?.total
            ? `تظهر هنا الصفحات التي بُنيت عليها كل إجابة، من ${knowledge.total.toLocaleString("en-US")} مقطعاً منشوراً: ${n.faq || 0} من الأسئلة الشائعة و${n.service || 0} من الخدمات و${n.law || 0} من الأنظمة واللوائح.`
            : "لم تُحمّل قاعدة المعرفة."}
        </p>
      )}
    </section>
  );
}
