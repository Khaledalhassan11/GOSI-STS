// @ts-check
/** The call panel: GOSI's page heading, with its chevron pattern as the voice. */

import { useEffect, useState } from "react";

import { isLive } from "../lib/useCall.js";
import { ChevronField } from "./Chevron.jsx";
import { Icon } from "./Icons.jsx";

/** Who has the floor, in words. The verb agrees with the assistant: ريم تبحث، محمد يبحث. */
function status(state, { agentName, female, muted }) {
  switch (state) {
    case "connecting": return "جارٍ الاتصال";
    case "listening": return muted ? "الميكروفون مكتوم" : "تفضّل بالحديث";
    case "user-speaking": return muted ? "الميكروفون مكتوم" : `${agentName} ${female ? "تستمع" : "يستمع"} إليك`;
    case "processing": return `${agentName} ${female ? "تبحث" : "يبحث"} عن الإجابة`;
    case "ai-speaking": return `${agentName} ${female ? "تتحدث" : "يتحدث"}`;
    default: return "";
  }
}

/** Minutes and seconds since the line opened. */
function CallClock() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const from = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - from) / 1000)), 1000);
    return () => clearInterval(timer);
  }, []);
  return <span className="ltr tabular text-[15px] text-soft">{String(Math.floor(seconds / 60)).padStart(2, "0")}:{String(seconds % 60).padStart(2, "0")}</span>;
}

/**
 * @param {{ call: any, agentName: string, female: boolean, ready: boolean,
 *   onStart: () => void, onVoice: () => void }} props
 */
export function Stage({ call, agentName, female, ready, onStart, onVoice }) {
  const { state, messages, error, muted } = call;
  const live = isLive(state);
  const last = messages[messages.length - 1];
  const restful = !live && state !== "connecting";

  return (
    <section aria-label="المكالمة" className="panel stage">
      <div className="stage-words order-2 min-[900px]:order-1">
        {state === "idle" && (
          <>
            <h1 className="text-[clamp(1.75rem,3.4vw,2.75rem)] font-semibold">اسأل التأمينات الاجتماعية بصوتك</h1>
            <p className="mt-3 max-w-[34rem] text-[17px] text-soft">
              {female ? "تردّ" : "يردّ"} عليك {agentName}، {female ? "المساعدة الافتراضية" : "المساعد الافتراضي"}، من المحتوى المنشور في موقع المؤسسة.
            </p>
          </>
        )}
        {state === "ended" && (
          <>
            <h1 className="text-[clamp(1.75rem,3.4vw,2.75rem)] font-semibold">انتهت المكالمة</h1>
            <p className="mt-3 text-[17px] text-soft">تجد ملخصها وتسجيلها في <a href="/dashboard" className="font-semibold text-ink underline underline-offset-4">لوحة المتابعة</a> خلال لحظات.</p>
          </>
        )}
        {state === "error" && (
          <div role="alert">
            <h1 className="text-[clamp(1.75rem,3.4vw,2.75rem)] font-semibold">تعذّر إجراء المكالمة</h1>
            <p className="ltr mt-3 max-h-28 overflow-y-auto break-words text-start text-[15px] text-bad">{error}</p>
          </div>
        )}

        {restful && (
          <div className="mt-7 flex flex-wrap items-center gap-x-7 gap-y-4">
            <button type="button" onClick={onStart} disabled={!ready} className="btn w-full sm:w-auto">
              <Icon name="phone" /> {state === "idle" ? "ابدأ المكالمة" : state === "ended" ? "مكالمة جديدة" : "حاول مرة أخرى"}
            </button>
            {state !== "error" && (
              <button type="button" onClick={onVoice} className="more"><span>غيّر الصوت</span><Icon name="arrow" className="size-[18px]" /></button>
            )}
          </div>
        )}

        {!restful && (
          <>
            <div className="flex items-center gap-4">
              <p aria-live="polite" className="text-[17px] font-semibold text-link">{status(state, { agentName, female, muted })}</p>
              {live && <CallClock />}
            </div>
            <div className="caption mt-2">
              <p className={last?.role === "caller" ? "text-soft" : ""}>{last?.text || (live ? "" : `${female ? "ستردّ" : "سيردّ"} عليك ${agentName} الآن.`)}</p>
            </div>
            {live && error && (
              <p role="alert" className="mt-3 text-[14px] text-bad">تعذّر تنفيذ الطلب. <span className="ltr">{error}</span></p>
            )}
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button type="button" onClick={() => void call.hangUp()} className="btn-end">
                <Icon name="phone" className="size-5 rotate-[135deg]" /> إنهاء المكالمة
              </button>
              {live && (
                <button type="button" onClick={call.toggleMute} aria-pressed={muted} className={`btn-line min-h-12 ${muted ? "bg-green text-navy" : ""}`}>
                  <Icon name={muted ? "micOff" : "mic"} /> {muted ? "إلغاء الكتم" : "كتم"}
                </button>
              )}
            </div>
          </>
        )}
      </div>

      {/* The pattern itself also starts a call, for a hand that goes to the biggest arrow. */}
      <div className={`order-1 max-[899px]:mx-auto max-[899px]:w-[min(100%,20rem)] min-[900px]:order-2 ${restful && ready ? "cursor-pointer" : ""}`} onClick={restful && ready ? onStart : undefined}>
        <ChevronField state={state} muted={muted} />
      </div>
    </section>
  );
}
