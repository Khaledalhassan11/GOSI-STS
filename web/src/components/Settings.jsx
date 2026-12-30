// @ts-check
/** Call settings: the assistant's voice, the audio devices, and the noise gate.
 *
 *  The voice is not a cosmetic choice: the assistant introduces itself by that
 *  voice's name and speaks in its gender, so voices are listed by name.
 */

import { useEffect, useRef, useState } from "react";

import { Icon } from "./Icons.jsx";

const GATE_OFF = -66;

/** @param {{ label: string, value: string, fallback: string, devices: any[], onChange: (id: string) => void, note?: string }} props */
function DevicePicker({ label, value, fallback, devices, onChange, note }) {
  return (
    <label className="block">
      <span className="font-semibold">{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)} className="select">
        <option value="">الجهاز الافتراضي</option>
        {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `${fallback} ${i + 1}`}</option>)}
      </select>
      {note && <span className="mt-1 block text-[14px] text-soft">{note}</span>}
    </label>
  );
}

/**
 * @param {{ open: boolean, onClose: () => void, settings: any,
 *   onChange: (patch: any) => void, live: boolean,
 *   voices: { id: string, name: string, gender: string }[] }} props
 */
export function SettingsDialog({ open, onClose, settings, onChange, live, voices }) {
  const ref = useRef(/** @type {HTMLDialogElement | null} */ (null));
  const [devices, setDevices] = useState({ inputs: [], outputs: [] });

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  // Device labels only exist once the mic has been granted at least once.
  useEffect(() => {
    if (!open) return;
    navigator.mediaDevices
      ?.enumerateDevices?.()
      .then((all) =>
        setDevices({
          inputs: all.filter((d) => d.kind === "audioinput"),
          outputs: all.filter((d) => d.kind === "audiooutput"),
        }),
      )
      .catch(() => {});
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(event) => { if (event.target === ref.current) onClose(); }}
      aria-labelledby="settings-title"
      className="panel m-auto max-h-[92dvh] w-[min(38rem,94vw)] overflow-y-auto p-0 text-ink backdrop:bg-midnight/70"
    >
      <div className="band sticky top-0 z-10 flex-nowrap">
        <h2 id="settings-title" className="text-xl font-semibold">إعدادات المكالمة</h2>
        <button type="button" onClick={onClose} className="-me-3 grid size-11 place-items-center rounded-full transition-colors hover:bg-white/20" aria-label="إغلاق"><Icon name="close" /></button>
      </div>

      <div className="space-y-7 px-6 py-6 sm:px-9">
        <fieldset>
          <legend className="font-semibold">صوت المساعد</legend>
          <p className="mb-3 text-[14px] text-soft">يعرّف المساعد بنفسه باسم الصوت الذي تختاره.</p>
          {[["f", "أصوات نسائية"], ["m", "أصوات رجالية"]].map(([gender, title]) => (
            <div key={gender} className="mb-3">
              <p className="mb-1.5 text-[14px] text-soft">{title}</p>
              <div className="flex flex-wrap gap-2">
                {voices.filter((v) => v.gender === gender).map((voice) => {
                  const active = settings.voice === voice.id;
                  return (
                    <button
                      key={voice.id}
                      type="button"
                      onClick={() => onChange({ voice: voice.id })}
                      aria-pressed={active}
                      className={`min-h-11 rounded-lg px-4 text-[15px] font-semibold transition-colors ${active ? "bg-green text-navy" : "bg-panel-2 hover:bg-line"}`}
                    >
                      {voice.name}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </fieldset>

        <DevicePicker label="الميكروفون" fallback="ميكروفون" value={settings.micId} devices={devices.inputs} onChange={(micId) => onChange({ micId })} note="يُطبَّق على المكالمة القادمة." />
        <DevicePicker label="السماعات" fallback="سماعة" value={settings.speakerId} devices={devices.outputs} onChange={(speakerId) => onChange({ speakerId })} />

        <label className="block">
          <span className="flex items-baseline justify-between">
            <span className="font-semibold">بوابة الضوضاء</span>
            <span className="ltr tabular text-[14px] text-soft">{settings.gateDb <= GATE_OFF ? "معطّلة" : `${settings.gateDb} dB`}</span>
          </span>
          <input
            type="range"
            min={GATE_OFF}
            max={-3}
            step={1}
            value={settings.gateDb}
            onChange={(event) => onChange({ gateDb: Number(event.target.value) })}
            className="mt-3 w-full accent-green"
          />
          <span className="mt-1 block text-[14px] text-soft">تكتم الميكروفون تحت هذا المستوى حتى لا تُرسل ضوضاء الغرفة. اسحب إلى أقصى اليمين لتعطيلها.</span>
        </label>
      </div>

      <div className="sticky bottom-0 flex items-center justify-between gap-4 border-t border-line bg-panel px-6 py-4 sm:px-9">
        <p className="text-[14px] text-soft">{live ? "الصوت والسماعات تُطبَّق فوراً." : "تُطبَّق عند بدء المكالمة."}</p>
        <button type="button" onClick={onClose} className="btn">تم</button>
      </div>
    </dialog>
  );
}
