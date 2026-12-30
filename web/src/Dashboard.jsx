// @ts-check
/**
 * The review dashboard: what callers asked, what was answered, and what the
 * published content could not answer. The rules live in
 * `demo/dashboard-derive.js`; this file only renders them.
 */

import { useCallback, useEffect, useMemo, useState } from "react";

import { FILTERS, aggregate, derive } from "../../demo/dashboard-derive.js";
import { CallDetail } from "./components/CallDetail.jsx";
import { ChevronField } from "./components/Chevron.jsx";
import { Icon } from "./components/Icons.jsx";
import { Footer, Header } from "./components/Shell.jsx";
import { TONE_ICON, TONE_MARK, TONE_TEXT, duration, moment } from "./lib/format.js";

const REFRESH_MS = 30_000;

/** GOSI sets its own numbers in blocks of its four colours. */
function Figure({ tone, label, value, sub }) {
  return (
    <div className={`tone-${tone} flex flex-col rounded-[20px] px-6 py-5`}>
      <dt className="text-[17px] font-medium">{label}</dt>
      <dd className="order-first text-[clamp(2rem,3.6vw,3.1rem)] font-semibold leading-tight tabular">{value}</dd>
      <dd className="mt-0.5 text-[14px]">{sub}</dd>
    </div>
  );
}

/** One recorded call, set like a contact channel on GOSI's site. */
function CallRow({ row, onOpen }) {
  const { date, time } = moment(row.startedAt);
  return (
    <li>
      <button type="button" onClick={onOpen} className="group grid w-full grid-cols-[3rem_minmax(0,1fr)] items-start gap-x-4 gap-y-3 bg-panel px-5 py-5 text-start transition-colors hover:bg-panel-2 sm:grid-cols-[3.5rem_minmax(0,1fr)_auto] sm:gap-x-5 sm:px-8">
        <span className={`grid size-12 place-items-center rounded-full sm:size-14 ${TONE_MARK[row.tone]}`}><Icon name={TONE_ICON[row.tone]} className="size-6" /></span>
        <span className="min-w-0">
          <span className="block text-[18px] font-semibold leading-relaxed">{row.headline}</span>
          <span className="mt-1 flex flex-wrap items-center gap-x-5 gap-y-1 text-[14.5px] text-soft tabular">
            <span className={`font-semibold ${TONE_TEXT[row.tone]}`}>{row.outcome || "لم تُلخّص"}</span>
            <span className="flex items-center gap-1.5"><Icon name="clock" className="size-[17px] text-mark" />{date}، {time}</span>
            <span>{duration(row.durationS)}</span>
            {row.category && <span>{row.category}</span>}
            {row.needsFollowUp && <span className="font-semibold text-warn">بحاجة متابعة</span>}
          </span>
        </span>
        <span className="more col-start-2 sm:col-start-3 sm:self-center"><span>عرض المكالمة</span><Icon name="arrow" className="size-[18px]" /></span>
      </button>
    </li>
  );
}

/** The call a URL like /dashboard?call=sess_… is pointing at. */
function callFromUrl() {
  return new URLSearchParams(location.search).get("call") || "";
}

export default function Dashboard() {
  const [calls, setCalls] = useState(/** @type {any[]} */ ([]));
  const [dir, setDir] = useState("");
  const [filter, setFilter] = useState("all");
  // Which call is open. Kept in the URL so a call can be linked to a
  // colleague and the browser's back button leaves it.
  const [openId, setOpenId] = useState(callFromUrl);
  const [error, setError] = useState("");
  const [passcode, setPasscode] = useState(false);

  const load = useCallback(async () => {
    try {
      const response = await fetch("/api/dashboard/calls", { cache: "no-store" });
      if (response.status === 401) {
        location.href = "/";
        return;
      }
      const payload = await response.json();
      setCalls(Array.isArray(payload.calls) ? payload.calls : []);
      setDir(payload.dir || "");
      setError("");
    } catch (err) {
      console.warn("[dashboard] load failed:", err);
      setError("تعذر تحميل السجل. تأكد أن الخادم يعمل ثم حدّث الصفحة.");
    }
  }, []);

  useEffect(() => {
    void load();
    fetch("/api/config")
      .then((r) => (r.ok ? r.json() : null))
      .then((config) => setPasscode(Boolean(config?.passcode)))
      .catch(() => {});
  }, [load]);

  // A call that just ended appears on its own. Paused while the tab is
  // hidden, and while a recording is playing so it is never cut off.
  useEffect(() => {
    const timer = setInterval(() => {
      if (document.visibilityState !== "visible") return;
      if ([...document.querySelectorAll("audio")].some((a) => !a.paused)) return;
      void load();
    }, REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  // The browser's back button closes an open call rather than leaving the page.
  useEffect(() => {
    const onPop = () => setOpenId(callFromUrl());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const openCall = useCallback((id) => {
    setOpenId(id);
    history.pushState({ call: id }, "", id ? `?call=${encodeURIComponent(id)}` : location.pathname);
    window.scrollTo({ top: 0 });
  }, []);

  const closeCall = useCallback(() => {
    setOpenId("");
    history.pushState({}, "", location.pathname);
  }, []);

  const rows = useMemo(() => calls.map(derive), [calls]);
  const totals = useMemo(() => aggregate(rows), [rows]);
  const active = FILTERS.find((f) => f.key === filter) ?? FILTERS[0];
  const shown = rows.filter(active.test);
  const openRow = rows.find((r) => r.id === openId) || null;

  return (
    <>
      <Header page="dashboard" passcode={passcode} />
      <main className="wrap flex-1 space-y-5 py-5 pb-14">
        {openRow ? (
          <CallDetail row={openRow} onBack={closeCall} />
        ) : (
          <>
            <section className="panel grid items-center gap-8 overflow-hidden px-6 py-7 sm:px-9 min-[700px]:grid-cols-[minmax(0,1fr)_15rem]">
              <div>
                <h1 className="text-[clamp(1.75rem,3.4vw,2.5rem)] font-semibold">لوحة المتابعة</h1>
                <p className="mt-1 text-[17px] text-soft">ما سأل عنه المتصلون، وما أجيب، وما بقي بلا جواب.</p>
              </div>
              <ChevronField className="max-[699px]:hidden" />
            </section>

            <dl className="grid grid-cols-2 gap-3 sm:gap-5 lg:grid-cols-4">
              <Figure tone="blue" label="مكالمة" value={totals.total} sub="مسجّلة بالكامل" />
              <Figure tone="green" label="تمت الإجابة" value={totals.resolved} sub={totals.summarised ? `${totals.resolvedPct}% من المكالمات الملخّصة` : "لا ملخّصات بعد"} />
              <Figure tone="lavender" label="بحاجة متابعة" value={totals.followUp} sub="إجابة ناقصة أو شكوى" />
              <Figure tone="silver" label="متوسط المدة" value={duration(totals.averageS)} sub="لكل مكالمة" />
            </dl>

            {(totals.categories.length > 0 || totals.unanswered.length > 0) && (
              <div className="grid gap-5 lg:grid-cols-2">
                <section className="panel px-6 py-6 sm:px-9">
                  <h2 className="mb-4 text-xl font-semibold">عمّ يسأل المتصلون</h2>
                  <ul className="space-y-3.5">
                    {totals.categories.map(([name, count]) => (
                      <li key={name}>
                        <span className="flex justify-between gap-3"><span>{name}</span><span className="font-semibold tabular">{count}</span></span>
                        <span aria-hidden className="mt-1.5 block h-2 rounded-full bg-panel-2">
                          <span className="block h-full rounded-full bg-blue" style={{ width: `${(count / totals.categories[0][1]) * 100}%` }} />
                        </span>
                      </li>
                    ))}
                  </ul>
                </section>
                <section className="panel px-6 py-6 sm:px-9">
                  <h2 className="text-xl font-semibold">أسئلة بلا جواب منشور</h2>
                  <p className="mb-3 text-[15px] text-soft">محتوى يمكن للمؤسسة إضافته إلى موقعها.</p>
                  <ul>
                    {totals.unanswered.slice(0, 6).map((u) => (
                      <li key={u.id} className="border-t border-line"><button type="button" onClick={() => openCall(u.id)} className="w-full py-2.5 text-start underline decoration-line underline-offset-4 hover:decoration-current">{u.text}</button></li>
                    ))}
                    {!totals.unanswered.length && <li className="text-soft">لا يوجد حتى الآن.</li>}
                  </ul>
                </section>
              </div>
            )}

            <section aria-labelledby="log-title" className="pt-3">
              <div className="band">
                <h2 id="log-title" className="text-xl font-semibold sm:text-2xl">سجل المكالمات</h2>
                <button type="button" onClick={() => void load()} className="inline-flex min-h-11 items-center gap-2 rounded-lg px-3 font-semibold transition-colors hover:bg-white/20"><Icon name="refresh" className="size-[18px]" /> تحديث</button>
              </div>
              <div className="flex flex-wrap gap-x-7 gap-y-1 bg-panel px-5 py-3 sm:px-9" role="group" aria-label="تصفية المكالمات">
                {FILTERS.map((f) => (
                  <button key={f.key} type="button" onClick={() => setFilter(f.key)} aria-pressed={f.key === filter} className="nav-link min-h-11 text-[15.5px] font-semibold" aria-current={f.key === filter ? "true" : undefined}>
                    {f.label} <span className="tabular font-normal text-soft">{rows.filter(f.test).length}</span>
                  </button>
                ))}
              </div>
              {shown.length > 0 && (
                <ul className="mt-2 space-y-2">{shown.map((row) => <CallRow key={row.id} row={row} onOpen={() => openCall(row.id)} />)}</ul>
              )}
              {!shown.length && (
                <div className="mt-2 bg-panel px-6 py-16 text-center">
                  <p role={error ? "alert" : undefined} className={error ? "text-bad" : "text-soft"}>
                    {error || (rows.length ? "لا توجد مكالمات مطابقة لهذه التصفية." : "لا توجد مكالمات مسجّلة بعد. ابدأ مكالمة وستظهر هنا عند انتهائها.")}
                  </p>
                  {!rows.length && !error && dir && <p className="mt-2 text-[14px] text-soft">مكان الحفظ: <code className="ltr font-sans">{dir}</code></p>}
                </div>
              )}
            </section>
          </>
        )}
      </main>
      <Footer />
    </>
  );
}
