// @ts-check
/** Shared formatting for the dashboard. */

/** @param {number} seconds */
export function duration(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  const m = Math.floor(total / 60);
  return m ? `${m} د ${total % 60} ث` : `${total} ث`;
}

/** Gregorian dates and Western digits, as GOSI's own site writes them. @param {string} iso */
export function moment(iso) {
  const d = new Date(iso);
  if (isNaN(d.getTime())) return { date: iso || "", time: "" };
  const locale = "ar-SA-u-ca-gregory-nu-latn";
  return {
    date: d.toLocaleDateString(locale, { year: "numeric", month: "long", day: "numeric" }),
    time: d.toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit" }),
  };
}

/** How an outcome looks: its words, its disc, and its icon, so colour never speaks alone. */
/** @type {Record<string, string>} */
export const TONE_TEXT = { ok: "text-link", warn: "text-warn", bad: "text-bad", muted: "text-soft" };
/** @type {Record<string, string>} */
export const TONE_MARK = { ok: "bg-green text-navy", warn: "bg-[#ffc65c] text-navy", bad: "bg-[#ff9aa6] text-navy", muted: "bg-silver text-navy" };
/** @type {Record<string, any>} */
export const TONE_ICON = { ok: "check", warn: "flag", bad: "question", muted: "minus" };
