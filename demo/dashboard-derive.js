// @ts-check
/**
 * How a recorded call becomes a row, and rows become the figures at the top.
 * No DOM here, so the rules can be tested in node.
 *
 * A call's sidecar is written by gosi/recording.py: `turns` as spoken, and
 * `summary`, what the model extracted after the call ended.
 *
 * @typedef {{ question: string, answer: string, at?: number, sources?: { title: string, url: string }[] }} Turn
 * @typedef {{ id: string, startedAt: string, durationS: number, agent: string, summarised: boolean,
 *   headline: string, topic: string, category: string, requestType: string, outcome: string,
 *   tone: "ok" | "warn" | "bad" | "muted", resolved: boolean, service: string, unanswered: string,
 *   sentiment: string, nextAction: string, needsFollowUp: boolean, turns: Turn[] }} Row
 */

export const OUTCOME_TONE = /** @type {const} */ ({
  "تمت الإجابة": "ok",
  "إجابة جزئية": "warn",
  "أحيل إلى مركز الاتصال": "warn",
  "المعلومة غير متوفرة": "bad",
  "خارج النطاق": "muted",
  "انتهت دون طلب": "muted",
});
const CLOSED = new Set(["خارج النطاق", "انتهت دون طلب"]);

/** @param {any} call @returns {Row} */
export function derive(call) {
  const s = call.summary && typeof call.summary === "object" ? call.summary : {};
  const text = (/** @type {string} */ key) => String(s[key] || "");
  const turns = Array.isArray(call.turns) ? call.turns : [];
  const summarised = Object.keys(s).length > 0;
  const outcome = Object.hasOwn(OUTCOME_TONE, s.outcome) ? s.outcome : "";
  const resolved = outcome === "تمت الإجابة";
  const asked = turns.find((/** @type {Turn} */ t) => t.question)?.question || "";
  return {
    id: String(call.id || ""),
    startedAt: String(call.started_at || ""),
    durationS: Number(call.duration_s) || 0,
    agent: String(call.agent || ""),
    summarised,
    headline: text("headline") || asked || "مكالمة دون سؤال",
    topic: text("topic"),
    category: text("category"),
    requestType: text("request_type"),
    outcome,
    tone: OUTCOME_TONE[/** @type {keyof typeof OUTCOME_TONE} */ (outcome)] || "muted",
    resolved,
    service: text("service"),
    unanswered: text("unanswered"),
    sentiment: text("sentiment"),
    nextAction: text("next_action"),
    // A complaint always needs a person, however well it was answered.
    needsFollowUp: summarised && !CLOSED.has(outcome) && (!resolved || s.request_type === "شكوى" || s.request_type === "بلاغ"),
    turns,
  };
}

/** @param {Row[]} rows */
export function aggregate(rows) {
  const read = rows.filter((r) => r.summarised);
  const resolved = read.filter((r) => r.resolved).length;
  /** @type {Map<string, number>} */
  const byCategory = new Map();
  for (const r of read) if (r.category) byCategory.set(r.category, (byCategory.get(r.category) || 0) + 1);
  return {
    total: rows.length,
    summarised: read.length,
    resolved,
    resolvedPct: read.length ? Math.round((resolved * 100) / read.length) : 0,
    followUp: rows.filter((r) => r.needsFollowUp).length,
    averageS: rows.length ? rows.reduce((sum, r) => sum + r.durationS, 0) / rows.length : 0,
    categories: [...byCategory].sort((a, b) => b[1] - a[1]).slice(0, 6),
    unanswered: rows.filter((r) => r.unanswered).map((r) => ({ id: r.id, text: r.unanswered })),
  };
}

/** The filter chips, in display order. */
export const FILTERS = [
  { key: "all", label: "الكل", test: (/** @type {Row} */ _r) => true },
  { key: "resolved", label: "تمت الإجابة", test: (/** @type {Row} */ r) => r.resolved },
  { key: "followup", label: "بحاجة متابعة", test: (/** @type {Row} */ r) => r.needsFollowUp },
  { key: "complaints", label: "شكاوى وبلاغات", test: (/** @type {Row} */ r) => r.requestType === "شكوى" || r.requestType === "بلاغ" },
];
