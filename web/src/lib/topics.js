// @ts-check
/**
 * The four service families on GOSI's home page, in its colours and with its
 * photographs, each holding the example callers that belong to it
 * (data/gosi/scenarios.json). The drawn-out letters are how GOSI sets these
 * titles; `name` is the plain spelling, for screen readers.
 */
export const TOPICS = [
  { key: "subscribers", tone: "green", photo: "subscriber.webp", name: "خدمات المشتركين والمنشآت", title: "خدمـــات المشتركين والمنشآت", scenarios: ["newlaw", "employer"] },
  { key: "saned", tone: "blue", photo: "saned.webp", name: "ساند وتعويض الأمومة", title: "ساند وتعويض الأمومـــة", scenarios: ["saned", "maternity"] },
  { key: "retirement", tone: "lavender", photo: "retired.webp", name: "خدمات التقاعد", title: "خدمـــات التقاعـــد", scenarios: ["pension", "family"] },
  { key: "hazards", tone: "silver", photo: "worker.webp", name: "الأخطار المهنية", title: "الأخطـــار المهنيـــة", scenarios: ["injury"] },
];

/** The one example caller who wants a person rather than an answer. */
export const SUPPORT_SCENARIO = "contact";

/** The topics with their example callers filled in. @param {any[]} scenarios */
export function fillTopics(scenarios) {
  const byId = new Map(scenarios.map((s) => [s.id, s]));
  return TOPICS.map((t) => ({ ...t, callers: t.scenarios.map((id) => byId.get(id)).filter(Boolean) })).filter((t) => t.callers.length);
}
