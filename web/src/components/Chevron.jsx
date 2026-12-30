// @ts-check
/**
 * GOSI's chevron, and the pattern its site opens every page with: eight small
 * chevrons and the one large arrow they lead to.
 *
 * On a call the pattern is the voice. The small chevrons are the caller: they
 * turn to face the arrow and grow with the microphone. The arrow is the
 * assistant: it turns green and sends echoes of itself towards the words.
 * Levels arrive as CSS variables written every frame by the client's
 * visualiser (`--bar0..4`, `--ai-audio-level`), so sound never re-renders React.
 */

/** The chevron exactly as it stands in GOSI's logo, on a 14 by 21 grid. */
const D = "m14 10.497-9.779 9.578A2.78 2.78 0 0 1 2.147 21H0c0-4.527 4.506-8.478 8.314-10.5C4.506 8.475 0 4.527 0 0h2.147C2.942 0 3.7.335 4.221.925L14 10.503Z";

/** Where each small chevron sits, which way it rests, and in which colour. */
const FIELD = [
  [0, 0, 1, "green"], [1, 0, -1, "lavender"], [2, 0, 1, "green"], [3, 0, -1, "blue"],
  [0, 1, 1, "blue"], [1, 1, -1, "green"], [2, 1, 1, "lavender"], [3, 1, -1, "green"],
];
const COLUMN_X = [0, 89, 188, 278];
const BIG = 12.3;

/** One chevron, pointing left (onwards, in Arabic) unless told otherwise. */
export function Chevron({ className = "h-3 w-2", to = "left" }) {
  return (
    <svg viewBox="0 0 14 21" className={`flex-none ${className}`} aria-hidden>
      <path d={D} fill="currentColor" transform={to === "left" ? "matrix(-1 0 0 1 14 0)" : undefined} />
    </svg>
  );
}

/** @param {{ state?: string, muted?: boolean, className?: string }} props */
export function ChevronField({ state = "idle", muted = false, className = "" }) {
  return (
    <svg viewBox="0 0 545 258" className={`field ${className}`} data-state={state} data-muted={muted || undefined} aria-hidden>
      {FIELD.map(([col, row, dir, tone]) => (
        <g key={`${col}${row}`} transform={`translate(${COLUMN_X[col]} ${row * 140}) scale(5.62)`}>
          <path
            d={D}
            className="field-small"
            style={/** @type {any} */ ({ "--dir": dir, "--tone": `var(--color-${tone})`, "--step": col, "--level": `var(--bar${row ? 3 - col : col}, 0)` })}
          />
        </g>
      ))}
      {[2, 1].map((n) => (
        <g key={n} transform={`translate(${373 + n * 88} 0) scale(${BIG})`}>
          <path d={D} className="field-echo" style={/** @type {any} */ ({ "--n": n })} />
        </g>
      ))}
      <g transform={`translate(373 0) scale(${BIG})`}>
        <path d={D} className="field-big" />
      </g>
    </svg>
  );
}
