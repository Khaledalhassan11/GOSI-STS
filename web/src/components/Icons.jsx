// @ts-check
/** One set of line icons: 24px grid, 1.8 stroke, round ends. */

const PATHS = {
  phone: <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.79 19.79 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.13.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.91.34 1.85.57 2.81.7A2 2 0 0 1 22 16.92z" />,
  mic: <><rect x="9" y="2.5" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3.5" /></>,
  micOff: <><path d="M9 5.5a3 3 0 0 1 6 0V9M15 12.4a3 3 0 0 1-4.6 1.4M19 11a7 7 0 0 1-1.1 3.8M5 11a7 7 0 0 0 10.8 5.9M12 18v3.5M3 3l18 18" /></>,
  settings: <><path d="M4 7h9M19 7h1M4 17h1M11 17h9" /><circle cx="16" cy="7" r="2.6" /><circle cx="8" cy="17" r="2.6" /></>,
  headset: <><path d="M4 14v-2a8 8 0 0 1 16 0v2" /><rect x="3" y="13.5" width="4.5" height="6.5" rx="2" /><rect x="16.5" y="13.5" width="4.5" height="6.5" rx="2" /></>,
  logout: <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9" />,
  sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M18.7 5.3l-1.4 1.4M6.7 17.3l-1.4 1.4" /></>,
  moon: <path d="M20.5 13.6A8.5 8.5 0 1 1 10.4 3.5a6.8 6.8 0 0 0 10.1 10.1z" />,
  clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3.2 2" /></>,
  person: <><circle cx="12" cy="8" r="4" /><path d="M4.5 21a7.5 7.5 0 0 1 15 0" /></>,
  check: <path d="M5 12.5l4.6 4.5L19 7.5" />,
  flag: <path d="M5 21V4M5 4.5h12.5l-2.6 4 2.6 4H5" />,
  question: <path d="M9 9a3 3 0 1 1 4.6 2.5c-1 .7-1.6 1.3-1.6 2.5M12 17.6v.1" />,
  minus: <path d="M6 12h12" />,
  refresh: <path d="M20 11a8 8 0 0 0-14.3-4L3 9.5M3 4.5v5h5M4 13a8 8 0 0 0 14.3 4l2.7-2.5M21 19.5v-5h-5" />,
  close: <path d="M6 6l12 12M18 6L6 18" />,
  arrow: <path d="M20 12H4.5M10.5 6l-6 6 6 6" />,
  back: <path d="M4 12h15.5M13.5 6l6 6-6 6" />,
  play: <path d="M8 5.5v13l10.5-6.5z" />,
};

/** @param {{ name: keyof typeof PATHS, className?: string }} props */
export function Icon({ name, className = "size-5" }) {
  return (
    <svg viewBox="0 0 24 24" className={`flex-none ${className}`} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {PATHS[name]}
    </svg>
  );
}
