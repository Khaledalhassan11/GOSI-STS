// @ts-check
/** Dark and light, as GOSI's own site offers them. The page's inline script
 *  (index.html) sets the first value before anything is painted. */

import { useCallback, useState } from "react";

const KEY = "gosi.theme";

export function useTheme() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "dark");
  const toggle = useCallback(() => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(KEY, next); } catch { /* private mode */ }
    setTheme(next);
  }, []);
  return { theme, toggle };
}
