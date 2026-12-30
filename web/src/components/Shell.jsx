// @ts-check
/** What every page shares: GOSI's header, and a footer signed by the builder. */

import { useTheme } from "../lib/theme.js";
import { Icon } from "./Icons.jsx";

const BRAND = "/app/brand";
const SUPPORT = "199044";

function ThemeSwitch() {
  const { theme, toggle } = useTheme();
  const dark = theme === "dark";
  return (
    <button type="button" role="switch" aria-checked={dark} aria-label="المظهر الداكن" title={dark ? "المظهر الفاتح" : "المظهر الداكن"} onClick={toggle} className="theme-switch">
      <span data-on={dark || undefined}><Icon name="moon" className="size-[18px]" /></span>
      <span data-on={!dark || undefined}><Icon name="sun" className="size-[18px]" /></span>
    </button>
  );
}

/** @param {{ page: "call" | "dashboard", passcode: boolean, onSettings?: () => void }} props */
export function Header({ page, passcode, onSettings }) {
  const signOut = async () => {
    try { await fetch("/api/logout", { method: "POST" }); } catch { /* go home anyway */ }
    location.href = "/";
  };
  return (
    <header className="site-header">
      <div className="wrap flex h-19 items-center gap-3 sm:gap-9">
        <a href="/" className="flex-none" aria-label="التأمينات الاجتماعية، المساعد الصوتي">
          <img src={`${BRAND}/gosi-logo-light.svg`} alt="" className="for-dark h-12 w-auto sm:h-14" />
          <img src={`${BRAND}/gosi-logo-navy.svg`} alt="" className="for-light h-12 w-auto sm:h-14" />
        </a>
        <nav aria-label="الصفحات" className="flex items-center gap-3 text-[14px] font-semibold sm:gap-8 sm:text-base">
          <a href="/" className="nav-link" aria-current={page === "call" ? "page" : undefined}>المكالمة</a>
          <a href="/dashboard" className="nav-link" aria-current={page === "dashboard" ? "page" : undefined}>
            <span className="sm:hidden">المتابعة</span><span className="hidden sm:inline">لوحة المتابعة</span>
          </a>
        </nav>
        <div className="ms-auto flex items-center gap-0.5 sm:gap-2">
          <a href={`tel:${SUPPORT}`} className="me-3 hidden items-center gap-2 text-[15px] font-medium hover:underline lg:flex">
            <Icon name="headset" className="size-[22px] text-mark" />
            مركز الاتصال <span className="ltr">{SUPPORT}</span>
          </a>
          <ThemeSwitch />
          {onSettings && (
            <button type="button" onClick={onSettings} className="icon-btn" aria-label="إعدادات المكالمة" title="إعدادات المكالمة"><Icon name="settings" /></button>
          )}
          {passcode && (
            <button type="button" onClick={signOut} className="icon-btn" aria-label="تسجيل الخروج" title="تسجيل الخروج"><Icon name="logout" /></button>
          )}
        </div>
      </div>
    </header>
  );
}

export function Footer() {
  return (
    <footer className="site-footer">
      <div className="wrap flex flex-wrap items-center justify-between gap-x-8 gap-y-3 py-5 text-[14px]">
        <p>نموذج تجريبي يجيب من المحتوى المنشور ولا يطّلع على الملفات الشخصية. لا تذكر رقم هويتك.</p>
        <div dir="ltr" className="ltr flex items-center gap-2 text-[13px]">
          <span>Built by</span>
          <span className="nabeh"><img src={`${BRAND}/nabeh-logo.png`} alt="Nabeh" className="h-4 w-auto" /></span>
        </div>
      </div>
    </footer>
  );
}
