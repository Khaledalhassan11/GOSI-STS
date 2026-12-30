// The dashboard's entry point. Named apart from `Dashboard.jsx` on purpose:
// Windows filesystems are case-insensitive, so `dashboard.jsx` beside
// `Dashboard.jsx` is the same file and one silently replaces the other.
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import Dashboard from "./Dashboard.jsx";
import "./index.css";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <Dashboard />
  </StrictMode>,
);
