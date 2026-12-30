import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const here = dirname(fileURLToPath(import.meta.url));
const WORKLET_SRC = resolve(here, "../demo/worklets");

/**
 * Ship the audio worklets beside the bundle.
 *
 * An AudioWorklet is fetched by URL at runtime inside the audio thread, so it
 * can never be part of a bundle. They are copied from `demo/worklets/` rather
 * than duplicated into `public/`, so the realtime client and this app stay on
 * one copy of each file.
 */
function copyWorklets() {
  return {
    name: "copy-audio-worklets",
    apply: "build",
    writeBundle(options) {
      const out = resolve(options.dir ?? resolve(here, "../demo/app"), "worklets");
      mkdirSync(out, { recursive: true });
      for (const file of readdirSync(WORKLET_SRC)) {
        if (file.endsWith(".js")) copyFileSync(resolve(WORKLET_SRC, file), resolve(out, file));
      }
    },
  };
}

export default defineConfig({
  root: here,
  // The FastAPI app serves demo/ as static files, so the built bundle lives
  // at demo/app/ and every asset URL is rooted there.
  base: "/app/",
  plugins: [react(), tailwindcss(), copyWorklets()],
  build: {
    outDir: resolve(here, "../demo/app"),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(here, "index.html"),
        dashboard: resolve(here, "dashboard.html"),
      },
    },
  },
  server: {
    port: 5173,
    // `npm run dev` talks to the Python app for its API and WebSocket, so the
    // UI can be iterated on against a live agent.
    proxy: {
      "/api": "http://127.0.0.1:7860",
      "/v1/realtime": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
});
