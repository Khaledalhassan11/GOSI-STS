"""
Tiny server for the speech-to-speech demo.

The demo used to ship as a `sdk: static` Space, but the web-search tool needs a
search key the browser must NOT see. A static Space has no runtime process, so it
can't hold a secret the front-end uses. This server fixes that: it serves the
unchanged front-end AND exposes a same-origin `/api/search` proxy that holds the
Serper key server-side (see docs/adr/0001).

Everything lives in one container; the speech-to-speech backend stays a separate,
load-balanced service the browser talks to over WebSocket as before. The load
balancer's address is a secret too (like the Serper key): the browser never sees
it. `/api/session` proxies the session handshake server-side so only the
per-session compute URL the LB hands back (which the browser must dial) is exposed.

On the deployed Space the server also meters conversation time by HF login tier
(anonymous / signed-in / PRO) — see `limiter.py` and `auth.py`. That whole feature
is off unless BOTH `LOAD_BALANCER_URL` and `SPACE_ID` are set, so it runs only on
the live Space, never locally (even with the LB exported for testing).

`SPEECH_TO_SPEECH_URL` overrides everything: when set, the LB logic above is
disabled entirely (no session proxy, no queue, no metering, no sign-in) and the
browser connects directly to that URL, shown read-only in Settings.

Endpoints:
  GET  /api/config           -> { search, lb, allowDirect, s2sUrl, rtc, iceServers, auth }
  GET  /api/me               -> login + tier + remaining budget (LB mode only)
  POST /api/search           -> { results, answer }  Google via Serper.dev
  POST /api/calls            -> proxies the WebRTC SDP offer to <s2s>/v1/realtime/calls
  POST /api/session          -> proxies <LB>/session: a grant, or a queue ticket
  GET  /api/queue/{id}       -> proxies <LB>/queue/{id}: position, or a grant on claim
  DELETE /api/queue/{id}     -> leave the queue (explicit "Leave queue" button)
  POST /api/queue/end        -> leave the queue (sendBeacon on teardown)
  POST /api/session/heartbeat-> extend the reservation; { expired }
  POST /api/session/end      -> reconcile + refund (sendBeacon on teardown)
  /*                         -> static files (index.html, main.js, ...)

When every compute slot is busy the load balancer hands back a queue ticket
instead of a grant; the browser polls /api/queue/{id} until it reaches the front
and a slot frees. Waiting reserves nothing — the daily budget is only reserved at
the moment a slot is actually claimed (a grant), never while queued.
"""

import asyncio
import json
import logging
import os
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import hashlib
import hmac
import time

import websockets
from pathlib import Path

import auth
import httpx
import limiter
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logger = logging.getLogger("s2s.search")

SERPER_KEY = os.environ.get("SERPER_API_KEY", "").strip()
# Speech-to-speech load balancer URL. When set, the browser POSTs /api/session
# (which proxies <lb>/session here, server-side) and connects to the URL the LB
# returns (the original flow). The LB address itself is never sent to the browser.
# When empty, the user may instead set a direct s2s server URL in Settings and the
# browser connects to it straight (no load balancer).
LOAD_BALANCER_URL = os.environ.get("LOAD_BALANCER_URL", "").strip()
# Direct s2s server URL pinned by the deploy. Takes priority over the load
# balancer: when set, ALL LB logic is disabled (no /api/session proxy, no queue,
# no limiter, no sign-in) and the browser connects to this URL directly. Unlike
# the LB address it is NOT a secret — /api/config sends it to the client, which
# shows it read-only in Settings.
SPEECH_TO_SPEECH_URL = os.environ.get("SPEECH_TO_SPEECH_URL", "").strip()
if SPEECH_TO_SPEECH_URL:
    LOAD_BALANCER_URL = ""
# Internal address of the s2s server when it runs beside us in the same
# container (single-service deploys: Render, Fly, a plain `docker run`). The
# browser cannot reach 127.0.0.1, so SPEECH_TO_SPEECH_URL still advertises this
# app's own public origin and the /v1/realtime route below proxies the socket
# the last hop. Empty for the split deploys, where the browser dials s2s direct.
S2S_UPSTREAM = os.environ.get("S2S_UPSTREAM", "").strip().rstrip("/")
# WebRTC needs a /v1/realtime/calls endpoint on the s2s server. The upstream
# speech-to-speech server has one; the GOSI backend does not, so the transport
# is off unless S2S_WEBRTC=1 points this app at a server that has it.
WEBRTC_ENABLED = os.environ.get("S2S_WEBRTC", "0").strip().lower() not in {"0", "false", "no", ""}
# HF injects SPACE_ID ("owner/space") into every Space runtime; it's absent
# locally and on a plain `docker run`. We meter conversation time ONLY on the
# deployed Space — i.e. when BOTH the LB is configured AND we're on a Space.
# Off-Space (local dev, even with the LB exported) the app still proxies the LB,
# but nothing is metered: no budget, no reservations, no sign-in gating.
SPACE_ID = os.environ.get("SPACE_ID", "").strip()
LIMITER_ENABLED = bool(LOAD_BALANCER_URL) and bool(SPACE_ID)


def _parse_ice_servers(raw: str) -> list:
    """ICE servers for the browser's RTCPeerConnection, from RTC_ICE_SERVERS.

    Accepts a JSON list of RTCIceServer dicts (same format as the s2s
    server's SPEECH_TO_SPEECH_ICE_SERVERS, e.g.
    ``[{"urls": "turn:t.example.com", "username": "u", "credential": "c"}]``),
    a single such dict, or a plain comma-separated list of STUN/TURN URLs.
    Empty when unset — host candidates only, which is fine for local use."""
    raw = raw.strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except ValueError:
        pass
    return [{"urls": u.strip()} for u in raw.split(",") if u.strip()]


RTC_ICE_SERVERS = _parse_ice_servers(os.environ.get("RTC_ICE_SERVERS", ""))
# What is actually said is the scripted opening (gosi/config.py OPENING). This
# only has to prompt the session to speak first.
DEFAULT_STARTUP_GREETING = "ابدأ المكالمة بالافتتاحية المعتمدة."
# Exposed to the browser through /api/config. Set an empty value to disable the
# automatic greeting without changing the client bundle.
STARTUP_GREETING = os.environ.get("STARTUP_GREETING", DEFAULT_STARTUP_GREETING).strip()


def _webrtc_calls_url(s2s_url: str) -> str:
    """Derive the WebRTC handshake URL from the pinned realtime URL.

    ``ws://host:port/v1/realtime`` -> ``http://host:port/v1/realtime/calls``
    (ws->http, wss->https; a bare host gets the default /v1/realtime path,
    mirroring the client's buildDirectWsUrl normalisation)."""
    s = s2s_url.strip()
    if not s.startswith(("ws://", "wss://", "http://", "https://")):
        s = "http://" + s
    parts = urlsplit(s)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    path = parts.path if parts.path not in ("", "/") else "/v1/realtime"
    return urlunsplit((scheme, parts.netloc, path.rstrip("/") + "/calls", parts.query, ""))


SERPER_URL = "https://google.serper.dev/search"
# Cap results so the tool output stays small enough to feed back to the model.
MAX_RESULTS = 5
HERE = os.path.dirname(os.path.abspath(__file__))
LB_USER_AGENT = "speech-to-speech-demo"

app = FastAPI(title="gosi-voice-demo")

# Wire HF OAuth before the app serves (no-op unless the OAuth env is present).
# Sign-in only matters when we're metering (prod Space), so gate it on that.
AUTH_ENABLED = LIMITER_ENABLED and auth.attach(app)


@app.on_event("startup")
async def _startup():
    """Stand up the usage DB and a periodic sweeper — metered (prod Space) only."""
    if not LIMITER_ENABLED:
        return
    limiter.init()
    asyncio.create_task(_sweeper())


async def _sweeper():
    while True:
        await asyncio.sleep(limiter.REAP_AFTER_SEC)
        try:
            await asyncio.to_thread(limiter.sweep)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("usage sweep failed: %r", exc)


class SearchRequest(BaseModel):
    query: str
    # Optional user-supplied key (fallback when the deploy has no server key).
    # Used for this request only; never stored.
    key: str | None = None


# Served in place of any page when the cookie is missing. Inline rather than a
# file under demo/, because the static mount sits behind the gate and could not
# serve its own login form.
LOGIN_PAGE = """<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>المساعد الصوتي · التأمينات الاجتماعية</title>
<script>
  try { var t = localStorage.getItem("gosi.theme"); } catch (e) {}
  document.documentElement.dataset.theme = t || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
</script>
<style>
  @font-face { font-family:"Plex Arabic"; font-weight:400; src:url("/app/fonts/plex-arabic-arabic-400.woff2") format("woff2"); }
  @font-face { font-family:"Plex Arabic"; font-weight:600; src:url("/app/fonts/plex-arabic-arabic-600.woff2") format("woff2"); }
  :root { color-scheme:dark; --canvas:#00122d; --panel:#14253f; --ink:#fff; --soft:#c3cddb; --edge:#7d8ca3; --bad:#ff9aa6; }
  :root[data-theme=light] { color-scheme:light; --canvas:#fff; --panel:#f3f4f5; --ink:#00004e; --soft:#45476f; --edge:#7a7ca0; --bad:#b81d33; }
  * { box-sizing:border-box; }
  body { margin:0; min-height:100dvh; display:grid; place-items:center; padding:16px; color:var(--ink);
         font:400 16px/1.7 "Plex Arabic","Segoe UI",system-ui,sans-serif; background:var(--canvas); }
  :root[data-theme=dark] body { background:radial-gradient(60rem 46rem at -8% 88%,rgb(0 191 0/.3),transparent 70%),
         radial-gradient(56rem 44rem at 106% 62%,rgb(0 100 255/.28),transparent 70%),#00122d; }
  main { width:min(100%,60rem); display:grid; grid-template-columns:minmax(0,1fr) minmax(0,26rem); gap:4rem;
         align-items:center; padding:3rem 3.25rem 3rem 2.25rem; border-radius:20px; background:var(--panel); }
  .logo { height:84px; display:block; margin-bottom:1.75rem; }
  .light, [data-theme=light] .dark { display:none; } [data-theme=light] .light { display:block; }
  h1 { margin:0; font-size:2rem; line-height:1.4; font-weight:600; }
  p { margin:.4rem 0 1.75rem; color:var(--soft); }
  label { display:block; margin-bottom:.4rem; font-weight:600; }
  input { width:100%; height:3rem; padding:0 .9rem; border-radius:8px; font:inherit; font-size:18px;
          border:1px solid var(--edge); background:var(--canvas); color:var(--ink); }
  button { width:100%; height:3rem; margin-top:1rem; border:0; border-radius:8px; background:#00bf00; color:#00004e;
           font:inherit; font-size:18px; font-weight:600; cursor:pointer; }
  button:hover { background:#3c3; }
  :focus-visible { outline:3px solid #4d94ff; outline-offset:2px; }
  .err { margin-top:1rem; color:var(--bad); font-weight:600; }
  [hidden] { display:none !important; }
  @media (max-width:760px) { main { grid-template-columns:1fr; gap:2rem; padding:1.75rem 1.5rem; } main > svg { width:11rem; order:2; } }
</style></head><body>
<main>
  <form id="f" autocomplete="on">
    <img class="logo dark" src="/app/brand/gosi-logo-light.svg" alt="التأمينات الاجتماعية">
    <img class="logo light" src="/app/brand/gosi-logo-navy.svg" alt="التأمينات الاجتماعية">
    <h1>المساعد الصوتي</h1>
    <p>هذه الخدمة محمية. أدخل رمز الدخول للمتابعة.</p>
    <label for="p">رمز الدخول</label>
    <input id="p" name="passcode" type="password" autocomplete="current-password" required autofocus dir="ltr">
    <button type="submit">دخول</button>
    <div class="err" id="e" role="alert" hidden></div>
  </form>
  <svg viewBox="0 0 545 258" aria-hidden="true"><defs><path id="c" d="m14 10.497-9.779 9.578A2.78 2.78 0 0 1 2.147 21H0c0-4.527 4.506-8.478 8.314-10.5C4.506 8.475 0 4.527 0 0h2.147C2.942 0 3.7.335 4.221.925L14 10.503Z"/></defs><use href="#c" fill="#00bf00" transform="translate(0 0) scale(5.62 5.62)"/><use href="#c" fill="#a37dfc" transform="translate(167.7 0) scale(-5.62 5.62)"/><use href="#c" fill="#00bf00" transform="translate(188 0) scale(5.62 5.62)"/><use href="#c" fill="#0064ff" transform="translate(356.7 0) scale(-5.62 5.62)"/><use href="#c" fill="#0064ff" transform="translate(0 140) scale(5.62 5.62)"/><use href="#c" fill="#00bf00" transform="translate(167.7 140) scale(-5.62 5.62)"/><use href="#c" fill="#a37dfc" transform="translate(188 140) scale(5.62 5.62)"/><use href="#c" fill="#00bf00" transform="translate(356.7 140) scale(-5.62 5.62)"/><use href="#c" fill="#0064ff" transform="translate(373 0) scale(12.3)"/></svg>
</main>
<script>
  const f=document.getElementById("f"), e=document.getElementById("e");
  f.addEventListener("submit", async (ev) => {
    ev.preventDefault(); e.hidden = true;
    try {
      const r = await fetch("/api/login", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({passcode: document.getElementById("p").value}),
      });
      if (r.ok) { location.reload(); return; }
      e.textContent = r.status === 401 ? "رمز الدخول غير صحيح." : "تعذّر الدخول. حاول مرة أخرى."; e.hidden = false;
    } catch { e.textContent = "تعذّر الاتصال بالخادم."; e.hidden = false; }
  });
</script></body></html>"""


async def _form_body(request: Request) -> dict:
    """Parse an application/x-www-form-urlencoded body.

    Not request.form(): Starlette asserts on python-multipart for any form
    parsing, and pulling in a dependency to read a flat urlencoded body — which
    is all Twilio ever sends — is not worth it.
    """
    raw = (await request.body()).decode("utf-8", "replace")
    return dict(parse_qsl(raw, keep_blank_values=True))


# ── Passcode gate ────────────────────────────────────────────────────────
# One shared passcode in front of the whole app: the conversation UI, the
# recordings dashboard and the realtime socket. Unset means no gate, so local
# development and the existing HF deploys are unaffected.
#
# The cookie carries its own expiry and an HMAC over it, keyed by the passcode.
# That keeps sessions stateless (nothing to store, and rotating the passcode
# invalidates every outstanding cookie) without inventing a second secret.
APP_PASSCODE = os.environ.get("APP_PASSCODE", "").strip()
SESSION_COOKIE = "gosi_session"
SESSION_TTL_S = int(os.environ.get("APP_SESSION_TTL_S", "43200"))  # 12h


def _sign(expiry: str) -> str:
    return hmac.new(APP_PASSCODE.encode(), expiry.encode(), hashlib.sha256).hexdigest()


def _issue_token() -> str:
    expiry = str(int(time.time()) + SESSION_TTL_S)
    return f"{expiry}.{_sign(expiry)}"


def _token_valid(token: str) -> bool:
    if not APP_PASSCODE or not token or "." not in token:
        return False
    expiry, _, signature = token.rpartition(".")
    # compare_digest: the comparison must not leak how much of the signature
    # matched, or the cookie becomes forgeable a byte at a time.
    if not hmac.compare_digest(signature, _sign(expiry)):
        return False
    try:
        return int(expiry) > time.time()
    except ValueError:
        return False


def authorised(request: Request) -> bool:
    return not APP_PASSCODE or _token_valid(request.cookies.get(SESSION_COOKIE, ""))


# Reachable without a cookie, or there is no way to get one.
# /healthz is open because the platform's health check cannot log in: gated,
# every probe answers 401 and the deploy is marked unhealthy forever. It
# reveals only whether this container is serving.
_OPEN_PATHS = {"/login", "/api/login", "/favicon.ico", "/healthz",
               # The four files the login page itself draws on, by exact name.
               "/app/brand/gosi-logo-light.svg", "/app/brand/gosi-logo-navy.svg",
               "/app/fonts/plex-arabic-arabic-400.woff2", "/app/fonts/plex-arabic-arabic-600.woff2"}


@app.middleware("http")
async def passcode_gate(request: Request, call_next):
    if not APP_PASSCODE or request.url.path in _OPEN_PATHS or authorised(request):
        return await call_next(request)
    # An API caller wants a status it can act on; a browser wants the form.
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": "passcode required"}, status_code=401)
    return HTMLResponse(LOGIN_PAGE, status_code=401)


@app.get("/healthz")
async def healthz():
    """Whether this container is ready to take a call.

    The web app alone is not enough: it serves the page and proxies the
    socket, but a call needs the agent behind it. In a single-container
    deploy S2S_UPSTREAM names that agent, so it is probed too and a 503 here
    keeps a half-started container out of the load balancer. Left open to
    unauthenticated callers on purpose — see _OPEN_PATHS.
    """
    built = os.path.isfile(os.path.join(APP_DIR, "index.html"))
    body = {"status": "ok", "ui": "built" if built else "missing"}
    if not built:
        return JSONResponse({**body, "status": "degraded"}, status_code=503)

    if S2S_UPSTREAM:
        try:
            async with httpx.AsyncClient(timeout=3.0) as http:
                upstream = await http.get(f"{_backend_http_origin()}/health")
            body["agent"] = upstream.json() if upstream.status_code == 200 else "error"
            if upstream.status_code != 200:
                return JSONResponse({**body, "status": "degraded"}, status_code=503)
        except httpx.RequestError as exc:
            logger.warning("health check: the agent is unreachable (%r)", exc)
            return JSONResponse({**body, "status": "degraded", "agent": "unreachable"}, status_code=503)
    return JSONResponse(body)


@app.post("/api/login")
async def login(request: Request):
    """Exchange the passcode for a session cookie."""
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001 - a form post or empty body is just a miss
        body = await _form_body(request)
    supplied = str(body.get("passcode", ""))
    if not APP_PASSCODE:
        return JSONResponse({"ok": True, "note": "no passcode configured"})
    if not hmac.compare_digest(supplied, APP_PASSCODE):
        # Deliberately vague, and no hint about length or prefix.
        return JSONResponse({"error": "Incorrect passcode."}, status_code=401)
    response = JSONResponse({"ok": True})
    response.set_cookie(
        SESSION_COOKIE,
        _issue_token(),
        max_age=SESSION_TTL_S,
        httponly=True,      # not readable from JS, so XSS cannot lift it
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    return response


@app.post("/api/logout")
async def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


def _backend_http_origin() -> str:
    """Where the GOSI backend answers HTTP.

    In the single-container deploy S2S_UPSTREAM names it directly. Locally the
    browser dials the backend itself, so the origin is derived from the pinned
    realtime URL (ws://localhost:8765/v1/realtime -> http://localhost:8765).
    """
    if S2S_UPSTREAM:
        return S2S_UPSTREAM if "://" in S2S_UPSTREAM else "http://" + S2S_UPSTREAM
    if not SPEECH_TO_SPEECH_URL:
        return ""
    raw = SPEECH_TO_SPEECH_URL.strip()
    if not raw.startswith(("ws://", "wss://", "http://", "https://")):
        raw = "http://" + raw
    parts = urlsplit(raw)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc, "", "", ""))


@app.get("/api/service")
async def api_service():
    """Example questions, voices and knowledge counts, read from the backend.

    Proxied rather than fetched by the browser directly: the backend has no
    CORS middleware, and in the container deploy it is not reachable from
    outside at all."""
    origin = _backend_http_origin()
    if not origin:
        raise HTTPException(status_code=503, detail="No voice backend configured (SPEECH_TO_SPEECH_URL).")
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            resp = await http.get(f"{origin}/service")
    except httpx.RequestError as exc:
        logger.warning("voice backend unreachable for /service at %s: %r", origin, exc)
        raise HTTPException(status_code=503, detail="Voice backend unreachable.")
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Backend /service failed ({resp.status_code}).")
    return JSONResponse(resp.json())


def _client_s2s_url(request: Request) -> str:
    """The realtime URL to hand the browser.

    When we proxy the socket ourselves, derive it from the origin the page was
    actually served on rather than the pinned env value. Those differ whenever
    the app is reached by any other hostname — a custom domain, a preview URL —
    and the mismatch makes the WebSocket cross-site, so the SameSite=Lax
    session cookie is withheld and the handshake is refused. Same origin as the
    page means the cookie always travels with it.

    Without a proxy the browser really does dial another host, so the pinned
    value stands.
    """
    if not S2S_UPSTREAM:
        return SPEECH_TO_SPEECH_URL
    # Render terminates TLS upstream, so the socket's own scheme is http;
    # X-Forwarded-Proto is what says whether the browser is on https.
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    scheme = forwarded or request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{'wss' if scheme == 'https' else 'ws'}://{host}/v1/realtime"


@app.get("/api/config")
async def config(request: Request):
    """Client bootstrap: whether web search is available, whether the deploy runs
    behind a load balancer (so the browser uses the /api/session proxy + limiter),
    whether HF sign-in is available, and whether the user may instead set a direct
    s2s server URL. The LB address itself is intentionally NOT included."""
    return {
        "search": bool(SERPER_KEY),
        "lb": bool(LOAD_BALANCER_URL),
        "allowDirect": not LOAD_BALANCER_URL,
        # Deploy-pinned direct s2s URL (empty when unset). Not a secret: the
        # browser dials it itself, and Settings shows it locked.
        "s2sUrl": _client_s2s_url(request),
        # WebRTC transport availability: the /api/calls proxy only forwards to
        # the env-pinned URL (never a client-supplied one), so the toggle is
        # offered exactly when that URL exists.
        "rtc": bool(SPEECH_TO_SPEECH_URL) and WEBRTC_ENABLED,
        "iceServers": RTC_ICE_SERVERS,
        "startupGreeting": STARTUP_GREETING,
        "auth": AUTH_ENABLED,
        # Whether a passcode gate is in front of this deploy, so the client
        # knows whether a logout control means anything.
        "passcode": bool(APP_PASSCODE),
    }


@app.get("/api/me")
async def me(request: Request):
    """Login state, tier, and remaining daily budget. Only meaningful in LB mode;
    sets the anonymous tracking cookie when first seen."""
    if not LIMITER_ENABLED:
        return {"enabled": False}
    view = auth.user_view(request)
    tier, keys, set_cookie = auth.resolve_identity(request)
    unlimited = limiter.budget_for(tier) is None
    rem = None if unlimited else await asyncio.to_thread(limiter.remaining, keys, tier)
    out = {
        "enabled": True,
        "auth": AUTH_ENABLED,
        **view,
        "remainingSec": rem,
        "limitSec": limiter.budget_for(tier),
        "loginUrl": auth.OAUTH_LOGIN_PATH if AUTH_ENABLED else None,
        "logoutUrl": auth.OAUTH_LOGOUT_PATH if AUTH_ENABLED else None,
    }
    resp = JSONResponse(out)
    if set_cookie:
        auth.set_anon_cookie(resp, set_cookie)
    return resp


@app.post("/api/search")
async def search(req: SearchRequest):
    """Proxy a Google search via Serper.dev. The key stays on the server unless
    the user brought their own (then theirs is used for this request only)."""
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query.")

    key = (req.key or "").strip() or SERPER_KEY
    if not key:
        # No server key and the user didn't supply one — search is unavailable.
        raise HTTPException(status_code=503, detail="Search is not configured.")

    headers = {"X-API-KEY": key, "Content-Type": "application/json"}
    payload = {"q": query, "num": MAX_RESULTS}
    try:
        async with httpx.AsyncClient(timeout=12.0) as http:
            resp = await http.post(SERPER_URL, headers=headers, json=payload)
    except httpx.RequestError as exc:
        logger.warning("Serper unreachable: %r", exc)
        raise HTTPException(status_code=502, detail="Search provider unreachable.")

    if resp.status_code != 200:
        # Serper's error body carries the real reason (e.g. "Not enough
        # credits") and contains no key, so it's safe to log and relay.
        body = resp.text[:300]
        logger.warning("Serper error %s: %s", resp.status_code, body)
        msg = None
        try:
            msg = resp.json().get("message")
        except Exception:
            pass
        detail = f"Search provider error ({resp.status_code})"
        if msg:
            detail += f": {msg}"
        raise HTTPException(status_code=502, detail=detail)

    data = resp.json()
    results = []
    for item in (data.get("organic") or [])[:MAX_RESULTS]:
        results.append(
            {
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("link", ""),
            }
        )

    # A direct answer when Google has one — saves the model a hop.
    box = data.get("answerBox") or {}
    answer = box.get("answer") or box.get("snippet") or None
    if not answer:
        kg = data.get("knowledgeGraph") or {}
        answer = kg.get("description") or None

    return JSONResponse({"query": query, "answer": answer, "results": results})


@app.post("/api/calls")
async def calls(request: Request):
    """Proxy the WebRTC SDP handshake to the pinned s2s server.

    The browser can't POST /v1/realtime/calls cross-origin (the s2s server has
    no CORS middleware, and an application/sdp POST is preflighted), so it
    posts the offer here and we forward it server-side. Only the signaling hop
    goes through this proxy — the negotiated audio/data-channel media flows
    directly between the browser and the s2s server.

    Deliberately forwards ONLY to SPEECH_TO_SPEECH_URL: honouring a
    client-supplied target would make this an open proxy (SSRF). No env pin,
    no WebRTC — the client keeps such setups on the WebSocket transport."""
    if not SPEECH_TO_SPEECH_URL:
        raise HTTPException(status_code=404, detail="Not found.")

    offer = await request.body()
    # S2S_UPSTREAM keeps the signaling hop inside the container; without it the
    # pinned public URL would route back through the edge to reach ourselves.
    url = _webrtc_calls_url(S2S_UPSTREAM or SPEECH_TO_SPEECH_URL)
    try:
        # Generous timeout: the s2s server waits for its own ICE gathering
        # (up to ~5 s) before returning the answer.
        async with httpx.AsyncClient(timeout=15.0) as http:
            resp = await http.post(url, headers={"Content-Type": "application/sdp"}, content=offer)
    except httpx.RequestError as exc:
        logger.warning("s2s calls endpoint unreachable: %r", exc)
        raise HTTPException(status_code=502, detail="Speech service unreachable.")

    # Relay the answer (or the error body) as-is; keep the Location header the
    # s2s server sets on success (the call id, per the OpenAI GA contract).
    headers = {}
    if "location" in resp.headers:
        headers["Location"] = resp.headers["location"]
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/sdp"),
        headers=headers,
    )


@app.post("/api/session")
async def session(request: Request):
    """Proxy the session handshake to the load balancer, keeping its URL secret,
    and meter conversation time by tier.

    The browser POSTs here (same-origin); we resolve the caller's tier, refuse if
    today's budget is already spent (402), otherwise POST <LOAD_BALANCER_URL>/session
    and relay the JSON back. The LB body carries a per-session `connect_url`
    (compute host + short-lived token) the browser must dial directly — that one
    URL is unavoidably exposed, but the stable load-balancer address is not. On a
    successful grant we reserve the first time chunk against the day's budget."""
    if not LOAD_BALANCER_URL:
        # No LB configured — this deploy is direct-mode only; the browser should
        # never call this. 404 so it's indistinguishable from a missing route.
        raise HTTPException(status_code=404, detail="Not found.")

    login_reason = auth.oauth_login_required_reason(request)
    if login_reason:
        return _login_required_response(login_reason)

    tier, keys, set_cookie = auth.resolve_identity(request)
    # Metering runs only on the deployed Space; off-Space the LB still proxies but
    # nothing is tracked. Within metering, unlimited tiers (pro, org) aren't either.
    tracked = LIMITER_ENABLED and limiter.budget_for(tier) is not None

    # Refuse before troubling the LB if the day's budget is already gone. Done
    # here (at enqueue) so we never put a user who can't talk into the queue.
    if tracked:
        rem = await asyncio.to_thread(limiter.remaining, keys, tier)
        if rem is not None and rem <= 0:
            resp = JSONResponse(
                {"tier": tier, "reason": "limit", "remainingSec": 0}, status_code=402
            )
            if set_cookie:
                auth.set_anon_cookie(resp, set_cookie)
            return resp

    url = f"{LOAD_BALANCER_URL.rstrip('/')}/session"
    try:
        async with httpx.AsyncClient(timeout=15.0) as http:
            lb = await http.post(
                url,
                headers=_load_balancer_headers(request),
                content="{}",
            )
    except httpx.RequestError as exc:
        logger.warning("Load balancer unreachable: %r", exc)
        raise HTTPException(status_code=502, detail="Speech service unreachable.")

    # The queue is full: the LB replies 503 {state:"at_capacity"}. Relay it as-is
    # so the client shows a soft "try again shortly", not a hard error.
    if lb.status_code == 503:
        body = _safe_json(lb)
        if body.get("state") == "at_capacity":
            resp = JSONResponse({"state": "at_capacity"}, status_code=503)
            if set_cookie:
                auth.set_anon_cookie(resp, set_cookie)
            return resp

    if lb.status_code == 401:
        body = _safe_json(lb)
        reason = body.get("reason", "login_required")
        if reason == "token_invalid":
            session = getattr(request, "scope", {}).get("session")
            if isinstance(session, dict):
                session.pop("oauth_info", None)
        logger.info("Session authentication rejected: %s", reason)
        return _login_required_response(reason, set_cookie)

    if lb.status_code != 200:
        # The LB's error body may name the reason (e.g. capacity); it carries no
        # secret, so relay a trimmed copy.
        logger.warning("Session handshake failed %s: %s", lb.status_code, lb.text[:300])
        raise HTTPException(status_code=502, detail=f"Session handshake failed ({lb.status_code}).")

    data = lb.json()

    # Busy pool: the LB queued us. Relay the ticket untouched — crucially with NO
    # reservation, so waiting in line never costs the day's budget.
    if data.get("state") == "queued":
        data["tier"] = tier
        resp = JSONResponse(data)
        if set_cookie:
            auth.set_anon_cookie(resp, set_cookie)
        return resp

    # A slot was free: reserve the first chunk now and return the grant.
    return await _finalize_grant(data, keys, tier, tracked, set_cookie)


def _login_required_response(reason: str, set_cookie=None) -> JSONResponse:
    """Actionable 401 understood by the browser's login-required flow."""
    resp = JSONResponse(
        {
            "reason": reason,
            "loginUrl": auth.OAUTH_LOGIN_PATH if AUTH_ENABLED else None,
        },
        status_code=401,
    )
    if set_cookie:
        auth.set_anon_cookie(resp, set_cookie)
    return resp


def _load_balancer_headers(request: Request) -> dict[str, str]:
    """Headers for the server-to-server session allocation request.

    The dedicated authorization header matches the Reachy Mini client and lets
    the load balancer validate and attribute an optional HF user token without
    exposing it to browser JavaScript. Anonymous visitors send no credential.
    """
    headers = {
        "Content-Type": "application/json",
        "User-Agent": LB_USER_AGENT,
    }
    token = auth.current_access_token(request)
    if token:
        headers["X-Reachy-Mini-Authorization"] = f"Bearer {token}"
    return headers


@app.get("/api/queue/{queue_id}")
async def queue_status(queue_id: str, request: Request):
    """Poll a waiting ticket: relay the position, or — when the head of the line
    claims a freed slot — reserve the budget now and return the grant. Re-checks the
    daily budget at claim, since a multi-minute wait could have spent it elsewhere."""
    if not LOAD_BALANCER_URL:
        raise HTTPException(status_code=404, detail="Not found.")

    login_reason = auth.oauth_login_required_reason(request)
    if login_reason:
        return _login_required_response(login_reason)

    tier, keys, set_cookie = auth.resolve_identity(request)
    tracked = LIMITER_ENABLED and limiter.budget_for(tier) is not None

    url = f"{LOAD_BALANCER_URL.rstrip('/')}/queue/{queue_id}"
    try:
        async with httpx.AsyncClient(timeout=15.0) as http:
            lb = await http.get(url)
    except httpx.RequestError as exc:
        logger.warning("Load balancer unreachable: %r", exc)
        raise HTTPException(status_code=502, detail="Speech service unreachable.")

    if lb.status_code == 404:
        # Ticket unknown/expired (reaped after we stopped polling). Tell the client
        # to start over rather than spin.
        resp = JSONResponse({"state": "expired"}, status_code=404)
        if set_cookie:
            auth.set_anon_cookie(resp, set_cookie)
        return resp

    if lb.status_code != 200:
        logger.warning("Queue poll failed %s: %s", lb.status_code, lb.text[:300])
        raise HTTPException(status_code=502, detail=f"Queue poll failed ({lb.status_code}).")

    data = lb.json()

    if data.get("state") == "queued":
        data["tier"] = tier
        resp = JSONResponse(data)
        if set_cookie:
            auth.set_anon_cookie(resp, set_cookie)
        return resp

    # Claimed a slot. Re-check the budget: it may have been spent in another tab
    # during the wait. If so, refuse — the just-claimed slot is now a pending
    # session on the LB and its pending-timeout reaper reclaims it shortly.
    if tracked:
        rem = await asyncio.to_thread(limiter.remaining, keys, tier)
        if rem is not None and rem <= 0:
            resp = JSONResponse(
                {"tier": tier, "reason": "limit", "remainingSec": 0}, status_code=402
            )
            if set_cookie:
                auth.set_anon_cookie(resp, set_cookie)
            return resp

    return await _finalize_grant(data, keys, tier, tracked, set_cookie)


@app.delete("/api/queue/{queue_id}")
async def queue_leave(queue_id: str):
    """Leave the queue from the explicit 'Leave queue' button (a real fetch)."""
    if not LOAD_BALANCER_URL:
        raise HTTPException(status_code=404, detail="Not found.")
    await _lb_leave(queue_id)
    return {"ok": True}


@app.post("/api/queue/end")
async def queue_end(request: Request):
    """Leave the queue on teardown/tab-close (navigator.sendBeacon, which can only
    POST). Body: { queueId }. Best-effort; the LB reaps the ticket on TTL anyway."""
    if not LOAD_BALANCER_URL:
        raise HTTPException(status_code=404, detail="Not found.")
    qid = await _queue_id(request)
    if qid:
        await _lb_leave(qid)
    return {"ok": True}


async def _finalize_grant(data, keys, tier, tracked, set_cookie):
    """Shared grant tail (fast path or queue claim): reserve the first chunk, attach
    the metering fields the client needs, and set the anon cookie."""
    remaining = None
    if tracked and data.get("session_id"):
        await asyncio.to_thread(limiter.begin, data["session_id"], keys, tier)
        remaining = await asyncio.to_thread(limiter.remaining, keys, tier)

    data.update({
        "tier": tier,
        "limited": tracked,
        "remainingSec": remaining,
        "heartbeatSec": limiter.HEARTBEAT_SEC,
    })
    resp = JSONResponse(data)
    if set_cookie:
        auth.set_anon_cookie(resp, set_cookie)
    return resp


async def _lb_leave(queue_id: str) -> None:
    """Best-effort: tell the LB to drop a waiting ticket."""
    url = f"{LOAD_BALANCER_URL.rstrip('/')}/queue/{queue_id}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            await http.delete(url)
    except httpx.RequestError as exc:
        logger.warning("Queue leave failed: %r", exc)


def _safe_json(response) -> dict:
    try:
        body = response.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


async def _queue_id(request: Request) -> str:
    """Pull `queueId` from a JSON body, tolerating sendBeacon's blob posts."""
    try:
        data = await request.json()
    except Exception:
        return ""
    return (data or {}).get("queueId", "") if isinstance(data, dict) else ""


async def _session_id(request: Request) -> str:
    """Pull `sessionId` from a JSON body, tolerating sendBeacon's blob posts."""
    try:
        data = await request.json()
    except Exception:
        return ""
    return (data or {}).get("sessionId", "") if isinstance(data, dict) else ""


@app.post("/api/session/heartbeat")
async def session_heartbeat(request: Request):
    """Extend the live reservation one chunk at a time. `expired` once the day's
    budget is spent — the client then tears down."""
    if not LIMITER_ENABLED:
        raise HTTPException(status_code=404, detail="Not found.")
    sid = await _session_id(request)
    alive = bool(sid) and await asyncio.to_thread(limiter.heartbeat, sid)
    return {"expired": not alive}


@app.post("/api/session/end")
async def session_end(request: Request):
    """Clean teardown: reconcile to real elapsed time and refund the unused
    chunk. Sent via navigator.sendBeacon, so it must succeed without a response."""
    if not LIMITER_ENABLED:
        raise HTTPException(status_code=404, detail="Not found.")
    sid = await _session_id(request)
    if sid:
        await asyncio.to_thread(limiter.end, sid)
    return {"ok": True}


def _upstream_ws_url() -> str:
    """S2S_UPSTREAM (http://host:port) -> the realtime WebSocket URL on it."""
    parts = urlsplit(S2S_UPSTREAM if "://" in S2S_UPSTREAM else "http://" + S2S_UPSTREAM)
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    path = parts.path if parts.path not in ("", "/") else "/v1/realtime"
    return urlunsplit((scheme, parts.netloc, path, "", ""))


async def _client_to_upstream(client: WebSocket, upstream) -> None:
    """Browser -> s2s. Relays text and binary frames until either side hangs up."""
    while True:
        message = await client.receive()
        if message["type"] == "websocket.disconnect":
            return
        if (data := message.get("bytes")) is not None:
            await upstream.send(data)
        elif (text := message.get("text")) is not None:
            await upstream.send(text)


async def _upstream_to_client(client: WebSocket, upstream) -> None:
    """s2s -> browser. Audio arrives as binary, events as text; keep the split."""
    async for message in upstream:
        if isinstance(message, (bytes, bytearray)):
            await client.send_bytes(bytes(message))
        else:
            await client.send_text(message)


if S2S_UPSTREAM:

    @app.websocket("/v1/realtime")
    async def realtime_proxy(client: WebSocket) -> None:
        """Bridge the browser's socket to the s2s server sharing this container.

        Single-service deploys (Render gives one port) put both processes here,
        with s2s bound to loopback. The browser dials this same-origin path and
        we pump frames both ways; the first side to close ends the session."""
        import websockets

        if APP_PASSCODE and not _token_valid(client.cookies.get(SESSION_COOKIE, "")):
            # Closing before accept() makes Starlette reject the upgrade with
            # HTTP 403 outright, so an unauthenticated client never gets a
            # socket at all — stronger than accepting and then closing.
            await client.close(code=1008)
            return
        await client.accept()
        url = _upstream_ws_url()
        try:
            # max_size=None: audio frames are larger than the 1 MiB default.
            upstream = await websockets.connect(url, max_size=None, ping_interval=20, compression=None)
        except Exception as exc:  # noqa: BLE001 - any failure is "s2s is down"
            logger.warning("s2s upstream unreachable at %s: %r", url, exc)
            await client.close(code=1011)
            return

        async with upstream:
            pumps = [
                asyncio.create_task(_client_to_upstream(client, upstream)),
                asyncio.create_task(_upstream_to_client(client, upstream)),
            ]
            try:
                done, pending = await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if (exc := task.exception()) is not None:
                        logger.debug("realtime proxy pump ended: %r", exc)
            finally:
                for task in pumps:
                    task.cancel()




# ── Recordings dashboard ─────────────────────────────────────────────────
# The realtime backend writes a stereo WAV plus a JSON sidecar per call; both
# processes share this volume, so the dashboard reads the files directly rather
# than asking the backend for them. Everything here sits behind the passcode.
RECORDINGS_DIR = os.environ.get("RECORDINGS_DIR", os.path.join(os.path.dirname(HERE), "recordings"))


def _call_records(limit: int = 200) -> list:
    """Every finished call, newest first. A call is finished when its sidecar
    exists — the backend renames it into place only after the WAV is written."""
    directory = Path(RECORDINGS_DIR)
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue  # A file mid-write or truncated is skipped, not fatal.
    return rows


@app.get("/api/dashboard/calls")
async def dashboard_calls():
    return {"calls": _call_records(), "dir": RECORDINGS_DIR}


@app.get("/api/dashboard/calls/{call_id}/audio")
async def dashboard_audio(call_id: str):
    """Stream one recording. The id is checked against the listing rather than
    joined into a path, so a crafted id cannot escape the directory."""
    known = {row.get("id") for row in _call_records(limit=10_000)}
    if call_id not in known:
        raise HTTPException(status_code=404, detail="No such call.")
    path = Path(RECORDINGS_DIR) / f"{call_id}.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Recording missing.")
    return FileResponse(path, media_type="audio/wav", filename=f"{call_id}.wav")


@app.get("/dashboard")
async def dashboard_page():
    """The review dashboard."""
    return _page("dashboard.html")


# ── The built front-end ──────────────────────────────────────────────────
# The UI is a React app built by Vite into demo/app/ (source in web/). Its
# asset filenames carry a content hash, so nothing here has to bust a cache;
# only the two HTML shells must revalidate, or they would keep pointing at
# the previous build's hashed files.
APP_DIR = os.path.join(HERE, "app")
BUILD_HINT = (
    "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
    "<title>Build the UI</title>"
    "<body style=\"font:16px/1.7 system-ui;margin:3rem auto;max-width:42rem;padding:0 1.5rem;"
    "background:#f5f7fb;color:#00004e\">"
    "<h1 style=\"font-size:1.25rem\">The interface has not been built yet</h1>"
    "<p>The browser UI is a React app. Build it once, then reload this page:</p>"
    "<pre style=\"background:#e9edf6;padding:1rem;border-radius:.75rem;overflow:auto\">"
    "cd web\nnpm install\nnpm run build</pre>"
    "</body></html>"
)


def _page(name: str) -> HTMLResponse:
    """One of the built HTML shells, never cached."""
    try:
        with open(os.path.join(APP_DIR, name), encoding="utf-8") as handle:
            html = handle.read()
    except OSError:
        logger.warning("No built UI at %s — run `npm run build` in web/", APP_DIR)
        return HTMLResponse(BUILD_HINT, status_code=503)
    return HTMLResponse(
        html,
        headers={"Cache-Control": "no-cache, must-revalidate", "Vary": "Cookie"},
    )


@app.get("/")
@app.get("/index.html")
async def index():
    """The call page."""
    return _page("index.html")


# Only the build is served (hashed filenames, so it caches well), never this
# directory itself: that would hand out the server's own source.
if os.path.isdir(APP_DIR):
    app.mount("/app", StaticFiles(directory=APP_DIR), name="app")
