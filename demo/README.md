# The web app

The Python half of the browser experience. It serves the built UI, holds the
login gate, and stands between the browser and the agent.

```
server.py            routes, the passcode gate, the recordings API
auth.py limiter.py   Hugging Face sign-in and per-day metering, inherited
                     from the upstream demo and inert in this deploy
app/                 the built React UI (generated; see ../web)
ws/                  the realtime client the browser runs: the socket, the
                     mic, playback, barge-in
rtc/                 its WebRTC sibling, off unless S2S_WEBRTC=1
worklets/            the audio worklets, fetched by URL at runtime
dashboard-derive.js  how a recorded call becomes a dashboard row
tool-call-batcher.js inherited; no tools are declared to this agent
```

## What it serves

| Route | |
|---|---|
| `/` | the call page |
| `/dashboard` | the collections dashboard |
| `/healthz` | health probe, exempt from the passcode gate |
| `/api/config` | how the browser should reach the agent |
| `/api/cases` | the customers to call, proxied from the agent |
| `/api/dashboard/calls` | recorded calls and their outcomes |
| `/v1/realtime` | the realtime socket, proxied to the agent on loopback |
| `/app/*` | the built bundle, the audio worklets and the brand images |

`/v1/realtime` is proxied only when `S2S_UPSTREAM` is set, which is how the
single-container deploy works: the agent listens on loopback and the browser
dials this app's own public origin. Run the two apart locally and the
browser dials the agent directly instead.

## Why the client is not React

`ws/s2s-ws-client.js` owns the socket, the microphone and the playback
worklet, and it is exercised by tests that run under Node with no DOM. It
stays a plain `EventTarget` for that reason; `web/src/lib/useCall.js`
subscribes to it and turns its events into React state.

The UI itself lives in [`../web`](../web). Build it with `npm run build`
before serving, or this app answers with instructions to do so.
