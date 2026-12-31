# GOSI customer-service voice agent

A Saudi Arabic voice assistant for the General Organization for Social Insurance.
The caller asks by voice; the agent answers in a sentence or two from what GOSI
publishes on [gosi.gov.sa](https://www.gosi.gov.sa/ar), and shows the pages it drew on.

Proof of concept on public data. It cannot see anyone's file and says so.

## Run it

Needs Python 3.12+ and Node 20+.

    uv venv .venv
    uv pip install --python .venv/Scripts/python.exe -r requirements-gosi.txt -r demo/requirements.txt
    cd web && npm ci && npm run build && cd ..
    copy .env.example .env        # then fill in the Groq, Nabeh and two Wittify keys
    .venv\Scripts\python run_gosi.py

Open http://127.0.0.1:7860/ and press «ابدأ المكالمة». Calls are reviewed at `/dashboard`.

## Deploy on Render

`render.yaml` describes the service: one Docker container, no disk.

1. In Render: **New → Blueprint**, and choose this repository.
2. Fill in the values it asks for: `GROQ_API_KEY`, `WITTIFY_TTS_API_KEY`, `NABEH_API_KEY`,
   `WITTIFY_ASR_API_KEY` and `APP_PASSCODE` (the login; the app does not start without one). The three
   others belong to the voice, below, and may stay empty.
3. When the deploy is live, open its `https://….onrender.com` address and log in.

- **Callers at once:** 15 on the smallest plan (`MAX_CALLS`); the next one hears that all lines are busy.
  Every push measures this with `tests/callers.py`, within that plan's half processor and 512 MB.
- **Voice:** Wittify answers only inside Saudi Arabia, so on Render (`WITTIFY_VIA=browser`) the caller's
  browser holds the connection to it and passes the sound on (`demo/ws/wittify-relay.js`). A caller
  abroad reads the answers but does not hear them. The browser needs the key for this: it is given one
  after the login, inside the call, and whoever can log in could copy it. So keep the passcode private,
  and best give the browsers a key of their own in `WITTIFY_BROWSER_API_KEY`: speech only, with an
  expiry date. To keep every key on the server, set `WITTIFY_VIA=server` and give the company gateway's
  address and token in `WITTIFY_TTS_URL` and `WITTIFY_GATEWAY_TOKEN`; `/healthz` then says under
  `voice_check` whether it was reached.
- **Knowledge:** the copy in this repository goes into the image, so the agent answers from it at once,
  even if GOSI's site is down or unreachable. The server then reads GOSI's API as described under
  "The knowledge". A restart begins from the repository's copy again and catches up in a few minutes.
  `/healthz` shows when GOSI was last read (`checked_at`, `full_at`).
- **Calls:** recordings, transcripts and the dashboard are lost at every restart and deploy.
- **To refresh the copy in the repository:** `python -m gosi.update`, then commit `data/gosi`.

## How a turn works

    microphone → turn detection (Silero, local) → speech to text (Nabeh; Wittify and Groq stand by)
      → the question put in GOSI's words by two models at once, with what the call is about
        filled in (Groq, ~0.6 s, begun while waiting to see whether the caller goes on)
      → search over GOSI's content (BM25, local); the nearest 15 to 20 entries go to the model
      → its working, never spoken: who is asking, the sentence that rules on it copied out word
        for word, and what follows from it (Groq qwen3.8-27b, ~0.3 s)
      → the answer, from that sentence
      → Wittify voice, streamed back as it is generated

- **Finding the page:** callers do not use GOSI's words, so beside every entry stand a few
  questions as people ask them, written once by a model (`gosi/phrasing.py`) and only ever
  searched, never shown to the model that answers.
- **Working before answering:** a spoken reply opens with its verdict, so without this step the
  model gave the verdict before it had weighed anything. The entries it quotes are the ones
  shown beside the call.
- **What stands on another page:** a page often gives a rule and leaves its exception to another one.
  `data/gosi/notes.json` holds some 490 short notes, each read against GOSI's pages twice, that are
  shown to the model under the entry they belong to (`knowledge.digest`). A note disappears by itself
  when GOSI changes its page or a page it was taken from; it is not written again automatically.
- **The deciding rule beside the question:** for topics callers often ask about (merging, returning to
  work after retirement, voluntary contributions, heirs who work...), the rule is repeated right after
  the caller's words (`agent._own_rules`), because the model overlooked it further up. Each is tied to
  the page it was written from, and is dropped if that page stops saying so.
- **Which law:** GOSI's older pages state the rules from before 3 July 2024 without saying so. Each
  such page is labelled when it is put in front of the model, and the flat "300 months" for early
  retirement is followed by the rule in force.
- The military, the civil and the private sector's pensions use the same words for different rules.
  `knowledge.whose` works out which one the caller means from what they said; the search, the pages
  shown to the model and the facts it is given then follow that pension.
- A caller's own retirement age, years left to early retirement, pension, lump sum or military gratuity
  is worked out in code from GOSI's tables and formulas (`gosi/live.py`), not by the model. If GOSI changes one of
  those pages, the figure is dropped and the published text alone answers.
- **Stand-ins:** when the answering model is at its limit, slow or withdrawn, the older Qwen
  answers in its place, and gpt-oss after it.
- **Tools:** `calculate_pension` asks GOSI's own public calculator (civil and military
  systems) when the caller's figures do not settle it in code; `search_gosi` lets the model look again in GOSI's terms.
- **Voice:** Wittify only. The key works on `wss://faseeh.wittify.ai/wittify_tts/v1/tts/stream`
  (the default); the address in Wittify's public docs answers "Invalid API key" to the same key.
- **Transcription:** Nabeh first, then Wittify, then Groq. The next one is asked when the one
  before it fails or takes over 1.5 seconds, and the first answer is used. A rejected key does
  not end the call; look for it as an ERROR in the log.
- **Interruptions:** speaking over the agent stops it and cancels the synthesis.
- **"عيد":** replays the last answer without another model call.
- **Privacy:** never asks for an ID, IBAN or code. Runs of nine or more digits in the
  caller's words are masked in the saved transcript. The audio itself is kept as spoken.

## The knowledge

It keeps itself up to date from GOSI's public content API while the server runs:

- **Every three hours:** FAQs, contact details, branches and news.
- **Once a day:** everything, including laws, service pages, terms and every other page. Pages and
  laws GOSI adds later are found by following the site's links.

A page that fails to load, or comes back much shorter than before, keeps its saved version and is
tried again at the next read. If GOSI's site is down nothing changes. Some lines of the instructions
were written by hand from GOSI's pages (working hours, payday, maternity, Saned): each is dropped by
itself if its page stops saying so, and named in the log for review.

    python -m gosi.update            # update everything now (about two minutes)
    python -m gosi.update --accept   # also take what was held back for looking cut short

Callers' questions are written again for entries that are new or changed, as part of the update.
To write whatever is missing by hand: `python -m gosi.phrasing`.

`data/gosi/changes.jsonl` lists every change with the old and new text, `data/gosi/update.json`
the last run, and `/health` shows both dates. Left out on purpose: news before 2025, past events,
statistics tables and PDF files. To collect from nothing: `python -m gosi.scrape`, then
`python -m gosi.build_kb` and `python -m gosi.phrasing` (ten minutes or more for everything).

GOSI's endpoints are the ones its public site calls: no key or login, but not a documented
API, so they can change without notice. Ask GOSI for a supported feed before production.

## Where things are

| Path | What |
|---|---|
| `gosi/agent.py` | the scenario: rules, tone, tools |
| `gosi/knowledge.py` | search, and the dialect words it understands |
| `gosi/phrasing.py` | the callers' questions kept beside every entry |
| `data/gosi/notes.json` | the notes shown under an entry about what another page adds to it |
| `gosi/providers.py` | hearing, the two models, and who stands in for whom |
| `gosi/tts.py` | the Wittify client |
| `gosi/live.py` | pension calculator, payday rule, facts tied to their page |
| `gosi/update.py` | the automatic update of the knowledge |
| `gosi/realtime.py` | the call itself |
| `gosi/recording.py` | recording and the summary behind the dashboard |
| `data/gosi/scenarios.json` | example questions on the call page |
| `web/`, `demo/` | the interface and the web server; the look is explained in `web/DESIGN.md` |

Tests: `.venv\Scripts\python -m pytest` (no keys or network needed).
