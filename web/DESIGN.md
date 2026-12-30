# Design language

Derived from GOSI's own website (gosi.gov.sa, read December 2026), not only its colours.

## What is taken from their site

| On gosi.gov.sa | Here |
|---|---|
| Page-header pattern: eight small chevrons and one big arrow | The live voice display (below), and the dashboard's header |
| Four tall service cards, each a flat colour with a person | "What do you want to ask?" on the call page |
| Blue band heading a list | The call transcript, the call log, the settings dialog |
| Contact rows: round icon, title, clock line, underlined link | Each call in the log |
| Arrow-shaped panel | The call-centre number, 199044 |
| Thick green rule under the current page | Navigation and filters |
| Sun/moon switch, dark by default with a green and blue glow | Themes |

## The signature: the pattern is the call

The small chevrons are the caller, the big arrow is the assistant.

- **Listening / caller speaking:** the small ones turn to face the arrow, in blue, and grow
  with the microphone.
- **Looking for the answer:** a wave passes through them in lavender.
- **Assistant speaking:** the arrow turns green and repeats itself toward the words,
  following the voice's own level.
- **Muted / ended:** they shrink or dim.

The state is always written in words beside it. Reduced motion keeps the colours and
drops the movement.

## Rules

- **Colours:** midnight `#00122d` and navy `#00004e` for ground and text; green `#00bf00`,
  blue `#0064ff`, lavender `#a37dfc`, silver `#bfbfd3` are GOSI's four service colours and
  keep one topic each. Navy text on green, lavender and silver; white only on blue.
- **Green words** use `link`, never the brand green: it is too light to read on white.
- **Flat.** Panels are tinted, radius 20, with no shadow or border. Buttons radius 8.
- **Type:** IBM Plex Sans Arabic, self-hosted. GOSI uses Ping, which is licensed; if they
  supply it, change `--font-sans` and the `@font-face` rules. Never letter-space Arabic.
- **Right to left first:** `ms-/me-/ps-/pe-/start/end`; wrap Latin strings in `.ltr`.
- **Numbers** are Western digits with Gregorian dates, as on their site.
- Grid columns that hold text are `minmax(0,1fr)`, or a long line widens the phone layout.

Tokens and components: `src/index.css`. Topics on the cards: `src/lib/topics.js`.

The logo and the four photographs in `public/brand/` are GOSI's. Get their approval before
this is shown publicly.
