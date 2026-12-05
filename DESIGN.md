# Astra: design direction

## Concept: the observatory plate

An LLM regression is a star that has drifted off its constellation. Astra treats every
golden-suite response as a point on a celestial plate: the baseline is the fixed sky,
the candidate is the sky after a model / prompt / retriever change, and the detectors
are the instruments that decide whether the sky has moved.

The signature object is the **drift plate**: a 2D projection of response embeddings
(baseline vs candidate), drawn from committed eval JSON. It appears in the hero, the
method section and the dashboard. Numbers on screen are never typed by hand.

**Data rule.** Every number, label and chart comes from JSON under
`frontend/public/data/`, produced by `scripts/export_frontend_data.py` from
`results/evals/` and `results/benchmark/`. If a file is missing the UI says so —
it does not invent a placeholder.

## Palette

| token | value | use |
|---|---|---|
| `--void` | `#07090C` | page background (cold near-black) |
| `--plate` | `#0E1318` | raised planes, chart beds |
| `--plate-2` | `#161D24` | secondary raised surfaces |
| `--bone` | `#E6EDE8` | primary text |
| `--bone-dim` | `#7A8A86` | secondary text, axis labels |
| `--rule` | `rgba(230,237,232,.08)` | hairlines, grid |
| `--nova` | `#C8F542` | the one accent — detections, CTAs |
| `--nova-ink` | `#101806` | text on nova |
| `--plasma` | `#5CE1E6` | secondary signal (latency / cost) |
| `--flare` | `#FF6B4A` | alerts / false-alarm callouts |

No purple gradients, no glassmorphism, no glow orbs. Depth comes from layered opaque
plates and motion. Grain is a static SVG at ≤5% opacity.

## Type

- **Display:** *Fraunces* (optical size 144, soft / italic). Huge and tight
  (`clamp(52px, 10vw, 160px)`, line-height 0.88, tracking −0.03em). Italic reserved for
  the drifted word.
- **Text:** *Söhne* fallback → *DM Sans* 400/500 for running copy (17–18px, 1.55).
- **Data:** *IBM Plex Mono* 400/500 for every metric, id and timestamp, with tabular
  figures. Labels are 11px, uppercase, tracking 0.16em.

## Motion system

Motion quality targets the reference portfolio (GSAP / ScrollTrigger / Lenis /
SplitType / canvas transitions). Its colours are not reused.

- **Easing:** `cubic-bezier(0.16, 1, 0.3, 1)` for reveals; `cubic-bezier(0.85, 0, 0.15, 1)`
  for wipes. Reveal 0.9–1.2s, route 0.7s, hover 0.22s.
- **Composite only:** animate `transform` and `opacity`. Never `top` / `left` / `width` /
  `height` in scroll or rAF loops.
- **Boot:** a starfield of Bayer-dithered pixels collapses into the page while a mono
  counter runs up to the real total of golden prompts evaluated. ~1.3s, once per session.
- **Route transition:** a radial nova-coloured pixel bloom from the click point; the
  next route mounts underneath and the field dissolves in reverse.
- **Text:** headlines split into lines that rise from a mask
  (`translate3d(0, 110%, 0)` → `0`, stagger 0.07s). Mono labels type on.
- **Scroll:** Lenis + ScrollTrigger. Method section pins and scrubs horizontally through
  capture → golden suite → shift test → judge → deterministic → alert.
- **Drift plate:** baseline points fade in, then candidate points `scale(0→1)` with a
  staggered delay; connecting lines draw via a cover plate that scales on X. Hovering a
  point lifts it (`translate3d(0,-4px,0)`) and reveals the prompt id.
- **Cursor:** `.site-cursor-dot` is pure white `#ffffff` at `z-index: 99999999 !important`,
  8px, plus a lagging 34px ring. Over interactive elements the ring scales to 2× and
  shows a mono verb (OPEN / DIFF / COPY). The dot never flips to black. Both move with
  `translate3d` in one rAF loop.
- **Magnetic CTAs:** primary buttons pull ≤8px toward the pointer (transform only).
- **Reduced motion:** boot, pixel transitions, Lenis, pinning and the custom cursor are
  skipped; content and every real number remain visible.

## Pages

### Landing (`/`)
1. **Hero:** brand **ASTRA** as the dominant mark, one headline about catching LLM
   regressions before users do, one supporting sentence, one CTA group, and a live
   drift plate from a committed eval (full-bleed background plane — not an inset card).
2. **§01 Instruments:** pinned horizontal scrub through the six detection stages, each
   quoting real counts from the benchmark JSON.
3. **§02 Benchmark:** detection rate / false-alarm rate / samples-to-detect / time-to-
   detect vs exact-match and cosine-threshold baselines — table sourced from
   `benchmark_summary.json`.
4. **§03 Field plates:** one row per real setup evaluated (model id, suite, outcome).
   Click opens the dashboard through the pixel bloom.
5. **§04 Limits:** honest caveats from `EXPERIMENTS.md`.
6. **Footer:** quickstart CLI + reproduce-everything commands.

### Dashboard (`/eval/:id`)
- Left rail: every eval from `index.json`, with outcome badge (DRIFT / CLEAN / CONTROL).
- Header: setup name, baseline vs candidate model/prompt, wall time, n prompts, MMD,
  judge Δ, deterministic fails.
- Full drift plate with slice filters.
- Side-by-side response diff for the worst-regressed prompts.
- Signal breakdown bars (`scaleX` reveals) for shift / judge / deterministic.
- Live SSE progress pane when an eval is running against the API; historical views
  read only committed JSON.

## Accessibility
Bone-on-void contrast ≥ 7:1. Every chart has a numeric table alternative. Focus rings
are 2px nova. Custom cursor never hides the native cursor on touch or with reduced motion.
