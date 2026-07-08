# PLAN: Multimodal & Conversational-Context Roadmap

Status: **future phases** — captured now so the design isn't lost.
Current critical path is the **text-only LoRA** (prove the pipeline first).

---

## Why these phases exist

The text-only baseline (macro-F1 ~0.585 on MELD dev) has a real ceiling:
MELD's labels are **audio-dependent** and **conversation-dependent**.

- Same transcript, opposite sentiment depending on prosody:
  "What?" (flat, neutral) vs "What?!" (incredulous, negative).
  The annotators heard the audio; text-only can't recover this.
- Sentiment often only makes sense given **prior turns** in the same
  dialogue: a flat "Fine." is neutral alone, negative after an argument.

So text-only is scaffolding, not the product. It proves the training
pipeline mechanically so the harder variables (audio, then context) can
be added one at a time, each as a controlled change.

---

## Phase ordering (one hard thing at a time)

1. **Text-only LoRA** (current) — prove training works, beat 0.585.
2. **Multimodal (audio + transcript)** — add prosody signal.
3. **Conversational context (timeline)** — add prior-turn awareness.

Each phase should beat the previous one's number, or we learn something
about why it doesn't. Never add two hard variables at once, or a failed
run is un-diagnosable (was it the data, the LoRA config, or the new
variable?).

---

## Phase 2: Multimodal (audio + transcript)

### The thesis
Phi-4's positive over-prediction in the text baseline (precision 0.42,
recall 0.66) is partly because it lacks prosody to disambiguate. Audio
is the hypothesized lever to fix it. **This is a hypothesis to test, not
a proven fact — the multimodal run's job is to confirm or refute it.**

### Hard dependencies (currently BLOCKED)
- **Training access that handles audio.** Multimodal training feeds audio
  tensors through Phi-4's processor — heavier GPU memory, more complex
  than text-only. We don't have *any* training access yet, and multimodal
  is strictly harder than text-only training.
- **An audio-capable inference/eval path.** The current proxy takes only
  `{"prompt"}` / `{"messages"}` (text). There is NO audio field. So even
  to *evaluate* a multimodal model, we'd need either the proxy extended to
  accept audio, or a different eval path. Building multimodal training data
  before an eval path exists means training for something we can't test.

### Questions for mentor
- How does multimodal training execute on the GPU box?
- Can the inference proxy be extended to accept audio, or how else would
  a multimodal model be evaluated?

### Safe groundwork (NOT blocked — can do anytime)
- Confirm dev audio is usable: dev videos are `.mp4`; multimodal wants
  extracted **16kHz mono WAV** (same format the Shisa ASR pipeline uses).
  Verify clean WAV extraction from the dev clips. Requires no GPU, no new
  inference path — just ffmpeg. This is exactly what Phase-B multimodal
  will consume, so it's real prep.
- Note: dev split has videos, test split does NOT. So multimodal eval
  would use dev; test stays sacred and text-only for now.

### Data-prep changes (later)
- Each training example gains an audio reference alongside the transcript.
- Keep the audio-extraction step OFF the GPU (Phase A: extract WAVs once,
  save as versioned artifacts; Phase B: train from saved artifacts).

---

## Phase 3: Conversational context (the "timeline")

### The idea
Judge an utterance's sentiment using **prior turns of the same dialogue**
as context, not the utterance in isolation. Effectively a sentiment
timeline across a whole conversation. (Prototyped once in the earlier
vibe-coded pipeline — reimplement cleanly here.)

### The lucky part — MELD is ALREADY conversation-structured
MELD rows carry `Dialogue_ID` and `Utterance_ID`. Within a `Dialogue_ID`,
ordering by `Utterance_ID` reconstructs the conversation in sequence.
So the raw material for context is already in the CSVs we have — no new
data source needed.

### Why NOT to build it into the data prep yet
- It's a **third hard variable**. Adding it before the text LoRA even
  trains conflates "does context help?" with "does my pipeline work?"
- The design space is real and unsettled (see below) — committing a
  format now risks baking in a choice we'd redo.
- It should be layered on a *known-good* pipeline, same as audio.

### The design decision to settle later (context format)
How much prior context, and how encoded? Options:
- **Fixed window**: last N turns (e.g. 3) prepended to the user message.
- **Whole dialogue so far**: all prior turns — richer, but longer inputs,
  more tokens, more cost, possible truncation on long dialogues.
- **Speaker-tagged**: include who said each prior turn (MELD has
  `Speaker`), since sentiment often depends on turn-taking.
This choice drives input length, token budget, and whether long dialogues
need truncation. Settle it deliberately, not by accident.

### The ONE thing worth doing now (see chat)
Do NOT bake context into the training data yet. BUT: preserve the fields
that make context reconstructable — never drop `Dialogue_ID`,
`Utterance_ID`, `Speaker` from any intermediate data artifact. As long as
those survive, context can be rebuilt later with zero data loss. Losing
them (e.g. shuffling rows without keeping the IDs) would be the one
irreversible mistake.

---

## Guiding principle

Text-only → +audio → +context. Each layer added to a proven pipeline,
each measured against the last. The data we already have (MELD with its
IDs + dev audio) supports all three phases — the blockers are training
access and an eval path, not the data itself.
