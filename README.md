# AutoMix Lab

AutoMix Lab turns a queue of local audio files into one continuous mix. It listens for where one track can exit and where the next track should enter, then renders a handoff using the available beat, energy, and vocal cues.

- **Hear each handoff.** Jump straight to a transition in the browser and see where the tracks overlap.
- **Inspect the decisions.** View the cue points, timing, and effects. Set the incoming verse time yourself if needed.
- **Export the result.** Download the full mix, a WAV clip for each transition, or the mix plan as JSON.

For example, when the next song has a long instrumental intro, the engine can cue it closer to the first sustained vocal phrase so the handoff leads into the verse. Add tracks in the order you want them to play. Processing happens locally.

## Start the app

Install Docker Desktop, then run these commands in a terminal.

```sh
git clone https://github.com/rishabh1057d/automix-lab.git
cd automix-lab
docker compose up --build
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

The first analysis needs internet access to download the Beat This! and UMX-HQ model weights. The app keeps those models and your audio under local `data/`. Docker provides Python and the dependencies. To stop the server and keep saved work, run:

```sh
docker compose stop
```

## Use it

1. Select **Add audio** to choose 2–6 MP3, WAV, or FLAC files. File-picker order is queue order.
2. Build **AutoMix**. The UI polls a background job while analysis, planning, and rendering run.
3. Switch to **Plain crossfade** to compare the same queue without the AutoMix decisions.
4. Use **Hear transition** to audition a handoff from four seconds before its start.
5. If the detected entry misses Song 2's verse, enter its **Main verse starts at** time in seconds or `mm:ss` in the queue and rebuild. The correction is saved with the session's source list.
6. Download the **Full mix WAV**, the **Mix plan**, or a WAV for each transition. Each transition clip includes the 20 seconds before the handoff, the full overlap, and the 20 seconds after it (clamped to the mix boundaries). Two tracks produce one clip; a longer queue produces one clip per adjacent pair. The player streams the full mix.

Uploads must be mono/stereo, 2 seconds–10 minutes, 8–192 kHz, and at most 100 MB per file. The server binds only to loopback.

## Architecture

```mermaid
flowchart LR
  UI[Browser workbench] -->|local recordings| API[FastAPI app]
  API -->|one background job| ENGINE[Transition engine]
  ENGINE --> ANALYZE[Analyze every track]
  ANALYZE --> PLAN[Plan every adjacent handoff]
  PLAN --> RENDER[Render continuous WAV]
  RENDER --> WAV[data/mixes/id/mix.wav]
  RENDER --> RESULT[data/mixes/id/result.json]
  RESULT --> UI
```

There is one render worker and at most three pending jobs. That keeps the head/tail model passes and full-track energy analysis from saturating a laptop with several concurrent queues.

## How a transition is made

For every adjacent pair, the engine follows this pipeline:

```mermaid
flowchart TD
  A[Decode source at 44.1 kHz stereo] --> B[Track analysis]
  B --> E[Energy and audible boundaries every 250 ms]
  B --> T[Beats, downbeats, BPM, confidence]
  B --> V[Vocal activity near head and tail]
  E --> P[Pair-aware cue planner]
  T --> P
  V --> P
  P --> Q{Reliable beat pair<br/>and tempo correction <= 4%?}
  Q -->|yes| DJ[Beatmatched or DJ-assisted plan]
  Q -->|no| SAFE[Safe crossfade plan]
  DJ --> R[Render handoff and save plan]
  SAFE --> R
```

### 1. Decode consistently

`engine.decode()` reads source audio, rejects unsupported channels or non-finite samples, resamples to **44.1 kHz**, and expands mono to stereo. Every cue, filter, beat position, and output sample therefore shares one timeline.

Outside a transition and its six-second reverb tail, the output uses the original decoded samples with the final shared output gain. The renderer does not unnecessarily process an entire track.

### 2. Analyze each track once

`engine.analyze()` stores a SHA-256/version-keyed result in `data/analysis/`, so repeat mixes reuse expensive track evidence.

| Evidence | Measurement | Used for |
| --- | --- | --- |
| Energy curve | RMS at 250 ms intervals across the whole track | Audible bounds, energy changes, outgoing outro candidates, incoming rises |
| Audible bounds | Energy above a floor derived from the track itself | Avoids treating silence as music |
| Outro candidates | Final energy drop that does not recover to a strong section | Finds a plausible early exit |
| Beat grid | Beat This! small0: beats, downbeats, BPM, confidence | Alignment and limited tempo correction |
| Vocal activity | UMX-HQ source separation in the first 45 seconds and last 30 seconds, in overlapping chunks | Finds the incoming sustained phrase and protects late singing |
| Heuristic fallback | Voice-band spectral activity | Cue ranking only when model inference is unavailable |

The model is intentionally conservative: an unscanned middle section is **unknown**, not assumed vocal-free. If the vocal model cannot run, the plan labels the fallback and a later run retries the real model instead of caching failure permanently.

### 3. Choose exit and entry together

`engine.plan_transition(a, b, mode)` pairs an outgoing exit with an incoming entry. It uses the first sustained model-detected phrase in Song 2's first 45 seconds, or a user-supplied verse timestamp. Brief isolated opening vocal tags are skipped; a long ad-lib can still look like a verse, so the timestamp field is the correction mechanism.

```mermaid
flowchart TD
  S[Adjacent analyzed tracks] --> O[Find outgoing content end or outro drop]
  O --> G{Would an early exit cut a<br/>later active vocal phrase?}
  G -->|yes| KEEP[Keep later audio / content end]
  G -->|no| IN[Find first sustained incoming vocal phrase]
  KEEP --> IN
  IN --> SCORE[Place phrase near overlap midpoint; align nearby measured downbeat]
  SCORE --> LEN[Apply overlap policy]
  LEN --> OUT[Plan plus human-readable reasons]
```

#### Outgoing cue policy

1. Start from the audible/content ending.
2. Consider an earlier exit only when a sustained final energy decline does not recover into a strong section.
3. Never discard more than **12 seconds of measured audible music** after an early exit.
4. When model evidence covers the region, do not cut an active vocal at the exit or a later sustained phrase.
5. With a dependable grid, move the overlap start to a nearby downbeat only if the same safety rules still hold.

#### Incoming cue policy

The detector joins vocal gaps of at most 0.75 seconds and requires three seconds of active vocals within a five-second region. It backtracks to quieter opening syllables. A detected verse or a manual timestamp is targeted near the midpoint of the overlap so the new voice participates in the handoff. If the required source cue would be before the file starts, the renderer delays Song 2 instead of cutting its opening vocal; that physical limit may still keep Song 2 quiet at first. It uses a measured downbeat only when that keeps the target within 0.5 seconds. If no phrase is found, the earlier conservative energy/downbeat cue remains and the inspector says so.

Weak BPM, missing downbeats, unusual tempo, or short material selects a safe crossfade. The engine does not claim beat precision it cannot support.

When the model covers both tracks, AutoMix ranks eligible cue pairs by outgoing vocal activity around the incoming first line, then by vocal overlap across the handoff. It maps the incoming samples with the planned delay and playback rate. The outgoing safety checks and the manual verse timestamp still apply.

#### Transition length

AutoMix has a **12 second minimum** whenever both selected source regions contain at least 12 seconds of usable audio. Structural/tempo evidence may choose longer overlaps up to **16 seconds**. Vocal conflict handling cannot shorten AutoMix under that floor; it uses complementary ducking where evidence supports it.

For physically short material, the plan uses the longest possible overlap and explicitly explains the exception. Plain crossfade remains a simpler 6 second reference, shortened only when a tiny source makes that impossible.

### 4. Render the handoff

The planner chooses one arrival in the rendered overlap. A sustained vocal opens the incoming filter and gain sooner, with brief outgoing vocal-band attenuation when both singers are active. A measured incoming downbeat can guide the bass exchange if the incoming bass is audible. A sustained energy rise can guide the filter and gain when beat evidence is weak. Other pairs use the conservative fade. The `handoff` field in the plan JSON and the inspector explain the event in seconds from the start of the overlap. This uses existing cached measurements and reuses the current filter and reverb passes.

`engine.render_mix()` processes the queue left-to-right. It tracks source/output offsets so later transitions refer to the right portion of a track that was already introduced in an earlier overlap.

```mermaid
sequenceDiagram
  participant A as Song 1
  participant M as Renderer
  participant B as Song 2
  Note over A,B: Example: 12 second AutoMix overlap
  A->>M: Full level at overlap start
  Note over A,M: Song 1 fades immediately;
  Note over A,M: low-pass closes 5 kHz to 250 Hz
  Note over M,B: First quarter: Song 2 gain is zero
  B->>M: From 25%: Song 2 fades in
  Note over M,B: Main verse enters near midpoint
  Note over M,B: Strong incoming low-pass opens; short room fades before vocals
  Note over M,B: Reverb decay grows from 0.7 to 3.5 seconds
  M->>B: Stop new sends; reverb fades for 6 seconds over Song 2
  Note over M,B: Continue original Song 2 with no added effects
```

```text
overlap progress       0%       25%       50%       75%       100%
Song 1 gain            full ────────╲────────────────────────── 0
Song 1 tone            dry → low-pass closing to 250 Hz
Song 2 gain             0 ──────╱──────────────────────────── full
Song 2 tone            silent   650 Hz low-pass → full tone
Song 2 room            silent   short textured entry → clear before voice
Song 2 voice           selected sustained phrase near midpoint
```

For AutoMix:

- Song 1 uses an equal-power fade from the first overlap sample. Its low-pass closes from 5 kHz to 250 Hz; a 150 ms dry-to-filter ramp avoids a hard timbre jump.
- Song 2 is silent for the first quarter, then rises more assertively under a 650 Hz low-pass that opens to full tone by the end. Its 20%-wet short room effect is audible during entry and clears before the planned vocal (or by the midpoint when no phrase is known).
- A separate bass layer below 180 Hz keeps Song 1's kick/bass present while its upper frequencies fade. A smooth, warm saturation gives the existing bass more body during the overlap and returns to its original tone at the boundary. It crosses to Song 2 around the planned bass handoff, after incoming audio is available, usually completing near 65% of the overlap. It uses the recordings' own bass rather than adding a synthesized note or boosting both bass lines together.
- Unavoidable model-detected vocal collision can apply complementary vocal-band ducking, capped at 6 dB.
- An eligible structural outro may add a 10%-wet, 0.7-second stereo room response earlier in the overlap. Its return is gone before the selected incoming vocals.
- Whole-track WSOLA is used only for an eligible small tempo adjustment (at most 4%), then ramps back to native tempo after the overlap. An isolated percussion loop can separately be stretched by up to 12%.
- A shared source gain provides the normal output headroom. A stereo-linked peak limiter acts only inside transitions and their tails, keeping output at **−1 dBFS sample peak** without making every later part of the song quieter because of a loud effect.

#### Rhythm, bass, and gradually growing reverb

There is **no added echo or beat-repeat delay** in new renders. A diffuse stereo reverb gradually lengthens its decay (RT60) from **0.7 seconds at the start to 3.5 seconds at the end** of the overlap. This changes how long the room rings, not just its volume. Three dense, filtered stereo impulse responses are blended by weighting the input sends before convolution: early sound excites the short room and later sound excites the longer room, so each reflection finishes naturally. A 65% wet-send gain makes the space noticeable; this is a gain on the added return, not a 65/35 dry/wet replacement. It has a 30 ms pre-delay, not discrete tempo-synced repeats.

Sends take their audio **before** track fades, preserving the reverb as Song 1 drops away. Song 2's send still opens from 25% and reaches full strength around 60%, using the same cue and padded vocal timing as its dry signal. An 80 ms entrance and 20 ms send-cutoff ramp prevent clicks. Known incoming vocals smoothly lower only the wet return by 3 dB, preserving vocal clarity without moving or skipping them. Existing short entry-room effects, filters, bass exchange and evidence-gated rhythm loops remain intact.

When the evidence supports a rhythm blend, the renderer finds a clean measured bar within the final 30 seconds before Song 1's selected exit. UMX-HQ must cover the entire bar without sustained vocal activity, and both source and target bars must have regular measured beats. Harmonic/percussive separation reduces pitched material, and WSOLA fits the short percussion phrase to Song 2's bar within ±12%. It starts on an incoming downbeat, repeats beneath Song 2 at a noticeable level, and fades out during the final quarter. Missing vocal coverage, unreliable beats, insufficient percussion, or a larger tempo mismatch produces an explicit fallback reason. The renderer never invents a beat grid or loops an unverified vocal phrase.

```mermaid
flowchart LR
  A[Song 1] --> T[Filtered track fades]
  B[Song 2] --> T
  A --> LOW[Existing kick/bass below 180 Hz]
  B --> LOW
  A --> BAR[Covered vocal-free measured bar]
  BAR --> P[Extract percussion; fit to Song 2 bar]
  T --> MIX[Dry handoff]
  LOW --> MIX
  P --> MIX
  A --> E[Pre-fade send; diffuse reverb decay 0.7 to 3.5 seconds]
  B --> E
  P --> E
  E --> W[Wet layer; gently duck during incoming vocals]
  MIX --> OUT[Final rendered timeline]
  W --> OUT
```

At the overlap boundary, fresh sends stop while the room rings over Song 2. A six-second fade brings the reverb return to exactly zero. Effects are added at absolute positions in the final mix, separate from source buffers, so earlier reverb is never fed into a later transition. Short final recordings clamp the tail to the remaining duration. The timeline labels the reverb tail; full and transition WAV exports include it. Previously saved echo mixes are not overwritten, and the inspector continues to identify them as echo rather than mislabeling them as the new reverb. Rebuild a mix to hear the new processing.

### AutoMix versus Plain crossfade

| Behavior | AutoMix | Plain crossfade |
| --- | --- | --- |
| Cue selection | Structural exit + pair-scored incoming cue | Track endings and beginnings |
| Length | 12–16 seconds where possible | 6 seconds, shorter for tiny files |
| Beat alignment / WSOLA | Evidence-gated | Never |
| Filters and bass handoff | All AutoMix tiers | No |
| Vocal duck | Model evidence and eligible tiers | No |
| Reverb | Decay grows 0.7 → 3.5 seconds; six-second fading return; short entry room | No |
| Rhythm loop | Covered clean percussion bar, measured timing, ±12% loop stretch | No |

Plain mode is not a failure path. It is the reference listeners use to decide whether the additional transition logic helped a specific pair.

## Output and mix plan

Each job creates `data/mixes/<mix-id>/`:

```text
sources.json  queue metadata and local source paths
mix.wav       rendered 24-bit PCM stereo audio
plan.json     transition decisions, waveform, and track analysis
result.json   plan plus job id, timestamp, and playlist key for the UI
transition-01.wav  short audition export, cached on first download
```

A transition entry contains values such as:

```json
{
  "tier": "dj-assisted",
  "outgoing_start": 208.07,
  "outgoing_end": 220.07,
  "incoming_cue": 11.25,
  "overlap_seconds": 12.0,
  "mix_out_type": "sustained_outro_drop",
  "vocal_evidence": "model",
  "vocal_duck_db": 2.5,
  "reverb_wet": 0.1,
  "incoming_reverb_wet": 0.2,
  "vocal_entry": 17.25,
  "vocal_entry_source": "automatic",
  "incoming_delay_seconds": 0,
  "incoming_vocal_at": 6.0,
  "incoming_fade_start": 0.25,
  "bass_crossover_hz": 180,
  "reverb": {"enabled": true, "wet": 0.65, "decay_start_seconds": 0.7, "decay_end_seconds": 3.5, "tail_seconds": 6},
  "rhythm_loop": {"enabled": false, "reason": "No covered instrumental bar with regular measured beats."},
  "timeline_start": 208.07,
  "timeline_end": 220.07,
  "effects_end": 226.07,
  "reasons": ["human-readable planning evidence"]
}
```

Source cue and exit times refer to the original recording. `timeline_start`, `timeline_end`, and `effects_end` refer to the rendered WAV; overlap-relative entry, bass, and delay values are measured from the handoff's start. `source_resume` and `output_resume` describe the WSOLA-to-native-tempo mapping used for later handoffs. New effect metadata is additive: old saved mixes remain playable, and rebuilding creates a fresh render with the current effects.

## Directory structure

```text
AutoMix-Lab/
├── app.py                    FastAPI server, validation, jobs, and local API
├── engine.py                 Decode, analysis, planning, DSP, and WAV renderer
├── transition_effects.py     Measured percussion loops and progressive stereo reverb
├── vocal_model.py            Pinned UMX-HQ download, verification, and inference
├── docker-compose.yml        Local service plus persistent ./data mount
├── Dockerfile                Reproducible Python/CPU-model runtime image
├── requirements.txt          Pinned Python dependencies
├── static/
│   ├── index.html            Workbench layout
│   ├── app.js                Queue, polling, playback, waveform, and inspector
│   └── style.css             Responsive workbench styles
├── tests/
│   ├── test_api.py           Validation, jobs, range responses, and persistence
│   ├── test_engine.py        Planner, DSP, rendering, timeline, and safety tests
│   ├── test_transition_effects.py  Reverb decay growth and rhythm-loop evidence
│   └── test_vocal_model.py   Vocal-model file and inference contract tests
├── data/                     Local runtime state; ignored by Git
│   ├── uploads/              User-provided recordings
│   ├── analysis/             SHA-256/version-keyed analysis cache
│   ├── models/umx-hq/        Downloaded vocal model
│   ├── mixes/<mix-id>/       WAV, plans, sources, and results
│   ├── jobs/                 Persisted public job state
│   └── docs/                 Preserved local historical verification records
└── THIRD_PARTY_NOTICES.md    Dependency and model provenance
```

`data/` is ignored by Git. Deleting it removes cached models, imports, and renders; the app does not delete original source files outside the project.

## Local API

| Route | Purpose |
| --- | --- |
| `GET /api/health` | Health check |
| `POST /api/mixes` | Submit uploads or saved sources; optional `vocal_entry_overrides` is a JSON array of seconds or `null`, one per track |
| `GET /api/jobs/{id}` | Poll job progress |
| `GET /api/mixes/{id}` | Read a completed result |
| `GET /api/mixes/{id}/audio` | Stream WAV with range support |
| `GET /api/mixes/{id}/transitions/{index}/audio` | Download one transition WAV, with 20 seconds before/after; index starts at zero |
| `GET /api/mixes/{id}/plan` | Download the plan |
| `GET /api/latest` | Restore latest AutoMix/Plain pair for the playlist |

## Develop and verify

Run the test suite in the same Docker image used by the app:

```sh
docker compose run --rm automix python -m unittest discover -s tests -q
node --check static/app.js
```

Synthetic audio tests verify mechanical behavior that ears alone cannot: cue safety, the 12 second floor, no incoming signal before 25%, filter sweeps, incoming room clearance, vocal collision policy, bass continuity, growing stereo reverb decay, source restoration after the tail, rhythm-loop evidence, clipping protection, and timeline continuity. Listening to real pairs is still required to judge musical quality.

When improving the transition engine:

1. Reproduce a bad pair and export its plan.
2. Identify whether the failure is exit selection, incoming entry, beat evidence, vocal evidence, or render shaping.
3. Add the smallest regression test that proves the failure.
4. Change the shared planner or renderer, rebuild, and compare AutoMix with Plain crossfade.

## Scope and limits

- Queue order is user-supplied. No next-song recommendation is implemented.
- UMX-HQ activity is source-separation evidence, not lyric transcription or a perfect singer-onset detector.
- Beats can be wrong on live material, tempo changes, sparse percussion, or unusual meters; the planner then falls back.
- The engine selects measured percussion bars, not complete lyrical phrases or harmonic key. It does not deliberately combine lead vocals or create a new bass line.
- WSOLA is deliberately limited and can still produce artifacts on unsuitable material.
- The output ceiling is sample peak, not true peak or loudness normalization.
- Audio is decoded into memory, so this is designed for small local queues. Chunked rendering is the future path for long recordings.

## Rights and provenance

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency licenses and model provenance. Only process and distribute recordings you have the right to use.
