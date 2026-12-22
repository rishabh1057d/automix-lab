# AutoMix Lab

AutoMix Lab turns a queue of local audio files into one continuous mix. It listens for where one track can exit and where the next track should enter, then renders a handoff using the available beat, energy, and vocal cues.

- **Hear each handoff.** Jump straight to a transition in the browser and see where the tracks overlap.
- **Inspect the decisions.** View the cue points, timing, and effects. Set the incoming verse time yourself if needed.
- **Export the result.** Download the full mix, a WAV clip for each transition, or the mix plan as JSON.

If the next song has a long instrumental intro, AutoMix can cue closer to the verse. If the outgoing singer is still finishing a line, it can delay the next voice or choose a shorter overlap. Add tracks in the order you want them to play. Processing happens locally.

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

AutoMix makes two decisions for every pair. **Strategy** describes how the handoff should sound. **Tier** describes what the measured beats allow, including whether the renderer can safely adjust tempo.

| Strategy | When it helps | Preferred overlap | What to listen for |
| --- | --- | --- | --- |
| Smooth blend | The tracks have room to overlap | 10 s, or 14 s for a clear outro | A gradual exchange of bass and a longer shared rhythm when the beat grids agree |
| Energy bridge | The next track is faster or louder | 11 s | A darker incoming tone that opens gradually and a later, wider bass exchange |
| Vocal handoff | The singers would compete or the next voice starts immediately | 7 s | Song 1 holds its level a little longer and the next line gets room to enter |

The inspector shows the chosen strategy above the decks and explains the timing below them. The cue marked **Start at** is a position in Song 2. **Overlap** is the time the transition occupies in the mix.

```mermaid
flowchart TD
  A[Decode source at 44.1 kHz stereo] --> B[Track analysis]
  B --> E[Energy and audible boundaries every 250 ms]
  B --> T[Beats, downbeats, BPM, confidence]
  B --> V[Vocal activity near head and tail]
  E --> P[Pair-aware cue planner]
  T --> P
  V --> P
  P --> Q[Choose strategy and preferred duration]
  Q --> D[Compare exits, entries, lengths and beat alignment]
  D --> R[Render the chosen handoff once and save its plan]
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
| Heuristic fallback | Voice-band spectral activity | Labels a rough vocal overlap estimate when the model is unavailable |

The model is intentionally conservative: an unscanned middle section is **unknown**, not assumed vocal-free. If the vocal model cannot run, the plan labels the fallback and a later run retries the real model instead of caching failure permanently.

### 3. Choose exit and entry together

`engine.plan_transition(a, b, mode)` uses the cached measurements to compare possible handoffs. This search works on short arrays of evidence, so comparing extra durations requires no extra model inference or audio renders.

```mermaid
flowchart TD
  A[Song 1 ending] --> O[Keep safe exit points]
  B[Song 2 opening] --> V{Manual verse time?}
  V -->|Yes| M[Use the supplied time]
  V -->|No| IN[Compare vocal sections and instrumental gaps]
  O --> SEARCH[Compare overlap lengths and arrival times]
  M --> SEARCH
  IN --> SEARCH
  SEARCH --> SCORE[Check vocal collisions, energy and beat alignment]
  SCORE --> OUT[Select the handoff and record the reasons]
```

#### Outgoing cue policy

1. Start from the audible/content ending.
2. Look for a safe downbeat near the end or a sustained energy decline that never recovers into a strong section.
3. Never discard more than **12 seconds of measured audible music** after an early exit.
4. Require model coverage of the discarded region and reject a cut if the tail still contains singing. Check for quiet syllables attached to the last word.
5. With a dependable grid, move the overlap start to a nearby downbeat only if the same safety rules still hold.

#### Incoming cue policy

The model estimates **where singing occurs**. The planner then looks for the start of a useful section in the first 45 seconds. It compares vocal activity and median energy over the eight seconds following each candidate onset. It rejects sparse, low-confidence hits that can occur in instrumental passages. It also checks the gaps between sections and backs up to include quieter opening syllables. A manual **Main verse starts at** time takes priority.

| Opening of Song 2 | Preferred decision |
| --- | --- |
| Instrumental passage, then singing | Use a short stretch of the intro to bring the first line into the overlap |
| An isolated hook, a break of at least two seconds, then a stronger section | Consider skipping the hook and cueing into the break |
| Continuous verse with short breaths between lines | Keep the first line and adjust when it arrives |
| Voice on the first sample | Delay playback if necessary and give the opening syllable a short click-free entrance |
| No reliable vocal phrase | Look for a usable beat or energy rise, otherwise use a conservative fade |

The planner generally targets the chosen voice **45–80% into the overlap**. It accounts for any delay and tempo correction when checking whether the outgoing singer would mask the next line. For example, in a ten-second overlap, a vocal at 14 seconds in the file can arrive six seconds into the handoff by cueing Song 2 at eight seconds at its native tempo.

#### Transition length and tempo

AutoMix considers **5.5–16 seconds** of overlap. The planner compares the preferred length with alternatives in seconds and multiples of four beats. It rewards aligned starts and safe outro exits. It penalizes simultaneous singing, especially in the first 1.5 seconds of the incoming line. With limited beat evidence the default is eight seconds. Very short sources or little remaining audio in a multi-track queue can force a shorter overlap. The separate 12-second limit on discarded music protects the outgoing recording independently of the overlap length.

The **beatmatched** tier allows tempo correction of up to ±4% with reliable grids. **DJ-assisted** uses measured structure at the original tempo. **Safe crossfade** keeps the original tempo if beats are unreliable or a cue falls off the measured grid. All three tiers can shape tone and bass.

### 4. Render the handoff

The renderer uses one event to shape the entry. A vocal can guide the filter and gain, a measured downbeat can anchor the bass exchange, and a sustained energy rise can guide the fade when the beat is uncertain. The `handoff` field and inspector explain the event in seconds from the start of the overlap.

`engine.render_mix()` processes the queue left-to-right. It tracks source/output offsets so later transitions refer to the right portion of a track that was already introduced in an earlier overlap.

```mermaid
sequenceDiagram
  participant A as Song 1
  participant M as Renderer
  participant B as Song 2
  Note over A,B: Example with a 10 second overlap
  A->>M: 0 s · Original tone and level
  Note over A,M: 0 to 2 s · Ease in the filter, warmth and reverb
  B->>M: 2.5 s · Start fading in if audio is available
  Note over M,B: Open the low-pass filter and exchange bass
  B->>M: 6 s · Selected vocal enters
  Note over A,M: Finish fading out Song 1
  M->>B: 10 s · Song 2 at full level
  Note over M,B: 10 to 16 s · Reverb fades away
```

The gain bars show the planned fades. Bass and reverb are separate layers that also affect how loud the mix sounds.

- **Song 1** starts dry. The low-pass filter, bass warmth and reverb ease in along an S-curve over 20% of the overlap, normally bounded to 1.5–3 seconds and always capped at one quarter of the overlap. The filter closes from 5 kHz to 250 Hz. A vocal handoff holds the main gain for the first 15% of the overlap and an energy bridge holds it for 8%.
- **Song 2** stays silent for at least the first quarter. Its fade waits for usable audio, so padding cannot advance the gain curve. A low-pass filter opens from 650 Hz to full tone as the track rises. A short room effect clears before the planned vocal, or by the midpoint when no voice is known.
- **Bass** below 180 Hz crosses between the tracks once the incoming audio is available. Gentle saturation adds warmth to the recordings' existing bass and returns to its original tone by the end of the overlap.
- When both singers compete, AutoMix can lower the vocal band by up to 6 dB. A separate brief reduction of up to 3 dB on the outgoing voice can help the new line stand out.
- An eligible structural outro may add a 10%-wet, 0.7-second stereo room response earlier in the overlap. Its return is gone before the selected incoming vocals.
- WSOLA adjusts the incoming intro for an eligible small tempo change, then ramps back to native tempo after the overlap. An isolated percussion loop can separately be stretched by up to 12%.
- A shared source gain provides the normal output headroom. A stereo-linked peak limiter acts only inside transitions and their tails, keeping output at **−1 dBFS sample peak** without making every later part of the song quieter because of a loud effect.

#### Rhythm, bass, and gradually growing reverb

There is **no added echo or beat-repeat delay** in new renders. A diffuse stereo reverb gradually lengthens its decay (RT60) from **0.7 seconds at the start to 3.5 seconds at the end** of the overlap. The renderer blends three filtered stereo impulse responses by weighting the input before convolution. Early sounds excite the short room and later sounds excite the long room, so each reflection finishes naturally. The wet return has a 30 ms pre-delay and is added to the mix at 65% gain.

The reverb takes its audio **before** the main fades, preserving the room as Song 1 drops away. Song 2's send waits for its entry. Known incoming vocals smoothly lower the wet return by 3 dB to preserve clarity.

When the evidence supports a rhythm blend, the renderer finds a clean measured bar within the final 30 seconds before Song 1's selected exit. UMX-HQ must cover the entire bar without sustained vocal activity, and both source and target bars must have regular measured beats. Harmonic/percussive separation reduces pitched material, and WSOLA fits the short percussion phrase to Song 2's bar within ±12%. If the incoming singer would interrupt the first full bar, the engine skips this layer. Otherwise it starts on an incoming downbeat, repeats beneath Song 2 at a noticeable level, and fades out during the final quarter. Missing vocal coverage, unreliable beats, insufficient percussion, or a larger tempo mismatch produces an explicit fallback reason. The renderer never invents a beat grid or loops an unverified vocal phrase.

```mermaid
flowchart LR
  A[Song 1] --> T[Filtered track fades]
  B[Song 2] --> T
  A --> LOW[Existing kick/bass below 180 Hz]
  B --> LOW
  A --> BAR[Covered vocal-free measured bar]
  BAR --> P[Fit percussion to a bar of Song 2]
  T --> MIX[Dry handoff]
  LOW --> MIX
  P --> MIX
  A --> E[Diffuse reverb decay from 0.7 to 3.5 seconds]
  B --> E
  P --> E
  E --> W[Lower the wet layer during incoming vocals]
  MIX --> OUT[Final rendered timeline]
  W --> OUT
```

At the overlap boundary, fresh sends stop while the room rings over Song 2. A six-second fade brings the reverb return to exactly zero. The renderer adds each return to the final timeline separately so earlier reverb never feeds into a later transition. Short final recordings clamp the tail to the remaining duration. The timeline labels the tail and both WAV exports include it.

### AutoMix versus Plain crossfade

| Behavior | AutoMix | Plain crossfade |
| --- | --- | --- |
| Cue selection | Structural exit + pair-scored incoming cue | Track endings and beginnings |
| Length | 5.5–16 seconds where possible | 6 seconds, shorter for tiny files |
| Beat alignment / WSOLA | Evidence-gated | Never |
| Filters and bass handoff | All AutoMix tiers | No |
| Vocal duck | Model evidence and eligible tiers | No |
| Reverb | Decay grows 0.7 → 3.5 seconds with a six-second fading return and a short entry room | No |
| Rhythm loop | Covered clean percussion bar, measured timing, ±12% loop stretch | No |

Plain mode gives listeners a reference for judging whether the transition improved a specific pairing.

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
  "strategy": "smooth-blend",
  "timing_reason": "A sustained outro drop leaves space for a longer blend.",
  "vocal_selection_reason": "Keep the first sung line. No clear break into a stronger section.",
  "outgoing_start": 208.07,
  "outgoing_end": 220.07,
  "incoming_cue": 11.25,
  "overlap_seconds": 12.0,
  "mix_out_type": "sustained_outro_drop",
  "vocal_evidence": "model",
  "vocal_duck_db": 0,
  "reverb_wet": 0.1,
  "incoming_reverb_wet": 0.2,
  "vocal_entry": 17.25,
  "vocal_entry_source": "automatic",
  "incoming_delay_seconds": 0,
  "incoming_vocal_at": 6.0,
  "incoming_fade_start": 0.25,
  "effect_ramp_seconds": 2.4,
  "gain_envelope": {
    "entry_seconds": 3.0,
    "arrival_seconds": 6.0,
    "arrival_progress": 0.69,
    "outgoing_hold": 0.0
  },
  "bass_crossover_hz": 180,
  "reverb": {"enabled": true, "wet": 0.65, "decay_start_seconds": 0.7, "decay_end_seconds": 3.5, "tail_seconds": 6},
  "rhythm_loop": {"enabled": false, "reason": "No covered instrumental bar with regular measured beats."},
  "timeline_start": 208.07,
  "timeline_end": 220.07,
  "effects_end": 226.07,
  "reasons": ["human-readable planning evidence"]
}
```

Three clocks describe the same transition.

| Clock | Example fields | How to read them |
| --- | --- | --- |
| Source recording | `incoming_cue`, `vocal_entry`, `outgoing_end` | Song 2 plays from 11.25 s in its file, with a vocal at 17.25 s |
| Rendered WAV | `timeline_start`, `timeline_end`, `effects_end` | The overlap runs from 208.07 to 220.07 s and its tail ends at 226.07 s |
| Relative to overlap start | `gain_envelope.entry_seconds`, `incoming_vocal_at`, `bass_handoff_seconds` | The incoming fade begins at 3 s and the new line arrives at 6 s |

`incoming_fade_start` and `gain_envelope.outgoing_hold` are fractions of the overlap. `arrival_progress` controls how far the incoming fade has advanced at its intermediate point. The player uses the same curves as the renderer. `source_resume` and `output_resume` track the return to native tempo for later handoffs. Old saved mixes remain playable. Rebuild to hear the current processing.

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
│   ├── test_envelopes.py     Fade timing and effect onset tests
│   ├── test_inspector.js     Deck gains and inspector compatibility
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

Run the audio and API tests in the same Docker image used by the app.

```sh
docker compose run --rm automix python -m unittest discover -s tests -q
```

Check the playback curves and inspector with the Node.js test runner in Docker.

```sh
docker run --rm -v "${PWD}:/app:ro" -w /app node:22-alpine node --test tests/test_inspector.js
```

Synthetic tests cover cue safety, adaptive overlap length, delayed audio, filter sweeps, vocal collisions, bass continuity, reverb decay, restoration of the source after the tail, rhythm loops, clipping protection and timeline continuity. Listening to real pairs is still required to judge musical quality.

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
