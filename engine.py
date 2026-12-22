"""Offline audio analysis and mixing."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from transition_effects import limit_effect_peak, local_pulse, progressive_reverb, render_rhythm_loop, smoothstep

SR = 44100
VERSION = "analysis-8-vocal-entry-45s"
VOCAL_ACTIVE = .35
MAX_DISCARDED_MUSIC_SECONDS = 12.0
MIN_AUTOMIX_OVERLAP_SECONDS = 5.5


def _effect_ramp(seconds):
    return min(seconds * .25, max(1.5, min(3., seconds * .2)))


def decode(path: Path) -> np.ndarray:
    try:
        info = sf.info(path)
        if info.channels not in (1, 2) or not 0 < info.duration <= 600:
            raise ValueError("Audio must be mono/stereo and between 0 and 10 minutes.")
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise ValueError("The file is not supported, decodable audio.") from exc
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples.")
    if rate != SR:
        common = math.gcd(rate, SR)
        audio = signal.resample_poly(audio, SR // common, rate // common).astype(np.float32)
    return np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio


def peaks(audio: np.ndarray, count: int = 1200) -> list:
    width = max(1, math.ceil(len(audio) / count))
    return [round(float(np.max(np.abs(audio[i:i + width]))), 5)
            for i in range(0, len(audio), width)]


def _audible_seconds(energy: list[float], start: float, end: float) -> float:
    curve = np.asarray(energy, dtype=float)
    if len(curve) == 0:
        return max(0.0, end - start)
    floor = max(1e-5, float(np.quantile(curve, .85)) * .1)
    lo, hi = max(0, round(start * 4)), min(len(curve), round(end * 4))
    return float(np.count_nonzero(curve[lo:hi] > floor) / 4)


def _mix_out_candidates(energy: list[float], content_end: float) -> list[dict]:
    """Find the onset of a sustained final energy drop, not arbitrary quiet gaps."""
    curve = np.asarray(energy, dtype=float)
    end = min(len(curve), round(content_end * 4))
    candidates = []
    floor = max(1e-5, float(np.quantile(curve, .85)) * .25)
    for i in range(max(16, end - 160), end - 24, 4):
        pre = float(np.median(curve[i - 12:i]))
        after = curve[i:end]
        if pre < floor:
            continue
        early = float(np.median(after[:16]))
        if early > pre * .72 or len(after) < 24:
            continue
        # Reject a verse dip that recovers into another full-strength section.
        if np.max(np.convolve(after, np.ones(8) / 8, mode="valid")) > pre * .9:
            continue
        time = i / 4
        discarded = _audible_seconds(energy, time, content_end)
        candidates.append({"time": time, "type": "sustained_outro_drop",
                           "strength": round(1 - early / (pre + 1e-12), 3),
                           "discarded_music_seconds": discarded})
    return candidates


@lru_cache(maxsize=1)
def _model():
    import torch
    from beat_this.inference import Audio2Beats
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return Audio2Beats(checkpoint_path="small0", device="cpu", dbn=False)


def _beats(audio: np.ndarray, progress=None) -> dict:
    """Only measure head and tail; never extrapolate a fictitious full-song grid."""
    from beat_this.inference import Audio2Frames
    model = _model()
    duration = len(audio) / SR
    starts = [0.0]
    if duration > 45:
        starts.append(30.0)
    if duration > 75:
        starts.append(duration - 30.0)
    elif duration > 60:
        starts.append(max(30.0, duration - 30.0))
    starts = sorted(set(starts))
    beats, downbeats, confidences, intervals, local_tempos = [], [], [], [], []
    for i, start in enumerate(starts):
        if progress:
            progress(f"Beat This! analyzing {'head' if i == 0 else 'tail'}")
        chunk_end = min(duration, start + (duration if duration <= 45 else 15 if start == 30 and duration > 75 else 30))
        chunk = audio[round(start * SR):round(chunk_end * SR)]
        logits, down_logits = Audio2Frames.__call__(model, chunk, SR)
        beat, downbeat = model.frames2beats(logits, down_logits)
        beat = np.asarray(beat)
        delta = np.diff(beat)
        valid = delta[(delta >= 60 / 220) & (delta <= 60 / 40)]
        confidence = 0.0
        if len(valid) >= 6:
            median = float(np.median(valid))
            regularity = float(np.mean(np.abs(valid - median) < median * .10))
            positions = np.clip(np.rint(beat * 50).astype(int), 0, len(logits) - 1)
            evidence = float(logits.sigmoid().cpu().numpy()[positions].mean())
            coverage = min(1.0, len(valid) * median / max(1, len(chunk) / SR) / .65)
            confidence = evidence * regularity * coverage
            intervals.extend(valid.tolist())
            local_tempos.append(60 / median)
        confidences.append(confidence)
        beats.extend((beat + start).tolist())
        downbeats.extend((np.asarray(downbeat) + start).tolist())
    stable = not local_tempos or max(local_tempos) / min(local_tempos) <= 1.04
    confidence = min(confidences) if stable else min(.19, min(confidences))
    return {"beats": sorted(set(beats)), "downbeats": sorted(set(downbeats)),
            "bpm": round(60 / float(np.median(intervals)), 2) if intervals else 0.0,
            "beat_confidence": round(confidence, 3), "beat_source": "Beat This! small0 (head/tail)",
            "beat_warning": None if stable else "Head/tail tempos disagree; track may change tempo, so stretching is disabled."}


def analyze(path: Path, cache_dir: Path, progress=None) -> dict:
    path, cache_dir = Path(path), Path(cache_dir)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{VERSION}-{digest}.json"
    if cached.exists():
        try:
            result = json.loads(cached.read_text(encoding="utf-8"))
            return dict(result, cache_hit=True)
        except (ValueError, OSError):
            pass
    audio = decode(path)
    duration = len(audio) / SR
    hop = SR // 4
    energy, heuristic = [], []
    frequencies = np.fft.rfftfreq(hop, 1 / SR)
    voice_band = (frequencies >= 250) & (frequencies <= 4000)
    previous = 0.0
    for start in range(0, len(audio), hop):
        frame = audio[start:start + hop]
        rms = float(np.sqrt(np.mean(frame * frame)))
        energy.append(rms)
        center = frame.mean(axis=1)
        spectrum = np.abs(np.fft.rfft(center, n=hop)) ** 2
        band = spectrum[voice_band] + 1e-15
        band_fraction = float(band.sum() / (spectrum.sum() + 1e-12))
        flatness = float(np.exp(np.log(band).mean()) / band.mean())
        centered = float(np.mean(center ** 2) / (np.mean(frame ** 2) + 1e-12))
        percussive = max(0.0, (rms - previous) / (rms + 1e-8))
        heuristic.append(float(np.clip(band_fraction * centered * (1 - flatness) * (1 - .7 * percussive), 0, 1)))
        previous = rms
    reference = float(np.quantile(energy, .85))
    active = np.flatnonzero(np.asarray(energy) > max(1e-5, reference * .1))
    audible_start = float(active[0] / 4) if len(active) else 0.0
    content_end = min(duration, float((active[-1] + 1) / 4)) if len(active) else duration
    mix_out_candidates = _mix_out_candidates(energy, content_end) if len(active) else []
    try:
        beat = _beats(audio, progress) if reference > 1e-5 and duration >= 8 else {
            "beats": [], "downbeats": [], "bpm": 0.0, "beat_confidence": 0.0,
            "beat_source": "unavailable", "beat_warning": "Silent or very short audio: beat analysis skipped."}
    except Exception as exc:
        logging.getLogger(__name__).exception("Beat This! inference unavailable for %s", path.name)
        beat = {"beats": [], "downbeats": [], "bpm": 0.0, "beat_confidence": 0.0,
                "beat_source": "unavailable", "beat_warning": f"Beat model unavailable ({type(exc).__name__}); safe crossfade used."}
    vocal_cacheable = True
    if reference > 1e-5:
        try:
            from vocal_model import activity_curve
            vocal, vocal_windows, vocal_source, vocal_warning = activity_curve(
                audio, cache_dir.parent / "models" / "umx-hq", len(energy), progress)
        except Exception as exc:
            logging.getLogger(__name__).exception("UMX-HQ inference unavailable for %s", path.name)
            vocal, vocal_windows = heuristic, []
            vocal_source = "DSP heuristic fallback"
            vocal_warning = f"Vocal model unavailable ({type(exc).__name__}); heuristic affects cue ranking only."
            vocal_cacheable = False
    else:
        vocal, vocal_windows = [0.0] * len(energy), []
        vocal_source, vocal_warning = "unavailable", "Silent audio: vocal analysis skipped."
    result = dict(beat, duration=duration, audible_start=audible_start, content_end=content_end,
                  mix_out_candidates=mix_out_candidates,
                  energy=[round(x, 6) for x in energy], vocal=[round(x, 4) for x in vocal],
                  vocal_source=vocal_source, vocal_windows=vocal_windows, vocal_warning=vocal_warning,
                  waveform=peaks(audio), sha256=digest, cache_hit=False)
    # Failed model downloads are retryable; do not turn one outage into a permanent cached fallback.
    if (beat["beat_source"] != "unavailable" or duration < 8 or reference <= 1e-5) and vocal_cacheable:
        temporary = cached.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        temporary.replace(cached)
    return result


def _model_vocals(analysis: dict) -> bool:
    return analysis.get("vocal_source") in ("UMX-HQ ONNX", "test-model")


def _covered(analysis: dict, times: np.ndarray) -> np.ndarray:
    if not _model_vocals(analysis):
        return np.ones(len(times), dtype=bool)
    covered = np.zeros(len(times), dtype=bool)
    for start, end in analysis.get("vocal_windows", []):
        covered |= (times >= start) & (times <= end)
    return covered


def _activity(analysis: dict, times: np.ndarray) -> np.ndarray:
    values = np.asarray(analysis.get("vocal", [0.0]))
    activity = values[np.clip((times * 4).astype(int), 0, len(values) - 1)]
    return np.where(_covered(analysis, times), activity, 0.0)


def _clash(a: dict, b: dict, start: float, cue: float, duration: float, rate: float, delay: float = 0) -> float:
    times = np.arange(0, max(.25, duration), .25)
    audible = times >= max(.25 * duration, delay)
    return float(np.mean(audible & (_activity(a, start + times) >= VOCAL_ACTIVE) &
                         (_activity(b, cue + np.maximum(0, times - delay) * rate) >= VOCAL_ACTIVE)))


def _model_pair_covered(a: dict, b: dict, start: float, cue: float, duration: float, rate: float,
                        delay: float | None = None) -> bool:
    times = np.arange(0, max(.25, duration), .25)
    if delay is not None:
        times = times[(times < duration) & (times >= max(.25 * duration, delay))]
    else:
        # The existing no-phrase search requires evidence across the whole overlap.
        delay = 0.0
    return (_model_vocals(a) and _model_vocals(b) and
            len(times) > 0 and bool(_covered(a, start + times).all()) and
            bool(_covered(b, cue + (times - delay) * rate).all()))


def _safe_outro_exit(a: dict, end: float) -> bool:
    """A cut must leave no unmeasured tail, final word or quiet trailing syllable."""
    if end >= a["content_end"]:
        return end == a["content_end"]
    if _audible_seconds(a.get("energy", []), end, a["content_end"]) > MAX_DISCARDED_MUSIC_SECONDS:
        return False
    if not _model_vocals(a):
        return False
    bins = np.arange(math.floor(end * 4), math.ceil(a["content_end"] * 4)) / 4
    if not _covered(a, bins).all() or np.any(_activity(a, bins) >= VOCAL_ACTIVE):
        return False
    # Protect quiet trailing consonants connected to a detected word, without
    # treating every low-confidence instrumental frame as a new lyric.
    previous = _activity(a, bins[0] - np.arange(1, 5) / 4)
    return not (np.any(previous >= VOCAL_ACTIVE) and _activity(a, bins[:1])[0] >= .18)


def _vocal_section(b: dict) -> tuple[float | None, float, str]:
    """Return the intended onset, earliest safe pre-roll and evidence for the decision."""
    times = np.arange(0, min(45., b["duration"]), .25)
    if not _model_vocals(b) or not _covered(b, times).all():
        return None, 0., "Vocal coverage is incomplete. Use the musical opening."
    voice = _activity(b, times)
    active = np.flatnonzero(voice >= VOCAL_ACTIVE)
    # Two seconds without voice separates sections. Breaths within a verse do not.
    groups = np.split(active, np.flatnonzero(np.diff(active) >= 9) + 1)
    # A few weak hits in an instrumental can resemble a vocal. Preserve short
    # phrases only when the model has strong evidence for at least one syllable.
    groups = [g for g in groups if len(g) >= 8 or (len(g) >= 3 and voice[g].max() >= .65)]
    if not groups:
        return None, 0., "No clear sung line in the opening. Use beat and energy evidence."
    energy = np.asarray(b["energy"])
    first = groups[0]

    def onset(group):
        start = int(group[0])
        while start > max(0, group[0] - 4) and voice[start - 1] >= .18:
            start -= 1
        return start / 4

    def evidence(group):
        start = int(group[0])
        density = np.count_nonzero(group < start + 32) / 32
        level = float(np.median(energy[start:start + 32]))
        return density, level

    density, level = evidence(first)
    # Only an isolated opening fragment is eligible. Never seek past a continuous verse.
    if first[0] <= 16 and first[-1] - first[0] < 36:
        for group in groups[1:]:
            if group[0] - first[-1] > 80:
                break
            continuity, strength = evidence(group)
            if continuity >= .6 and (strength >= 1.25 * max(1e-5, level) or
                                     (continuity >= density + .35 and strength >= level)):
                return (onset(group), (int(first[-1]) + 1) / 4,
                        "An isolated opening vocal gives way to a break and a stronger sustained section.")
            if len(group) >= 8:
                break
    return onset(first), 0., "Keep the first sung line. No clear break into a stronger section."


def _vocal_entry_timing(vocal_entry: float, cue: float, overlap: float, rate: float, target: float):
    lead = (vocal_entry - cue) / rate
    delay = max(0., target * overlap - lead)
    return delay, delay + lead


def _profile(a, b, vocal, ratio, reliable):
    """Use local intensity and the final phrase, independently of the stretch tier."""
    end = a["content_end"]
    times = np.arange(max(0, end - 8), end, .25)
    voice = _model_vocals(a) and _covered(a, times).all() and np.any(_activity(a, times) >= VOCAL_ACTIVE)
    incoming = vocal if vocal is not None else b["audible_start"]
    outgoing_pulse = local_pulse(a, end - 12, end)
    incoming_pulse = local_pulse(b, max(0., incoming - 4), incoming + 8)
    if outgoing_pulse and incoming_pulse:
        relative = incoming_pulse / outgoing_pulse
        ratio = min((relative / 2, relative, 2 * relative), key=lambda value: abs(value - 1))
    i, j = round(end * 4), round(incoming * 4)
    tail = np.asarray(a["energy"][max(0, i - 16):max(i, 1)])
    head = np.asarray(b["energy"][j:j + 16])
    level = float(np.median(head)) / max(.0001, float(np.median(tail))) if len(head) and len(tail) else 1.
    if not reliable:
        return ("vocal-handoff" if vocal is not None else "smooth-blend", 8.,
                "Uncertain beat evidence favors a conservative fade.")
    if vocal is not None and incoming < 3:
        return "vocal-handoff", 7., "A singer enters immediately. Preserve the first syllable."
    if a.get("mix_out_candidates") and (not voice or vocal is None or
                                        not np.any(_activity(a, times[-12:]) >= VOCAL_ACTIVE)):
        return "smooth-blend", 14., "A sustained outro drop leaves space for a longer blend."
    if ratio < .9 or level > 1.65:
        return "energy-bridge", 11., "The incoming pulse or level rises sharply. Introduce its rhythm gradually."
    if vocal is not None and voice:
        return "vocal-handoff", 7., "Leave room for the last phrase and bring in the new line late."
    return "smooth-blend", 10., "Blend the outgoing music into the new opening over a measured phrase."


def _exit_windows(a, duration, grid):
    """Consider the intact ending and safe, measured alternatives near a late energy drop."""
    end = a["content_end"]
    full = max(0., end - duration)
    yield full, None
    anchors = a.get("mix_out_candidates", [])
    for start in reversed(a.get("downbeats", []) if grid else []):
        cut = start + duration
        if cut < end - 32:
            break
        if cut >= end or start < a["audible_start"]:
            continue
        anchor = next((p for p in anchors if p["time"] - .5 <= cut and start <= p["time"] + 4), None)
        if (anchor or cut >= end - 2.5) and _safe_outro_exit(a, cut):
            yield start, anchor


def _entries(b, vocal, floor, duration, rate, strategy, grid):
    """Enumerate measured entries plus exact unquantized alternatives where needed."""
    beats = b.get("downbeats", []) if grid else []
    if vocal is None:
        start = b["audible_start"]
        last = min(start + 12, b["content_end"] - duration * rate - 3)
        for cue in sorted({start, *(t for t in beats if start <= t <= last)}):
            yield cue, 0., None, 0.
        return
    preferred = {"vocal-handoff": .72, "energy-bridge": .68, "smooth-blend": .5}[strategy]
    for target in sorted({.45, preferred, .6, .8}):
        ideal = max(floor, vocal - target * duration * rate)
        cues = [t for t in beats if floor <= t <= vocal and abs(t - ideal) <= .5]
        for cue in {ideal, *cues}:
            delay, arrival = _vocal_entry_timing(vocal, cue, duration, rate, target)
            if arrival <= .8 * duration + 1e-6:
                yield cue, delay, arrival, abs(arrival / duration - preferred)


def _choose_window(a, b, vocal, floor, tier, rate, strategy, preferred):
    """Jointly rank time windows at 4 Hz. No audio rendering in this search."""
    grid = tier != "safe-crossfade"
    durations = {preferred}
    if not grid and vocal is not None and b["duration"] - vocal < .2 * preferred:
        durations.add(MIN_AUTOMIX_OVERLAP_SECONDS)
    if grid:
        durations.update([5.5, 6., 8., 10., 12., 14., 16.])
        durations.update(round(beats * 60 / a["bpm"], 4) for beats in range(8, 49, 4))
    max_length = min(16., max(1 / SR, a["content_end"] - a["audible_start"]))
    best = None
    for length in sorted(durations):
        if not MIN_AUTOMIX_OVERLAP_SECONDS <= length <= 16:
            continue
        duration = min(length, max_length)
        entries = list(_entries(b, vocal, floor, duration, rate, strategy, grid))
        for start, anchor in _exit_windows(a, duration, grid):
            aligned_out = grid and any(abs(t - start) <= .125 for t in a["downbeats"])
            end = start + duration
            out_penalty = .13 * abs(duration - preferred)
            if anchor:
                out_penalty += .06 * abs(end - anchor["time"]) - 2.5
            else:
                out_penalty += .14 * max(0., a["content_end"] - end)
            for cue, delay, arrival, deviation in entries:
                aligned = aligned_out and any(abs(t - cue) <= .125 for t in b["downbeats"])
                speed = rate if aligned else 1.
                if not aligned and rate != 1 and arrival is not None:
                    # Recompute at the actual speed, including any silent pre-roll.
                    delay, arrival = _vocal_entry_timing(vocal, cue, duration, speed, arrival / duration)
                    if arrival > .8 * duration + 1e-6:
                        continue
                limit = b["content_end"] if vocal is None else b["duration"]
                if cue + (duration - delay) * speed > limit + 1e-6:
                    continue
                score = out_penalty + deviation * 2.5 - .38 * aligned
                if best and score > best[0] and vocal is not None:
                    continue
                clash = _clash(a, b, start, cue, duration, speed, delay)
                if _model_pair_covered(a, b, start, cue, duration, speed, delay):
                    score += 2 * clash
                    if arrival is not None:
                        line = start + np.arange(arrival, min(duration, arrival + 1.5), .25)
                        score += .95 * float(np.mean(_activity(a, line) >= VOCAL_ACTIVE))
                if arrival is None:
                    at = round(cue * 4)
                    energy = b["energy"]
                    before = float(np.mean(energy[max(0, at - 8):max(1, at)]))
                    after = float(np.mean(energy[at:at + 8]))
                    score += .02 * (cue - b["audible_start"]) - .6 * (after - before) / max(after, before, 1e-6)
                if best is None or score < best[0]:
                    best = score, start, duration, cue, delay, arrival, speed, aligned, anchor
    if best is None:
        # A short file or a manual cue at the very end can exhaust the incoming audio.
        cue = b["audible_start"]
        remaining = b["content_end"] - cue if vocal is None else 2 * (b["duration"] - vocal)
        duration = min(max_length, preferred, max(1 / SR, remaining))
        if vocal is not None:
            cue = max(floor, vocal - .5 * duration)
            delay, arrival = _vocal_entry_timing(vocal, cue, duration, 1., .5)
        else:
            delay, arrival = 0., None
        return a["content_end"] - duration, duration, cue, delay, arrival, 1., False, None
    return best[1:]


def plan_transition(a: dict, b: dict, mode: str = "automix", vocal_entry_override: float | None = None) -> dict:
    plain = mode == "plain"
    ca, cb = a["beat_confidence"], b["beat_confidence"]
    bpm_a, bpm_b = a["bpm"], b["bpm"]
    short = min(a["duration"], b["duration"]) < 45
    ratios = [bpm_a / (bpm_b * factor) for factor in (.5, 1, 2)] if bpm_a and bpm_b else [1.0]
    ratio = min(ratios, key=lambda value: abs(value - 1))
    reasons = []
    floor, vocal_reason = 0., "Use the listener's timestamp."
    vocal_entry = None if plain else vocal_entry_override
    if not plain and vocal_entry is None:
        vocal_entry, floor, vocal_reason = _vocal_section(b)
    entry_source = "manual" if vocal_entry_override is not None and not plain else "automatic" if vocal_entry is not None else "fallback"
    has_structural_cues = bool(a.get("downbeats") and b.get("downbeats"))
    if plain:
        tier, rate = "plain-crossfade", 1.0
        reasons.append("A/B reference: six-second equal-power fade, full track beginnings.")
    elif short or not (40 <= bpm_a <= 220 and 40 <= bpm_b <= 220) or max(ca, cb) < .15 or not has_structural_cues:
        tier, rate = "safe-crossfade", 1.0
        reasons.append("Short track or insufficient measured beat evidence: conservative crossfade.")
    elif min(ca, cb) >= .55 and abs(ratio - 1) <= .04000001:
        tier, rate = "beatmatched", ratio
        reasons.append("Both measured beat grids are confident; tempo correction is within ±4%.")
    else:
        tier, rate = "dj-assisted", 1.0
        reasons.append("Tempo distance or beat confidence prevents stretching; structural cues and EQ remain available.")
    if not plain:
        reasons.append("Song 1 fades under a 5 kHz-to-250 Hz low-pass; Song 2 rises no earlier than 25% through a 650 Hz low-pass opening to full tone and a short room effect.")
    for item in (a, b):
        if item.get("beat_warning"):
            reasons.append(item["beat_warning"])
        if item.get("vocal_warning"):
            reasons.append(item["vocal_warning"])
    if plain:
        strategy, timing_reason, vocal_reason = "plain", "Equal-power comparison.", ""
        overlap = min(6., min(a["duration"], b["duration"]) / 3)
        end, cue, delay, entry_at, outro = a["duration"], 0., 0., None, None
        start = end - overlap
    else:
        strategy, preferred, timing_reason = _profile(a, b, vocal_entry, ratio, tier != "safe-crossfade")
        # Convert lists once for the small 4 Hz candidate search. Keep cached records JSON-safe.
        def curves(track):
            return dict(track, energy=np.asarray(track["energy"]), vocal=np.asarray(track["vocal"]))

        start, overlap, cue, delay, entry_at, rate, aligned, outro = _choose_window(
            curves(a), curves(b), vocal_entry, floor, tier, rate, strategy, preferred)
        end = start + overlap
        if not aligned:
            tier = "safe-crossfade"
            reasons[0] = "No reliable aligned grid at the selected cues. Preserve the original tempo."
        if overlap < MIN_AUTOMIX_OVERLAP_SECONDS:
            reasons.append("Selected audio is shorter than 5.5 seconds. Fit the available music.")
        if outro:
            reasons.append("The outro drops in energy and the remaining tail is safe to skip.")
        if vocal_entry is not None:
            reasons.append(f"Bring the selected line at {vocal_entry:.2f}s into the mix at {entry_at:.2f}s.")
    clash = _clash(a, b, start, cue, overlap, rate, delay)
    vocal_evidence = ("model" if _model_pair_covered(a, b, start, cue, overlap, rate, delay) else
                      "heuristic" if "heuristic" in (a.get("vocal_source", "") + b.get("vocal_source", "")).lower()
                      else "unavailable")
    vocal_duck_db = (min(6.0, 2.0 + 4.0 * clash)
                     if not plain and tier != "safe-crossfade" and vocal_evidence == "model" and clash > .05 else 0.0)
    bass = overlap * (.64 if strategy == "energy-bridge" else .55)
    nearby = [(t - start) for t in a.get("downbeats", []) if overlap * .35 <= t - start <= overlap * .75]
    if nearby:
        measured = min(nearby, key=lambda t: abs(t - bass))
        if abs(measured - bass) <= min(.5, .1 * overlap):
            bass = measured
    discarded_music = _audible_seconds(a.get("energy", []), end, a["content_end"]) if not plain else 0.0
    reverb_wet = .1 if outro and (tier in ("beatmatched", "dj-assisted") or
                                 (vocal_entry is not None and ca >= .15 and cb >= .15 and
                                  any(abs(t - start) <= .125 for t in a.get("downbeats", [])))) else 0.0
    if reverb_wet:
        reasons.append("A short stereo room tail carries the outgoing outro beneath the new track.")
    return {"strategy": strategy, "effect_ramp_seconds": _effect_ramp(overlap) if not plain else 0.,
            "timing_reason": timing_reason, "vocal_selection_reason": vocal_reason,
            "tier": tier, "outgoing_start": start, "outgoing_end": end, "incoming_cue": cue,
            "mix_out_type": outro["type"] if outro else ("full_track_end" if plain else "content_end"),
            "mix_out_anchor": outro["time"] if outro else end,
            "discarded_music_seconds": round(discarded_music, 2), "reverb_wet": reverb_wet,
            "incoming_reverb_wet": .2 if not plain else 0.0,
            "reverb_tail_seconds": .7 if reverb_wet else 0.0,
            "overlap_seconds": overlap, "overlap_beats": overlap * bpm_a / 60 if bpm_a else 0,
            "incoming_playback_rate": rate, "bass_handoff_seconds": bass, "vocal_overlap": clash,
            "vocal_duck_db": round(vocal_duck_db, 2), "vocal_evidence": vocal_evidence,
            "vocal_entry": vocal_entry, "vocal_entry_source": entry_source,
            "incoming_delay_seconds": delay, "incoming_vocal_at": entry_at,
            "incoming_fade_start": .25 if not plain else 0.0,
            "bass_crossover_hz": 180 if not plain else 0,
            "reverb": {"enabled": not plain, "wet": .65, "decay_start_seconds": .7,
                       "decay_end_seconds": 3.5, "tail_seconds": 6.0,
                       "vocal_duck_db": 3 if _model_vocals(b) and not plain else 0},
            "confidence": min(ca, cb), "reasons": reasons}


def stretch_intro(audio: np.ndarray, rate: float, overlap: float) -> tuple[np.ndarray, dict]:
    """WSOLA at transition tempo, 2s rate ramp, then waveform-aligned original audio."""
    if abs(rate - 1) < 1e-5:
        return audio, {"source_resume": 0.0, "output_resume": 0.0, "rate_ramp_seconds": 0.0}
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    tsm = wsola(channels=2, speed=rate, frame_length=2048, synthesis_hop=512)
    reader, writer = ArrayReader(audio.T), ArrayWriter(channels=2)
    target = round(min(overlap + 2.0, len(audio) / SR - .2) * SR)
    written, consumed_nominal = 0, 0.0
    while written < target:
        time = written / SR
        current_rate = rate + (1 - rate) * np.clip((time - overlap) / 2.0, 0, 1)
        # AudioTSM uses integer analysis hops; account for the actual quantized ratio.
        effective = int(512 * current_rate) / 512
        tsm.set_speed(current_rate)
        tsm.read_from(reader)
        count, _ = tsm.write_to(writer)
        written += count
        consumed_nominal += count * effective
        if reader.empty and count == 0:
            break
    rendered = writer.data.T.copy()
    if len(rendered) < 2048:
        raise ValueError("Track too short for tempo correction.")
    cross = 1024
    expected = round(consumed_nominal) - cross
    left, right = max(0, expected - 4096), min(len(audio) - cross, expected + 4096)
    template = rendered[-cross:].mean(axis=1)
    search = audio[left:right + cross].mean(axis=1)
    correlation = signal.correlate(search, template, mode="valid", method="fft")
    energy = signal.convolve(search ** 2, np.ones(cross), mode="valid", method="fft")
    match = left + int(np.argmax(correlation / np.sqrt(np.maximum(energy, 1e-12))))
    blend = np.linspace(0, 1, cross, dtype=np.float32)[:, None]
    rendered[-cross:] = rendered[-cross:] * (1 - blend) + audio[match:match + cross] * blend
    resumed = match + cross
    return np.concatenate((rendered, audio[resumed:])), {
        "source_resume": resumed / SR, "output_resume": len(rendered) / SR,
        "rate_ramp_seconds": 2.0}


def _filter_sweep(audio: np.ndarray, cutoffs: list[float], kind: str, progress=None) -> np.ndarray:
    """Crossfade adjacent fixed filters: continuously moving tone without coefficient jumps."""
    position = (np.linspace(0, len(cutoffs) - 1, len(audio), dtype=np.float32)
                if progress is None else progress * (len(cutoffs) - 1))
    result = np.zeros_like(audio)
    for i, cutoff in enumerate(cutoffs):
        # Sweeps are monotone. Keep filter history but skip the zero-weight tail.
        lo, hi = np.searchsorted(position, (i - 1, i + 1))
        if hi <= lo:
            continue
        filtered = signal.sosfilt(signal.butter(4, cutoff, btype=kind, fs=SR, output="sos"), audio[:hi], axis=0)
        weight = (1 - np.abs(position[lo:hi] - i))[:, None]
        result[lo:hi] += (filtered[lo:] * weight).astype(np.float32)
    return result


def _handoff(a: dict, b: dict, plan: dict) -> dict:
    """Choose one arrival using the final rendered cue, delay and overlap."""
    overlap = plan["overlap_seconds"]
    cue, rate = plan["incoming_cue"], plan["incoming_playback_rate"]
    delay = plan["incoming_delay_seconds"]
    entry = max(.25 * overlap, plan["incoming_audible_at"])
    vocal = plan["incoming_vocal_at"]
    fallback = {"event": "fade", "reason": "No reliable arrival with room for a smooth handoff."}
    if overlap < 4 or (vocal is None and entry + .75 > .75 * overlap):
        return fallback
    if vocal is not None and not (max(.25 * overlap + .75, entry - 1 / SR) <= vocal <= .8 * overlap + 1 / SR):
        return fallback

    lo = cue + max(0, entry - delay) * rate
    hi = cue + max(0, overlap - delay) * rate
    regular = local_pulse(b, lo, hi, rate) is not None
    beats = [delay + (t - cue) / rate for t in b.get("downbeats", []) if lo <= t <= hi]
    valid = [t for t in beats if entry + .75 <= t <= .75 * overlap]
    if vocal is not None:
        relative = np.arange(vocal, min(vocal + 1, overlap), .25)
        first_line = plan["outgoing_start"] + relative
        clash = (_model_vocals(a) and _model_vocals(b) and _covered(a, first_line).all()
                 and _covered(b, cue + (relative - delay) * rate).all()
                 and np.any((_activity(a, first_line) >= VOCAL_ACTIVE)
                            & (_activity(b, cue + (relative - delay) * rate) >= VOCAL_ACTIVE)))
        # Let the outgoing line resolve before giving the new singer the whole midrange.
        target = {"energy-bridge": .56, "vocal-handoff": .64}.get(plan.get("strategy"), .69)
        if clash:
            target -= .08
        result = {"event": "vocal", "at_seconds": vocal, "reason": "Open the incoming track for the selected vocal line.",
                  "entry_progress_at_arrival": target, "outgoing_vocal_duck_db": 3.0 if clash else 0.0}
        before = [t for t in valid if vocal - 1 <= t <= vocal]
        if regular and before:
            result["bass_anchor_seconds"] = max(before)
        return result

    if regular and valid:
        arrival = min(valid, key=lambda t: abs(t - .55 * overlap))
        return {"event": "beat", "at_seconds": arrival, "bass_anchor_seconds": arrival,
                "reason": "Exchange bass on a measured incoming downbeat."}

    energy = np.asarray(b.get("energy", []))
    rises = []
    for index in range(max(4, math.ceil(lo * 4)), min(len(energy) - 3, math.floor(hi * 4) + 1)):
        at = delay + (index / 4 - cue) / rate
        if entry + .75 <= at <= .75 * overlap:
            before = float(np.median(energy[index - 4:index]))
            after = float(np.median(energy[index:index + 4]))
            if after >= max(1e-4, 1.5 * before):
                rises.append(((after - before) / after, -abs(at - .55 * overlap), at))
    if rises:
        return {"event": "energy", "at_seconds": max(rises)[2], "entry_progress_at_arrival": .65,
                "reason": "Open the incoming track as its energy rises."}
    return fallback


def _vocal_focus(times: np.ndarray, arrival: float) -> np.ndarray:
    return np.minimum(smoothstep((times - arrival + .5) / .5),
                      smoothstep((arrival + 1.75 - times) / .75))


def _gain_envelope(plan: dict, seconds: float) -> dict:
    """Use the same two smooth ramps for the rendered signal and inspector."""
    strategy = plan.get("strategy")
    hold = {"vocal-handoff": .15, "energy-bridge": .08}.get(strategy, 0.)
    start = min(seconds, max(.25 * seconds, plan.get("incoming_audible_at", 0),
                             plan.get("incoming_delay_seconds", 0)))
    event = plan.get("handoff", {})
    # With no anchored arrival, ease into the middle of the usable incoming audio.
    arrival = start + .47 * (seconds - start)
    progress = .46 if strategy == "energy-bridge" else .54
    if "entry_progress_at_arrival" in event:
        arrival = event["at_seconds"]
        progress = event["entry_progress_at_arrival"]
        # A singer at sample zero leaves no lead-in. Keep the first syllable with
        # a short de-click, then finish opening the filter over the rest of the mix.
        if arrival - start < .35:
            arrival = max(start + .025, arrival)
            progress = min(progress, .5)
    return {"entry_seconds": start, "arrival_seconds": min(seconds, arrival),
            "arrival_progress": progress if arrival < seconds else 1., "outgoing_hold": hold}


def blend_audio(outgoing: np.ndarray, incoming: np.ndarray, plan: dict, *, return_decks=False):
    n = min(len(outgoing), len(incoming))
    outgoing, incoming = outgoing[:n], incoming[:n]
    x = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    handoff = plan.get("handoff", {})
    exit_progress = x
    if plan["tier"] != "plain-crossfade":
        seconds = plan.get("overlap_seconds", n / SR)
        ramp = plan.get("effect_ramp_seconds", _effect_ramp(seconds))
        envelope = plan["gain_envelope"] = _gain_envelope(plan, seconds)
        available = envelope["entry_seconds"]
        arrival, target = envelope["arrival_seconds"], envelope["arrival_progress"]
        hold = envelope["outgoing_hold"]
        exit_progress = smoothstep((x - hold) / (1 - hold))
        out_wet = smoothstep(x * seconds / ramp)
        sweep = exit_progress[:, 0] if hold else x[:, 0]
        if plan.get("strategy") == "vocal-handoff":
            # Close the vocal band later so the last words retain consonants.
            sweep = sweep ** 2
        outgoing = outgoing * (1 - out_wet) + _filter_sweep(outgoing, [5000, 2000, 700, 250], "lowpass", sweep) * out_wet
        entry = target * smoothstep((x * seconds - available) / max(1 / SR, arrival - available))
        entry += (1 - target) * smoothstep((x * seconds - arrival) / max(1 / SR, seconds - arrival))
        entry_sample = min(n, round(n * available / seconds))
        tone = entry[entry_sample:]
        if handoff.get("event") == "vocal" and arrival - available < .35:
            # A consonant right at the cue needs the upper midrange before full level.
            tone = tone * (1.8 - .8 * tone)
        incoming = incoming.copy()
        incoming[:entry_sample] = 0
        if entry_sample < n:
            filtered = _filter_sweep(incoming[entry_sample:], [650, 1800, 5500, 18000], "lowpass", tone[:, 0])
            incoming[entry_sample:] = filtered * (1 - tone) + incoming[entry_sample:] * tone
        if plan.get("incoming_reverb_wet", 0):
            vocal_at = plan.get("incoming_vocal_at")
            clear_at = max(0.0, vocal_at - .25) if vocal_at is not None else seconds * .5
            incoming += _reverb_send(incoming, plan["incoming_reverb_wet"], clear_at, ramp, available)[:n]
    if plan["tier"] in ("beatmatched", "dj-assisted") and not plan.get("bass_crossover_hz"):
        low = signal.butter(2, 200, fs=SR, output="sos")
        a_low = signal.sosfilt(low, outgoing, axis=0).astype(np.float32)
        b_low = signal.sosfilt(low, incoming, axis=0).astype(np.float32)
        bass_center = plan["bass_handoff_seconds"] / plan["overlap_seconds"]
        bass_gain = np.clip((x - bass_center + .1) / .2, 0, 1)
        # Smooth bass exchange while preserving the exact full-band signal at both endpoints.
        outgoing = outgoing - a_low * bass_gain
        incoming = incoming - b_low * (1 - bass_gain)
    base_duck = plan.get("vocal_duck_db", 0) if plan["tier"] in ("beatmatched", "dj-assisted") else 0
    lead_duck = handoff.get("outgoing_vocal_duck_db", 0)
    if base_duck or lead_duck:
        middle = signal.butter(2, [250, 4000], btype="bandpass", fs=SR, output="sos")
        a_mid = signal.sosfilt(middle, outgoing, axis=0).astype(np.float32)
        focus = _vocal_focus(x * seconds, handoff["at_seconds"]) if handoff.get("event") == "vocal" else 0
        depth = 1 - 10 ** (-base_duck / 20)
        outgoing_depth = depth * np.sin(np.pi * x) * x
        outgoing_depth = 1 - (1 - outgoing_depth) * (1 - (1 - 10 ** (-lead_duck / 20)) * focus)
        outgoing -= a_mid * outgoing_depth
        if base_duck:
            b_mid = signal.sosfilt(middle, incoming, axis=0).astype(np.float32)
            incoming -= b_mid * (depth * np.sin(np.pi * x) * (1 - x) * (1 - focus))
    incoming_gain = np.sin(entry * np.pi / 2) ** .8 if plan["tier"] != "plain-crossfade" else np.sin(x * np.pi / 2)
    outgoing_gain = np.cos(exit_progress * np.pi / 2)
    if plan["tier"] != "plain-crossfade" and plan.get("bass_crossover_hz"):
        low = signal.butter(2, plan["bass_crossover_hz"], fs=SR, output="sos")
        a_low = signal.sosfiltfilt(low, outgoing, axis=0, padlen=min(12, n - 1)).astype(np.float32)
        b_low = signal.sosfiltfilt(low, incoming, axis=0, padlen=min(12, n - 1)).astype(np.float32)
        anchor = handoff.get("bass_anchor_seconds")
        if anchor is not None:
            probe = b_low[max(0, round((anchor - .15) * SR)):round((anchor + .15) * SR)]
            if anchor < available + .05 * seconds or not len(probe) or np.sqrt(np.mean(probe ** 2)) < .005:
                handoff.pop("bass_anchor_seconds")
                anchor = None
                if handoff.get("event") == "beat":
                    handoff.clear()
                    handoff.update(event="fade", reason="Incoming bass is too weak or late for a beat-led exchange.")
        center = max(anchor if anchor is not None else plan["bass_handoff_seconds"], available + .05 * seconds)
        radius = seconds * (.15 if plan.get("strategy") == "energy-bridge" else .1)
        end = min(seconds, center + radius)
        start = max(0., min(end - 1 / SR, max(available, center - radius)))
        bass = smoothstep((x * seconds - start) / max(1 / SR, end - start))
        plan.update(bass_handoff_start_seconds=start, bass_handoff_end_seconds=end)
        body = out_wet * smoothstep((1 - x) * seconds / ramp)
        a_body = a_low + body * (1.6 * np.tanh(1.8 * a_low) / 1.8 - a_low)
        b_body = b_low + body * (1.6 * np.tanh(1.8 * b_low) / 1.8 - b_low)
        outgoing = (outgoing - a_low) * outgoing_gain + a_body * np.cos(bass * np.pi / 2)
        incoming = (incoming - b_low) * incoming_gain + b_body * np.sin(bass * np.pi / 2)
    else:
        outgoing = outgoing * outgoing_gain
        incoming = incoming * incoming_gain
    return (outgoing, incoming) if return_decks else outgoing + incoming


def _reverb_vocal_gain(analysis: dict, plan: dict, frames: int) -> np.ndarray:
    """Duck only the wet return, using a small control-rate envelope rather than audio-rate Python."""
    depth = plan["reverb"]["vocal_duck_db"]
    if not depth:
        return np.ones(frames, np.float32)
    times = np.arange(math.ceil(frames / SR * 100) + 1) / 100
    delay, overlap = plan["incoming_delay_seconds"], plan["overlap_seconds"]
    if plan["source_resume"]:
        positions = np.interp(times, [delay, delay + overlap, plan["output_resume"]],
                              [0, overlap * plan["incoming_playback_rate"], plan["source_resume"]])
        after = times >= plan["output_resume"]
        positions[after] = plan["source_resume"] + times[after] - plan["output_resume"]
    else:
        positions = np.maximum(0, times - delay)
    active = (_activity(analysis, plan["incoming_cue"] + positions) >= VOCAL_ACTIVE) & (times >= delay)
    targets = np.where(active, 10 ** (-depth / 20), 1.0)
    if plan.get("handoff", {}).get("event") == "vocal":
        arrival = plan["handoff"]["at_seconds"]
        anticipatory = (times >= arrival - .25) & (times <= arrival + 1)
        targets[anticipatory] = 10 ** (-depth / 20)
    envelope = np.empty_like(targets)
    value = 1.0
    for i, target in enumerate(targets):
        coefficient = math.exp(-.01 / (.08 if target < value else .25))
        value = target + coefficient * (value - target)
        envelope[i] = value
    return np.interp(np.arange(frames) / SR, times, envelope).astype(np.float32)


@lru_cache(maxsize=1)
def _reverb_ir() -> np.ndarray:
    """Deterministic stereo room response: 30 ms pre-delay, 0.7 s decay."""
    rng = np.random.default_rng(3127)
    tail = round(.7 * SR)
    noise = rng.standard_normal((tail, 2)).astype(np.float32)
    band = signal.butter(2, [180, 6500], btype="bandpass", fs=SR, output="sos")
    noise = signal.sosfilt(band, noise, axis=0).astype(np.float32)
    noise *= np.exp(-np.arange(tail, dtype=np.float32)[:, None] / (.18 * SR))
    noise /= np.sqrt(np.sum(noise * noise, axis=0, keepdims=True))
    return np.pad(noise, ((round(.03 * SR), 0), (0, 0)))


def _reverb_send(outgoing: np.ndarray, wet: float, clear_at: float | None = None,
                 ramp_seconds: float = 1.5, start_seconds: float = 0.) -> np.ndarray:
    """Put a quiet room under the handoff, clearing it before incoming vocals."""
    length = len(outgoing)
    result = np.zeros((length + len(_reverb_ir()) - 1, 2), np.float32)
    start = round(start_seconds * SR)
    stop = min(length, round((clear_at if clear_at is not None else length / SR) * SR))
    if stop <= start:
        return result
    source = outgoing[start:min(stop, round(length * .55))]
    if not len(source):
        return result
    send = source * smoothstep(np.arange(len(source), dtype=np.float32)[:, None] / max(1, ramp_seconds * SR))
    rendered = signal.fftconvolve(send, _reverb_ir(), mode="full", axes=0).astype(np.float32)
    result[start:start + len(rendered)] = rendered * wet
    fade = min(round(.35 * SR), stop - start)
    if fade:
        result[stop - fade:stop] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    result[stop:] = 0
    return result


def render_mix(tracks: list[dict], mode: str, output_dir: Path, cache_dir: Path, progress=None) -> dict:
    if mode not in ("automix", "plain") or not 2 <= len(tracks) <= 8:
        raise ValueError("Choose automix/plain and between 2 and 8 tracks.")
    notify = progress or (lambda *args: None)
    analyses = []
    for i, track in enumerate(tracks):
        notify("analyzing", int(i / len(tracks) * 55), f"Analyzing {track['title']} ({i + 1} of {len(tracks)})")
        analyses.append(analyze(Path(track["path"]), cache_dir,
                                lambda msg, i=i: notify("analyzing", int(i / len(tracks) * 55), msg)))
    notify("planning", 55, "Selecting structural cues and transition tiers")
    current = decode(Path(tracks[0]["path"]))
    original_current = current
    source_peak = float(np.max(np.abs(current)))
    segments, transitions = [], []
    effect_beds = []
    timeline = 0.0
    source_offset = 0.0
    track_details = [dict(id=t["id"], title=t["title"], **a) for t, a in zip(tracks, analyses)]
    track_details[0].update(timeline_start=0.0, incoming_cue=0.0, source_resume=0.0, output_resume=0.0)
    for i in range(len(tracks) - 1):
        notify("rendering", 55 + int(i / (len(tracks) - 1) * 35), f"Rendering transition {i + 1} of {len(tracks) - 1}")
        plan = plan_transition(analyses[i], analyses[i + 1], mode, tracks[i + 1].get("vocal_entry_override"))
        # Source positions after the first transition's rate ramp map with slope 1.
        end = round((plan["outgoing_end"] - source_offset) * SR)
        n = round(plan["overlap_seconds"] * SR)
        if end <= 0:
            # A stale or exhausted analysis must never reuse the incoming track as outgoing audio.
            end = 1
            plan["tier"] = "safe-crossfade"
            plan["incoming_playback_rate"] = 1.0
            plan["reverb_wet"] = 0.0
            plan["reverb_tail_seconds"] = 0.0
            plan["mix_out_type"] = "content_end"
            plan["reasons"].append("Audible ending precedes available audio; fading the remaining samples conservatively.")
        end = max(1, min(len(current), end))
        # Plain retains its previous duration policy. Reserve a little music on
        # short middle tracks for their next transition, even after a late cue.
        if mode == "plain":
            n = min(n, max(1, end // 2))
        else:
            n = max(1, min(n, end))
            if i + 2 < len(tracks):
                remaining = analyses[i + 1]["content_end"] - plan["incoming_cue"]
                budget = remaining / plan["incoming_playback_rate"] + plan["incoming_delay_seconds"]
                n = min(n, max(1, round(budget * SR / 2)))
            if n < round(plan["overlap_seconds"] * SR):
                plan.update(tier="safe-crossfade", incoming_playback_rate=1., bass_handoff_seconds=.55 * n / SR)
                if plan["vocal_entry"] is not None:
                    fraction = plan["incoming_vocal_at"] / plan["overlap_seconds"]
                    plan["incoming_cue"] = max(plan["incoming_cue"], plan["vocal_entry"] - fraction * n / SR)
                plan["timing_reason"] = "The remaining audio in this queue limits the overlap."
                plan["reasons"] = [plan["timing_reason"]]
        incoming_full = decode(Path(tracks[i + 1]["path"]))
        source_peak = max(source_peak, float(np.max(np.abs(incoming_full))))
        # Even a manual timestamp within one sample of EOF must leave audio
        # for both sides of a middle track.
        reserve = int(i + 2 < len(tracks))
        cue_sample = round(plan["incoming_cue"] * SR)
        if cue_sample >= len(incoming_full) - reserve:
            cue_sample = len(incoming_full) - reserve - 1
            plan["incoming_cue"] = cue_sample / SR
        incoming, mapping = stretch_intro(incoming_full[cue_sample:], plan["incoming_playback_rate"], n / SR)
        if plan["vocal_entry"] is not None:
            delay, vocal_at = _vocal_entry_timing(plan["vocal_entry"], plan["incoming_cue"], n / SR,
                                                   plan["incoming_playback_rate"],
                                                   plan["incoming_vocal_at"] / plan["overlap_seconds"])
            delay_samples = round(delay * SR)
            if delay_samples:
                incoming = np.pad(incoming, ((delay_samples, 0), (0, 0)))
            mapping["output_resume"] += delay_samples / SR
            plan["incoming_delay_seconds"] = delay_samples / SR
            plan["incoming_vocal_at"] = min(vocal_at, (n - 1) / SR)
        n = min(n, len(incoming) - reserve)
        start = end - n
        plan["outgoing_start"] = source_offset + start / SR
        plan["outgoing_end"] = source_offset + end / SR
        plan["overlap_beats"] = n / SR * analyses[i]["bpm"] / 60 if analyses[i]["bpm"] else 0.0
        plan["bass_handoff_seconds"] = min(n / SR, plan["bass_handoff_seconds"])
        plan["incoming_audible_at"] = plan["incoming_delay_seconds"] + max(
            0.0, analyses[i + 1]["audible_start"] - plan["incoming_cue"]) / plan["incoming_playback_rate"]
        transition_start = timeline + start / SR
        shortened = n < round(plan["overlap_seconds"] * SR)
        plan.update(index=i, outgoing_title=tracks[i]["title"], incoming_title=tracks[i + 1]["title"],
                    timeline_start=transition_start, timeline_end=transition_start + n / SR,
                    overlap_seconds=n / SR, **mapping)
        if mode == "automix" and shortened:
            a, b = analyses[i:i + 2]
            window = (a, b, plan["outgoing_start"], plan["incoming_cue"], n / SR,
                      plan["incoming_playback_rate"], plan["incoming_delay_seconds"])
            plan["vocal_overlap"] = _clash(*window)
            plan["vocal_duck_db"] = 0.
            if _model_pair_covered(*window):
                plan["vocal_evidence"] = "model"
            elif plan["vocal_evidence"] == "model":
                plan["vocal_evidence"] = "unavailable"
        if mode == "automix":
            plan["effect_ramp_seconds"] = _effect_ramp(n / SR)
            plan["handoff"] = _handoff(analyses[i], analyses[i + 1], plan)
        outgoing_deck, incoming_deck = blend_audio(current[start:end], incoming[:n], plan, return_decks=True)
        blended = outgoing_deck + incoming_deck
        next_audio = incoming[n:]
        if plan["reverb"]["enabled"]:
            rhythm = render_rhythm_loop(original_current, analyses[i], analyses[i + 1], plan)
            blended += rhythm
            settings = plan["reverb"]
            progress = np.linspace(0, 1, n, dtype=np.float32)[:, None]
            ramp = plan["effect_ramp_seconds"]
            entry = plan["gain_envelope"]["entry_seconds"]
            outgoing_send = current[start:end] * (1 - .65 * smoothstep((progress - .65) / .35))
            incoming_send = incoming[:n] * smoothstep((progress * (n / SR) - entry) / ramp)
            wet = progressive_reverb(outgoing_send + incoming_send + rhythm, wet=settings["wet"],
                                     decay_start_seconds=settings["decay_start_seconds"],
                                     decay_end_seconds=settings["decay_end_seconds"],
                                     tail_seconds=settings["tail_seconds"], ramp_seconds=ramp)
            wet *= _reverb_vocal_gain(analyses[i + 1], plan, len(wet))[:, None]
            effect_beds.append((round(transition_start * SR), wet))
            plan["effects_end"] = plan["timeline_end"] + settings["tail_seconds"]
            plan["reasons"].append("Diffuse stereo reverb grows from a 0.7s to a 3.5s decay through the handoff, then fades to dry over six seconds; no added echo repeats. Vocal timing and the warm bass exchange are preserved.")
        else:
            plan["rhythm_loop"] = {"enabled": False, "reason": "Plain comparison uses no rhythm loop."}
        if plan["reverb_wet"]:
            clear_at = max(0.0, plan["incoming_vocal_at"] - .25) if plan["incoming_vocal_at"] is not None else n / SR
            room = _reverb_send(current[start:end], plan["reverb_wet"], clear_at, plan["effect_ramp_seconds"])
            effect_beds.append((round(transition_start * SR), room))
        segments.extend((current[:start], blended))
        timeline += end / SR
        current = next_audio
        original_current = incoming_full
        source_offset = plan["incoming_cue"] + mapping["source_resume"] - mapping["output_resume"] + n / SR
        track_details[i + 1].update(timeline_start=transition_start, incoming_cue=plan["incoming_cue"], **mapping)
        transitions.append(plan)
    segments.append(current)
    notify("rendering", 94, "Writing audio and waveform")
    audio = np.concatenate(segments)
    ceiling = 10 ** (-1 / 20)
    reference_peak = source_peak if mode == "automix" else float(np.max(np.abs(audio)))
    attenuation = min(1.0, ceiling / max(reference_peak, 1e-12))
    audio *= attenuation
    for offset, bed in effect_beds:
        count = min(len(bed), len(audio) - offset)
        if count > 0:
            audio[offset:offset + count] += bed[:count] * attenuation
    regions = []
    for transition in transitions:
        if "effects_end" in transition:
            transition["effects_end"] = min(len(audio) / SR, transition["effects_end"])
        if mode == "automix":
            start, end = round(transition["timeline_start"] * SR), round(transition.get("effects_end", transition["timeline_end"]) * SR)
            if regions and start <= regions[-1][1]:
                regions[-1] = (regions[-1][0], max(end, regions[-1][1]))
            else:
                regions.append((start, end))
    effect_reduction = 0.0
    for start, end in regions:
        audio[start:end], reduction = limit_effect_peak(audio[start:end], ceiling)
        effect_reduction = max(effect_reduction, reduction)
    peak = float(np.max(np.abs(audio)))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(output_dir / "mix.wav", audio, SR, subtype="PCM_24")
    result = {"mode": mode, "duration": len(audio) / SR, "sample_rate": SR,
              "tracks": track_details, "transitions": transitions, "waveform": peaks(audio, 1800),
              "peak_dbfs": round(20 * math.log10(max(peak, 1e-12)), 3),
              "analysis_cache_hits": sum(a["cache_hit"] for a in analyses),
              "effect_peak_reduction_db": round(effect_reduction, 3),
              "gain_reduction_db": round(-20 * math.log10(attenuation), 3)}
    (output_dir / "plan.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    notify("complete", 100, "Mix ready")
    return result
