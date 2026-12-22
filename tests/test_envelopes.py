import unittest

import numpy as np

import engine


def tone(frequency):
    t = np.arange(6 * engine.SR) / engine.SR
    wave = .12 * np.cos(2 * np.pi * frequency * t)
    return np.repeat(wave[:, None], 2, axis=1).astype(np.float32)


def plan(**changes):
    return dict({"tier": "safe-crossfade", "strategy": "vocal-handoff", "overlap_seconds": 6,
                 "effect_ramp_seconds": 1.5, "bass_handoff_seconds": 3.3, "bass_crossover_hz": 180},
                **changes)


class EnvelopeTests(unittest.TestCase):
    def test_single_sample_handoff_preserves_outgoing_and_bounds_bass(self):
        dry = np.array([[.1, -.2]], dtype=np.float32)
        for delay in (0., 1 / engine.SR):
            timing = plan(overlap_seconds=1 / engine.SR, bass_handoff_seconds=.55 / engine.SR,
                          incoming_delay_seconds=delay, incoming_audible_at=delay)
            first, second = engine.blend_audio(dry, -dry, timing, return_decks=True)
            self.assertGreaterEqual(timing["bass_handoff_start_seconds"], 0)
            np.testing.assert_allclose(first, dry, atol=1e-7)
            np.testing.assert_array_equal(second, 0.)

    def test_filter_and_bass_ease_in_from_untouched_audio(self):
        dry = tone(70) + tone(8200)
        deck = engine.blend_audio(dry, np.zeros_like(dry), plan())
        np.testing.assert_allclose(deck[0], dry[0], atol=1e-7)
        first = slice(0, engine.SR // 8)
        later = slice(engine.SR, 2 * engine.SR)
        self.assertLess(np.linalg.norm(deck[first] - dry[first]), .025 * np.linalg.norm(dry[first]))
        self.assertGreater(np.linalg.norm(deck[later] - dry[later]), .3 * np.linalg.norm(dry[later]))

    def test_gain_and_filter_cannot_advance_through_delayed_audio(self):
        # Feed a tone even during the nominal silence to detect early leakage.
        dry = tone(800)
        timing = plan(incoming_delay_seconds=2.5, incoming_audible_at=3., incoming_reverb_wet=.2,
                      incoming_vocal_at=4.5, handoff={"event": "vocal", "at_seconds": 4.5,
                                                      "entry_progress_at_arrival": .64})
        deck = engine.blend_audio(np.zeros_like(dry), dry, timing)
        self.assertEqual(timing["gain_envelope"]["entry_seconds"], 3.)
        self.assertFalse(np.any(deck[:3 * engine.SR]))
        self.assertLess(np.max(np.abs(deck[3 * engine.SR:3 * engine.SR + 1000])), .002)
        np.testing.assert_allclose(deck[-1], dry[-1], atol=1e-7)

    def test_vocal_on_first_sample_stays_intelligible_without_a_step(self):
        dry = tone(2200)
        timing = plan(incoming_delay_seconds=4.8, incoming_audible_at=4.8, incoming_vocal_at=4.8,
                      incoming_reverb_wet=.2, handoff={"event": "vocal", "at_seconds": 4.8,
                                                       "entry_progress_at_arrival": .64})
        deck = engine.blend_audio(np.zeros_like(dry), dry, timing)
        onset = round(4.8 * engine.SR)
        self.assertFalse(np.any(deck[:onset]))
        self.assertLess(np.max(np.abs(deck[onset])), 1e-5)
        syllable = slice(onset + round(.03 * engine.SR), onset + round(.12 * engine.SR))
        self.assertGreater(np.linalg.norm(deck[syllable]), .5 * np.linalg.norm(dry[syllable]))

    def test_strategy_shapes_outgoing_voice_and_bass_transfer(self):
        dry = tone(2600)
        levels = {}
        for strategy in ("smooth-blend", "energy-bridge", "vocal-handoff"):
            timing = plan(strategy=strategy)
            first, _ = engine.blend_audio(dry, dry, timing, return_decks=True)
            width = timing["bass_handoff_end_seconds"] - timing["bass_handoff_start_seconds"]
            self.assertAlmostEqual(width, 1.8 if strategy == "energy-bridge" else 1.2)
            levels[strategy] = np.linalg.norm(first[2 * engine.SR:3 * engine.SR])
        self.assertGreater(levels["vocal-handoff"], 2 * levels["smooth-blend"])
