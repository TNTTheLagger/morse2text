import queue
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmark_live import weighted_signal
from morse_gen import generate_morse_sample
from train_morse import LiveDecoder, resample_audio_fft


def transcripts(events):
    rows = {}
    for kind, value in events:
        if kind == "text":
            key, text = value
            rows[key] = rows.get(key, "") + text
    return {key: text.strip() for key, text in rows.items()}


class LiveDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint = Path(__file__).with_name("morse_128x16V2.pt")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.decoder = LiveDecoder(checkpoint, "cpu")

    def decode(self, audio, block_size=733):
        events = queue.Queue()

        def blocks(rate):
            self.assertEqual(rate, 8000)
            for i in range(0, len(audio), block_size):
                yield audio[i:i + block_size]

        self.decoder.decode(blocks, events)
        return list(events.queue)

    def test_parallel_transcripts(self):
        transmissions = [
            ("HELLO WORLD", 513, 18, 0.4),
            ("CQ CQ TEST", 790, 24, 0.2),
            ("SOS SOS", 962, 20, 0.3),
        ]
        signals = [
            generate_morse_sample(message, pitch=hz, speed=wpm, noise_type="none",
                                  seed=1)[0] * gain
            for message, hz, wpm, gain in transmissions
        ]
        length = max(map(len, signals))
        mix = sum(np.pad(signal, (0, length - len(signal))) for signal in signals)
        mix += np.random.default_rng(42).normal(0, 0.02, length)
        events = self.decode(np.pad(mix, (0, 4 * 8000)))
        frequencies, expired = {}, set()
        for kind, value in events:
            if kind == "frequency":
                key, hz = value
                frequencies[key] = hz
            elif kind == "inactive":
                expired.add(value)
        self.assertEqual(len(frequencies), 3)
        self.assertEqual(expired, set(frequencies))
        for message, hz, _, _ in transmissions:
            key = min(frequencies, key=lambda k: abs(hz - frequencies[k]))
            self.assertAlmostEqual(frequencies[key], hz, delta=5)
            self.assertEqual(transcripts(events)[key], message)

    def test_fast_noisy_signal_above_original_passband(self):
        audio, _ = generate_morse_sample(
            "CQ DX K7ABC TEST", pitch=1274, speed=65, noise_intensity=0, seed=3,
            sample_rate=12000,
        )
        events = self.decode(resample_audio_fft(audio, 12000, 8000))
        frequencies = [data[1] for kind, data in events if kind == "frequency"]
        self.assertAlmostEqual(np.median(frequencies), 1274, delta=3)
        self.assertEqual(transcripts(events), {1: "CQ DX K7ABC TEST"})

    def test_six_fast_stations(self):
        stations = {215: "JACK", 499: "K1AB", 745: "TEST", 1021: "599", 1388: "EU7A", 1956: "SOS"}
        signals = [
            generate_morse_sample(f"CQ DX {word} TU", pitch=hz, speed=66 + i, speed_deviation=True,
                                  noise_type="none", seed=i)[0] * 0.145
            for i, (hz, word) in enumerate(stations.items())
        ]
        length = max(map(len, signals))
        audio = sum(np.pad(signal, (0, length - len(signal))) for signal in signals)
        rows = sorted(self.decoder.transcribe(audio), key=lambda row: row.hz)
        self.assertEqual(len(rows), len(stations))
        for row, (hz, word) in zip(rows, stations.items()):
            self.assertAlmostEqual(row.hz, hz, delta=3)
            self.assertEqual(row.text, f"CQ DX {word} TU")

    def test_synchronous_channels_give_way_to_new_caller(self):
        # Identical messages and phases produce mirror peaks. These are six
        # real carriers and all six must finish before the next caller is lost.
        pitches = [440 + 210 * i for i in range(6)]
        group = sum(
            0.15 * generate_morse_sample("CQ", pitch=hz, speed=48, noise_type="none", seed=7)[0]
            for hz in pitches
        )
        caller, _ = generate_morse_sample("K1ABC", pitch=1870, speed=58, noise_type="none", seed=7)
        audio = np.concatenate((group, np.zeros(3200, np.float32), caller))
        rows = self.decoder.transcribe(audio)
        self.assertEqual(sorted((r.hz, r.text) for r in rows),
                         [(hz, "CQ") for hz in pitches] + [(1870, "K1ABC")])

    def test_close_stations_take_turns(self):
        messages = ("CQ DX K", "TEST 73", "K7ABC TU")
        # The first station returns before its channel times out.
        audio = np.concatenate([
            generate_morse_sample(message, pitch=705 + 14 * (i % 2), speed=50 + 3 * i,
                                  noise_type="none", seed=i, pad_sec=0.375)[0]
            for i, message in enumerate(messages)
        ])
        rows = self.decoder.transcribe(audio)
        self.assertEqual([(r.hz, r.text.split()) for r in rows],
                         [(705, "CQ DX K K7ABC TU".split()), (719, "TEST 73".split())])

    def test_speed_changes_within_a_transmission(self):
        words = "CQ TEST K7ABC TU".split()
        for speeds in ((20, 40, 20, 40), (25, 55, 25, 55), (15, 30, 60, 15), (8, 12, 16, 24)):
            with self.subTest(speeds=speeds):
                # Split the seven-unit word space between the two send speeds.
                audio = np.concatenate([
                    generate_morse_sample(word, pitch=701, speed=wpm, noise_type="none",
                                          pad_sec=4.2 / wpm, seed=i)[0]
                    for i, (word, wpm) in enumerate(zip(words, speeds))
                ])
                events = self.decode(audio)
                self.assertEqual(transcripts(events), {1: " ".join(words)})
                estimates = [data[1] for kind, data in events if kind == "signal" and data[1]]
                self.assertLessEqual(min(estimates), min(speeds) + 3)
                self.assertGreaterEqual(max(estimates), max(speeds) - 3)

    def test_speed_change_inside_a_word(self):
        # A dash at 60 WPM and a dot at 20 WPM both last 60 ms.
        fast, _ = generate_morse_sample("CQ DX K", pitch=730, speed=60, pad_sec=0,
                                        noise_type="none", seed=1)
        slow, _ = generate_morse_sample("7ABC TEST", pitch=730, speed=20, pad_sec=0,
                                        noise_type="none", seed=2)
        letter_gap = np.zeros(round(3 * 1.2 / 60 * 8000), dtype=np.float32)
        audio = np.concatenate((fast, letter_gap, slow))
        self.assertEqual(transcripts(self.decode(audio)), {1: "CQ DX K7ABC TEST"})

    def test_slow_sender_accelerates_after_pause(self):
        slow, fast = [
            generate_morse_sample(text, pitch=705, speed=wpm, speed_deviation=True,
                                  noise_type="none", pad_sec=0, seed=seed)[0]
            for text, wpm, seed in (("CQ DX", 6, 13), ("K7ABC TU", 55, 14))
        ]
        rows = self.decoder.transcribe(np.concatenate((slow, np.zeros(15200), fast)))
        self.assertEqual([r.text.split() for r in rows], ["CQ DX K7ABC TU".split()])

    def test_long_marks_and_short_gaps_do_not_double_the_speed(self):
        # A 90 ms dot followed by 30 ms of silence still takes 120 ms.
        text = "CQ CQ DE K1ABC K1ABC"
        audio = weighted_signal(text, speed=20, hz=1195, weight=0.5, seed=13)
        rows = self.decoder.transcribe(audio)
        self.assertEqual([row.text for row in rows], [text])
        self.assertAlmostEqual(rows[0].wpm, 20, delta=2)

    def test_close_stations_change_speed_independently(self):
        def keyed(message, pitch, speeds, seed):
            return np.concatenate([
                generate_morse_sample(
                    word, pitch=pitch, speed=wpm, speed_deviation=True, noise_type="none",
                    pad_sec=4.2 / wpm, seed=seed + i,
                )[0]
                for i, (word, wpm) in enumerate(zip(message.split(), speeds))
            ])

        # The loudest station and the fastest station change during the mix.
        a = keyed("CQ TEST K7ABC TU", 605, (15, 55, 30, 70), 10)
        b = keyed("HELLO HI 599 SOS", 619, (70, 35, 20, 50), 13)
        mix = np.random.default_rng(10).normal(0, 0.01, max(len(a), len(b))).astype(np.float32)
        mix[:len(a)] += 0.5 * a
        mix[:len(b)] += 0.3 * b
        rows = self.decoder.transcribe(mix)
        self.assertEqual(sorted((r.hz, r.text) for r in rows),
                         [(605, "CQ TEST K7ABC TU"), (619, "HELLO HI 599 SOS")])

    def test_weaker_fast_station_joins_nearby(self):
        slow, _ = generate_morse_sample("TEST 599", pitch=700, speed=21, noise_type="none",
                                        speed_deviation=True, seed=1)
        fast, _ = generate_morse_sample("QRL? TU", pitch=770, speed=56, noise_type="none",
                                        speed_deviation=True, seed=21)
        mix = slow * 0.5
        mix[5760:5760 + len(fast)] += 0.1 * fast
        mix += np.random.default_rng(42).normal(0, 0.01, len(mix))
        events = self.decode(mix)
        self.assertEqual(transcripts(events), {1: "TEST 599", 2: "QRL? TU"})

    def test_station_spacing_near_frequency_resolution(self):
        for spacing, wpm in ((14, 70), (25, 30), (30, 30), (40, 55), (50, 55)):
            with self.subTest(spacing=spacing, wpm=wpm):
                strong, _ = generate_morse_sample("CQ DX K7ABC", pitch=1260, speed=wpm,
                                                  noise_type="none", seed=1)
                weak, _ = generate_morse_sample("HELLO 73 TU", pitch=1260 - spacing, speed=wpm + 1,
                                                noise_type="none", seed=3)
                length = max(len(strong), len(weak))
                audio = 0.6 * np.pad(strong, (0, length - len(strong)))
                audio += 0.39 * np.pad(weak, (0, length - len(weak)))
                rows = sorted(self.decoder.transcribe(audio), key=lambda row: row.hz)
                self.assertEqual([row.text for row in rows], ["HELLO 73 TU", "CQ DX K7ABC"])
                self.assertAlmostEqual(rows[0].hz, 1260 - spacing, delta=3)
                self.assertAlmostEqual(rows[1].hz, 1260, delta=3)

    def test_drifting_fading_carrier(self):
        audio, _ = generate_morse_sample("CQ TEST 599 TU", pitch=1450, speed=50,
                                         speed_deviation=True, drift=True, noise_type="qsb",
                                         noise_intensity=10, seed=0)
        events = self.decode(audio)
        self.assertEqual(transcripts(events), {1: "CQ TEST 599 TU"})
        pitches = [p[1] for kind, p in events if kind == "frequency"]
        self.assertGreater(max(pitches) - min(pitches), 5)

    def test_first_letters_use_the_right_speed(self):
        # Two dots and a dash fit several speeds until more marks arrive.
        audio = weighted_signal("IU2CD DE S53HD", speed=17, hz=1430, weight=0.2, seed=4)
        self.assertEqual([r.text for r in self.decoder.transcribe(audio)], ["IU2CD DE S53HD"])

    def test_deep_fades_keep_dashes_whole(self):
        # The level swings by 20 dB, sometimes within a single dash.
        text = "CQ CQ DE DK7RS DK7RS K"
        clean = weighted_signal(text, speed=20, hz=930, weight=0, seed=8)
        t = np.arange(len(clean)) / 8000
        for rate in (0.7, 1.1, 1.6):
            with self.subTest(rate=rate):
                fade = 10 ** (-0.5 * (1 - np.cos(2 * np.pi * rate * t)))
                noise = np.random.default_rng(2).normal(0, 0.004, len(clean))
                audio = (clean * fade + noise).astype(np.float32)
                rows = self.decoder.transcribe(audio)
                self.assertEqual("".join(r.text for r in rows).replace(" ", ""), text.replace(" ", ""))

    def test_fast_repeated_dots_do_not_open_sideband_rows(self):
        audio, _ = generate_morse_sample(
            "HI 73 CQ 55", pitch=1447, speed=75, speed_deviation=True, drift=True,
            noise_intensity=10, seed=15788098, pad_sec=0.63,
        )
        events = self.decode(audio)
        self.assertEqual({p[0] for kind, p in events if kind == "frequency"}, {1})
        self.assertEqual(transcripts(events), {1: "HI 73 CQ 55"})

    def test_modulated_sidebands_and_independent_neighbor(self):
        def keyed(hz):
            return generate_morse_sample("CQ TEST K", pitch=hz, speed=20, seed=192,
                                         noise_type="none")[0]

        # Opposite phases prevent simple amplitude-sideband cancellation.
        first = 0.38 * keyed(895) + 0.098 * keyed(795) - 0.076 * keyed(995)
        second, _ = generate_morse_sample("HELLO 73", pitch=935, speed=24,
                                          noise_type="none", seed=37)
        audio = np.zeros(max(len(first), len(second)), dtype=np.float32)
        audio[:len(first)] += first
        audio[:len(second)] += 0.32 * second
        rows = self.decoder.transcribe(audio)
        self.assertEqual(sorted((row.hz, row.text) for row in rows),
                         [(895, "CQ TEST K"), (935, "HELLO 73")])

    def test_steady_tone_then_slow_dashes(self):
        tone = 0.33 * np.sin(2 * np.pi * 645 * np.arange(24000) / 8000)
        slow, _ = generate_morse_sample("TO", pitch=645, speed=6, noise_type="none", seed=5)
        # Tone begins partway through a processing block.
        audio = np.concatenate((np.zeros(960), tone, slow)).astype(np.float32)
        self.assertEqual(transcripts(self.decode(audio)), {1: "TO"})

    def test_station_returns_after_expiration(self):
        first, _ = generate_morse_sample("CQ", pitch=844, speed=22, noise_type="none", seed=0)
        second, _ = generate_morse_sample("TEST 73", pitch=844, speed=60, noise_type="none", seed=1)
        audio = np.concatenate((first, np.zeros(32000, dtype=np.float32), second))
        self.assertEqual(transcripts(self.decode(audio)), {1: "CQ", 2: "TEST 73"})

    def test_squelch_rejects_low_contrast_station(self):
        audio, _ = generate_morse_sample("SOS ABC", pitch=700, speed=30, noise_intensity=0, seed=2)
        self.assertEqual(transcripts(self.decode(audio)), {1: "SOS ABC"})
        settings = self.decoder.settings
        self.addCleanup(setattr, settings, "squelch_db", settings.squelch_db)
        settings.squelch_db = 25
        self.assertEqual({kind for kind, _ in self.decode(audio)}, {"level"})

    def test_stop_and_block_boundaries(self):
        audio, _ = generate_morse_sample("SOS TEST", pitch=1730, speed=58, noise_type="none",
                                         seed=17, pad_sec=0.0)
        small = self.decode(audio, block_size=89)
        whole = self.decode(audio, block_size=len(audio))
        self.assertEqual([e for e in small if e[0] != "level"], whole[1:])
        self.assertEqual(transcripts(small), {1: "SOS TEST"})

    def test_noise_and_silence_do_not_open_channels(self):
        noise = np.random.default_rng(7).normal(0, 0.05, 16000).astype(np.float32)
        events = self.decode(np.pad(noise, (8000, 8000)))
        self.assertEqual({kind for kind, _ in events}, {"level"})

    def test_volume_does_not_change_text(self):
        text = "CQ CQ DE DK7RS K"
        clean = weighted_signal(text, speed=22, hz=1430, weight=0, seed=4)
        audio = clean + np.random.default_rng(3).normal(0, 0.05, len(clean))
        for gain in (1, 0.03, 0.003):
            with self.subTest(gain=gain):
                # Round as a 16-bit sound card does.
                recorded = (np.round(0.7 * gain * audio * 32768) / 32768).astype(np.float32)
                self.assertEqual([r.text for r in self.decoder.transcribe(recorded)], [text])

    def test_very_quiet_noise_does_not_open_channels(self):
        rng = np.random.default_rng(7)
        for level in (0.3, 1, 3, 30):
            with self.subTest(level=level):
                noise = np.round(rng.normal(0, level, 80000)) / 32768
                events = self.decode(noise.astype(np.float32))
                self.assertEqual({kind for kind, _ in events}, {"level"})

    def test_weak_tone_in_two_overlapping_windows_does_not_open_row(self):
        caller, _ = generate_morse_sample("CQ K", pitch=645, speed=23, seed=6,
                                          noise_type="none")
        audio = 0.39 * caller + np.random.default_rng(26).normal(0, 0.06, len(caller))
        t = np.arange(4500, 5500) / 8000
        audio[4500:5500] += 0.05 * np.sin(2 * np.pi * 2415 * t)
        events = self.decode(audio)
        self.assertEqual({value[1] for kind, value in events if kind == "frequency"}, {645})
        self.assertEqual(transcripts(events), {1: "CQ K"})

    def test_row_of_clicks_has_no_text(self):
        # Two strong clicks decode as dots. A real call at the same pitch
        # keeps its leading E, I and T.
        t = np.arange(400) / 8000
        clicks = np.zeros(24000, dtype=np.float32)
        for start in (6000, 12000):
            clicks[start:start + 400] = 0.3 * np.sin(2 * np.pi * 800 * t)
        self.assertEqual(transcripts(self.decode(clicks)), {})
        call, _ = generate_morse_sample("TIE EI7A", pitch=800, speed=25, noise_type="none", seed=2)
        self.assertEqual(transcripts(self.decode(call)), {1: "TIE EI7A"})

    def test_isolated_static_bursts_do_not_open_channels(self):
        rng = np.random.default_rng(33)
        audio = np.zeros(48000, dtype=np.float32)
        for i, size in enumerate((120, 400, 800, 400, 120)):
            start = 1000 + 8000 * i
            audio[start:start + size] = rng.normal(0, 0.1, size)
        self.assertEqual({kind for kind, _ in self.decode(audio)}, {"level"})
