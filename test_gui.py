import subprocess
import sys
import time
import tkinter as tk
import unittest
from unittest import mock

import numpy as np

import live_gui
from morse_gen import generate_morse_sample


class StartupTests(unittest.TestCase):
    def test_window_module_does_not_import_torch(self):
        # Importing PyTorch takes over a second and would delay the window.
        code = "import sys, live_gui; sys.exit('torch' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)

    def test_decoder_does_not_import_dynamo(self):
        code = "import sys, train_morse; sys.exit('torch._dynamo' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


class SpectrumTests(unittest.TestCase):
    def test_symbols_are_distinct_for_weak_and_strong_senders(self):
        rate, height = 8000, 402
        rng = np.random.default_rng(1)
        for wpm in (20, 30, 40):
            dot = 1.2 / wpm
            keying = np.zeros(rate * 3)
            marks, start = [], 0.5
            for units in (1, 3, 1, 1, 3, 3):  # Alternate marks with one-dot gaps.
                keying[int(start * rate):int((start + units * dot) * rate)] = 1
                marks.append((start, units * dot))
                start += (units + 1) * dot
            t = np.arange(len(keying)) / rate
            audio = keying * (0.4 * np.sin(2 * np.pi * 1200 * t) + 0.02 * np.sin(2 * np.pi * 2600 * t))
            audio += rng.normal(0, 0.005, len(t))
            spectrum = live_gui.Spectrum(rate, height)
            image = np.concatenate([spectrum.feed(audio[i:i + 733].astype(np.float32))
                                    for i in range(0, len(audio), 733)], axis=1)
            for hz in (1200, 2600):
                with self.subTest(wpm=wpm, hz=hz):
                    row = round((live_gui.HIGH_HZ - hz) / (live_gui.HIGH_HZ - live_gui.LOW_HZ) * (height - 1))
                    lit = np.r_[False, image[row] > 90, False]
                    edges = np.flatnonzero(np.diff(lit.astype(int))).reshape(-1, 2)
                    self.assertEqual(len(edges), len(marks))
                    lengths = np.diff(edges)[:, 0] * spectrum.COLUMN_SEC
                    for length, (_, expected) in zip(lengths, marks):
                        self.assertAlmostEqual(length, expected, delta=0.025)


    def test_block_size_does_not_matter(self):
        # Live capture can deliver blocks shorter than the analysis window.
        audio = np.random.default_rng(3).normal(0, 0.1, 4000).astype(np.float32)
        expected = live_gui.Spectrum(8000, 402).feed(audio)
        self.assertGreater(expected.shape[1], 30)
        for size in (1, 90, 400, 511, 513):
            with self.subTest(size=size):
                spectrum = live_gui.Spectrum(8000, 402)
                image = np.concatenate([spectrum.feed(audio[i:i + size])
                                        for i in range(0, len(audio), size)], axis=1)
                np.testing.assert_array_equal(image, expected)


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.addCleanup(self.destroy)

    def destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass  # The test closed the window.

    def wait(self, condition, timeout=40):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, "Timed out waiting for the window")
            self.root.update()
            time.sleep(0.005)

    def test_listen_before_ready_then_decode_two_stations(self):
        signals = [generate_morse_sample(text, pitch=hz, speed=wpm, noise_type="none", seed=1)[0]
                   for text, hz, wpm in (("CQ DX K7ABC", 1260, 30), ("SOS TEST", 600, 45))]
        audio = np.zeros(max(map(len, signals)), dtype=np.float32)
        for signal in signals:
            audio[:len(signal)] += 0.3 * signal

        def capture(rate, stop, source):
            for i in range(0, len(audio), 809):
                yield audio[i:i + 809]

        with mock.patch.object(live_gui, "microphone_blocks", capture):
            window = live_gui.Receiver(self.root, str(live_gui.DEFAULT_CHECKPOINT), "cpu")
            self.assertIsNone(window.decoder)
            window.toggle()
            self.assertEqual(window.state, "waiting")
            self.wait(lambda: window.state == "running")
            self.wait(lambda: window.state == "idle")
        self.assertEqual(set(window.stages), {name for name, _ in window.STAGES})
        self.assertTrue(window.pixels.any())
        lines = window.log.get("1.0", "end").strip().splitlines()
        self.assertEqual(sorted(line.split("\t")[1] for line in lines), ["CQ DX K7ABC", "SOS TEST"])

    def test_missing_checkpoint_is_reported_and_retried(self):
        window = live_gui.Receiver(self.root, "/nonexistent/model.pt", "cpu")
        self.wait(lambda: window.load_error)
        self.assertIn("model.pt", window.load_error)
        self.assertEqual(window.state, "idle")
        window.checkpoint = str(live_gui.DEFAULT_CHECKPOINT)
        with mock.patch.object(live_gui, "microphone_blocks", lambda *_: iter(())):
            window.toggle()
            self.wait(lambda: window.decoder)

    def test_capture_error_is_shown(self):
        def capture(*_):
            raise RuntimeError("Connection refused")
            yield

        with mock.patch.object(live_gui, "microphone_blocks", capture):
            window = live_gui.Receiver(self.root, str(live_gui.DEFAULT_CHECKPOINT), "cpu")
            self.wait(lambda: window.decoder)
            window.toggle()
            self.wait(lambda: window.state == "idle")
            self.wait(lambda: window.status.get() == "Connection refused")


if __name__ == "__main__":
    unittest.main()
