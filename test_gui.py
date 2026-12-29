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
