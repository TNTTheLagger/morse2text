"""Desktop receiver for live Morse reception.

This module must not import PyTorch at the top level. The window opens first
and shows progress while a background thread loads the decoder.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import select
import shutil
import subprocess
import textwrap
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, font as tkfont, ttk

import numpy as np

from cw_text import tidy_spacing
from live_dsp import MAX_CHANNELS, LiveSettings

DEFAULT_CHECKPOINT = Path(__file__).with_name("morse_128x16V2.pt")
LOW_HZ, HIGH_HZ = 150, 3400

# Enamelled receiver case, ink lettering, and a lamp-lit dial.
CASE = "#cfd8cd"
CARD = "#e9eee5"
INK = "#1a2b2c"
MUTED = "#566664"
DIAL = "#0f363d"
LAMP = "#f0a93b"
FAULT = "#9c2f1f"


# ---------------------------------------------------------------------------
# Audio sources
# ---------------------------------------------------------------------------
def list_inputs() -> dict[str, str | None]:
    """Map readable names to PulseAudio sources. None is the system default."""
    inputs: dict[str, str | None] = {"Default input": None}
    if not (shutil.which("pactl") and shutil.which("parec")):
        return inputs
    try:
        reply = subprocess.run(["pactl", "-f", "json", "list", "sources"],
                               capture_output=True, timeout=2, check=True).stdout
        for source in json.loads(reply):
            name = source.get("description") or source["name"]
            if source.get("monitor_source"):
                name = "Computer audio: " + name.removeprefix("Monitor of ")
            inputs[name if name not in inputs else f"{name} ({source['name']})"] = source["name"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        pass  # The default input still works without a device list.
    return inputs


def microphone_blocks(rate, stop, source=None):
    if shutil.which("parec"):
        command = ["parec", "--raw", "--format=s16le", "--channels=1",
                   f"--rate={rate}", "--latency-msec=50"]
        if source:
            command.append(f"--device={source}")
    elif shutil.which("arecord"):
        command = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(rate)]
    else:
        raise RuntimeError("Install pulseaudio-utils or alsa-utils to capture audio.")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            carry = b""
            while not stop.is_set():
                if not select.select([proc.stdout], [], [], 0.1)[0]:
                    continue
                data = os.read(proc.stdout.fileno(), rate // 5)
                if not data:
                    raise RuntimeError(proc.stderr.read().decode(errors="replace").strip()
                                       or "Audio capture ended unexpectedly.")
                data = carry + data
                size = len(data) // 2 * 2
                carry = data[size:]
                if size:
                    yield np.frombuffer(data[:size], dtype="<i2").astype(np.float32) / 32768
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()


def recording_blocks(path, rate, stop):
    from train_morse import load_wav_mono_float32, resample_audio_fft

    audio, info = load_wav_mono_float32(path)
    audio = resample_audio_fft(audio, info["orig_sr"], rate)
    size = rate // 10
    for i in range(0, len(audio), size):
        if stop.is_set():
            return
        yield audio[i:i + size]


def _spread(rows, radius):
    """Largest value within a few rows, along the last axis."""
    padded = np.pad(rows, [(0, 0)] * (rows.ndim - 1) + [(radius, radius)], mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=-1).max(axis=-1)


class Spectrum:
    """Turn audio blocks into waterfall columns that keep dots and dashes apart."""

    COLUMN_SEC = 0.012  # A dot at 20 WPM is five columns wide, at 50 WPM two.

    def __init__(self, rate, height):
        self.rate = rate
        self.hop = round(rate * self.COLUMN_SEC)
        self.long = round(rate * 0.064)
        self.short = round(rate * 0.020)
        self.size = 4 * self.long
        self.pending = np.zeros(0, dtype=np.float32)
        self.grid = np.linspace(HIGH_HZ, LOW_HZ, height) * self.size / rate
        self.rows_per_hz = height / (HIGH_HZ - LOW_HZ)
        self.floor = None
        self.peak = np.full(height, -120.0)

    def _magnitude(self, frames, length):
        start = (self.long - length) // 2
        window = np.hanning(length)
        spectrum = np.abs(np.fft.rfft(frames[:, start:start + length] * window, self.size))
        spectrum *= 2 / window.sum()
        low = np.floor(self.grid).astype(int)
        part = self.grid - low
        return spectrum[:, low] * (1 - part) + spectrum[:, low + 1] * part

    def feed(self, block):
        """Return new columns, shaped (height, count), as 0-255 brightness."""
        self.pending = np.concatenate((self.pending, block))
        count = max(0, (len(self.pending) - self.long) // self.hop)
        columns = np.zeros((count, len(self.grid)), dtype=np.uint8)
        if not count:
            return columns.T  # Wait until there is a full window of audio.
        frames = np.lib.stride_tricks.sliding_window_view(self.pending, self.long)[::self.hop][:count]
        # A long window gives a sharp pitch but smears dots together. A short
        # one does the opposite. A tone is present only where both see it.
        narrow = self._magnitude(frames, self.long)
        level = 20 * np.log10(np.minimum(narrow, self._magnitude(frames, self.short)) + 1e-6)
        noise = 20 * np.log10(np.median(narrow, axis=1) + 1e-6)
        near = _spread(level, max(1, round(45 * self.rows_per_hz)))
        # Key clicks spread far from a strong signal. Hide anything much
        # weaker than the loudest tone within 250 Hz at the same moment.
        skirt = _spread(level, round(250 * self.rows_per_hz)) - 24
        for i in range(count):
            # Follow the noise slowly, but jump when a silent input comes alive.
            if self.floor is None or noise[i] > self.floor + 10:
                self.floor = noise[i]
            self.floor += 0.05 * (noise[i] - self.floor)
            # Scale each pitch to its own recent peak (falling 20 dB/s), so
            # weak and strong senders both show clear gaps.
            self.peak = np.maximum(self.peak - 20 * self.COLUMN_SEC, near[i])
            top = np.maximum(self.peak, self.floor + 22)
            bottom = np.maximum(np.maximum(self.floor + 8, top - 14), skirt[i])
            shade = np.clip((level[i] - bottom) / np.maximum(top - bottom, 1), 0, 1)
            columns[i] = 255 * shade * np.clip(0.5 + (top - self.floor) / 70, 0, 1)
        self.pending = self.pending[count * self.hop:]
        return _spread(columns, 1).T  # Thicken traces to at least three rows.


def dial_palette():
    stops = np.array([0, 0.3, 0.62, 1.0])
    colors = np.array([(15, 54, 61), (37, 104, 104), (240, 169, 59), (255, 244, 214)])
    ramp = np.linspace(0, 1, 256)
    return np.stack([np.interp(ramp, stops, colors[:, i]) for i in range(3)], axis=1).astype(np.uint8)


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------
@dataclass
class Station:
    slot: int
    hz: int
    started: str
    wpm: float | None = None
    contrast: float = 0.0
    text: str = ""
    shown: str = ""
    speeds: list[float] = field(default_factory=list)
    active: bool = True


class Receiver:
    WATERFALL = 500
    HEIGHT = 402
    AXIS = 66
    FAN = 64
    STAGES = (("torch", "Load PyTorch"), ("network", "Load decoder code"),
              ("model", "Load trained model"))

    def __init__(self, root, checkpoint, device="auto", squelch_db=9):
        self.root = root
        self.checkpoint = checkpoint
        self.device = device
        self.settings = LiveSettings(squelch_db)
        self.events = queue.Queue()
        self.decoder = None
        self.stages = {}
        self.stage_started = {}
        self.load_error = None
        self.notice = None  # Shown in red until the next session.
        self.notice_done = None
        self.state = "idle"  # idle, waiting, running or stopping
        self.stop = threading.Event()
        self.recording = None
        self.next_job = None
        self.closing = False
        self.clock = 0.0
        self.last_sound = 0.0
        self.stations = {}
        self.slots = [None] * MAX_CHANNELS
        self.pixels = np.zeros((self.HEIGHT, self.WATERFALL), dtype=np.uint8)
        self.palette = dial_palette()
        self.dirty = True

        self._fonts()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Control-o>", lambda _: self.open_recording())
        self.root.bind("<Control-s>", lambda _: self.save_log())
        # Paint once before importing PyTorch, which briefly blocks Python.
        self.draw()
        self.root.update()
        self.load()
        self.root.after(30, self.poll)

    # -- layout -------------------------------------------------------------
    def _fonts(self):
        families = set(tkfont.families(self.root))

        def pick(*names, fallback):
            return next((n for n in names if n in families),
                        tkfont.nametofont(fallback).actual("family"))

        sans = pick("Lato", "Carlito", "DejaVu Sans", fallback="TkDefaultFont")
        # Operators copy code onto a typewriter, so transcripts use one.
        typewriter = pick("Courier 10 Pitch", "Nimbus Mono PS", "Liberation Mono",
                          "DejaVu Sans Mono", fallback="TkFixedFont")
        self.ui = tkfont.Font(family=sans, size=11)
        self.small = tkfont.Font(family=sans, size=10)
        self.pitch = tkfont.Font(family=sans, size=17, weight="bold")
        self.copy = tkfont.Font(family=typewriter, size=16)
        self.log_font = tkfont.Font(family=typewriter, size=12)

    def _build(self):
        root = self.root
        root.title("Morse receiver")
        root.configure(bg=CASE)
        root.geometry("1200x700")
        root.minsize(1000, 600)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=CASE, foreground=INK, font=self.ui, bordercolor="#9dada3",
                        lightcolor=CASE, darkcolor=CASE, troughcolor="#b6c3b8", focuscolor=INK)
        style.configure("TButton", background=CARD, padding=(12, 6))
        style.map("TButton", background=[("disabled", CASE), ("active", "#f7faf4")],
                  foreground=[("disabled", "#87958f")])
        style.configure("Main.TButton", background=DIAL, foreground="#ffffff")
        style.map("Main.TButton", background=[("disabled", "#6f8a8b"), ("active", "#1b4f58")],
                  foreground=[("disabled", "#e3e9e3")])
        style.configure("TCombobox", fieldbackground=CARD, background=CARD, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", CARD)],
                  foreground=[("readonly", INK)], selectforeground=[("readonly", INK)],
                  selectbackground=[("readonly", CARD)])
        style.configure("Level.Horizontal.TProgressbar", background=LAMP, thickness=8)

        bar = ttk.Frame(root, padding=(16, 14, 16, 12))
        bar.pack(fill="x")
        self.main_button = ttk.Button(bar, text="Listen", width=8, style="Main.TButton",
                                      command=self.toggle)
        self.main_button.pack(side="left")
        self.inputs = list_inputs()
        self.input = ttk.Combobox(bar, state="readonly", width=34, values=list(self.inputs),
                                  postcommand=self.refresh_inputs)
        self.input.current(0)
        self.input.bind("<<ComboboxSelected>>", self.change_input)
        self.input.pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Open recording…", command=self.open_recording).pack(side="left", padx=8)
        self.squelch_label = ttk.Label(bar, width=13)
        self.squelch = ttk.Scale(bar, from_=8, to=40, length=130, command=self.set_squelch)
        self.squelch.set(self.settings.squelch_db)
        self.squelch.pack(side="right")
        self.squelch_label.pack(side="right", padx=(0, 6))

        self.canvas = tk.Canvas(root, height=self.HEIGHT, bg=CASE, highlightthickness=0)
        self.canvas.pack(fill="x", padx=(8, 16))
        self.photo = tk.PhotoImage(width=self.WATERFALL, height=self.HEIGHT)
        self.canvas.create_image(self.AXIS, 0, image=self.photo, anchor="nw")
        for hz in range(500, HIGH_HZ, 500):
            y = self.y(hz)
            self.canvas.create_line(self.AXIS - 6, y, self.AXIS, y, fill=MUTED)
            self.canvas.create_text(self.AXIS - 10, y, text=f"{hz} Hz" if hz == 3000 else hz,
                                    anchor="e", font=self.small, fill=MUTED)
        self.canvas.bind("<Configure>", lambda _: self.mark_dirty())

        foot = ttk.Frame(root, padding=(16, 8, 16, 12))
        foot.pack(side="bottom", fill="x")
        self.status = tk.StringVar()
        self.status_label = ttk.Label(foot, textvariable=self.status, font=self.small)
        self.status_label.pack(side="left")
        self.meter = ttk.Progressbar(foot, maximum=60, length=130,
                                     style="Level.Horizontal.TProgressbar")
        self.meter.pack(side="right")
        ttk.Label(foot, text="Input level", font=self.small).pack(side="right", padx=(0, 6))

        heading = ttk.Frame(root, padding=(16, 12, 16, 4))
        heading.pack(fill="x")
        ttk.Label(heading, text="Finished transmissions").pack(side="left")
        self.clear_button = ttk.Button(heading, text="Clear", command=self.clear_log)
        self.clear_button.pack(side="right")
        self.save_button = ttk.Button(heading, text="Save…", command=self.save_log)
        self.save_button.pack(side="right", padx=8)
        frame = ttk.Frame(root, padding=(16, 0))
        frame.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        self.log = tk.Text(frame, wrap="word", font=self.log_font, bg=CARD, fg=INK, bd=0, height=1,
                           padx=12, pady=8, spacing3=4, state="disabled", highlightthickness=0,
                           selectbackground=DIAL, selectforeground="#ffffff",
                           yscrollcommand=scroll.set)
        indent = self.small.measure("00:00:00    0000 Hz    00 WPM") + 24
        self.log.tag_configure("meta", font=self.small, foreground=MUTED)
        self.log.tag_configure("entry", lmargin2=indent, tabs=(indent,))
        self.log.pack(fill="both", expand=True)
        scroll.configure(command=self.log.yview)
        self._log_buttons()

    def y(self, hz):
        return (HIGH_HZ - hz) / (HIGH_HZ - LOW_HZ) * self.HEIGHT

    def mark_dirty(self):
        self.dirty = True

    # -- startup ------------------------------------------------------------
    def load(self):
        self.load_error = None
        self.stages = {}
        threading.Thread(target=self._load_worker, daemon=True).start()

    def _load_worker(self):
        def stage(name, done=False):
            self.events.put(("stage", (name, time.perf_counter(), done)))

        try:
            stage("torch")
            import torch
            stage("torch", True)
            stage("network")
            from train_morse import LiveDecoder, resolve_device
            stage("network", True)
            stage("model")
            device = resolve_device(self.device)
            if device.type == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
            decoder = LiveDecoder(self.checkpoint, device, self.settings)
            # Run once so the first real character isn't delayed by setup.
            decoder.transcribe(0.3 * np.sin(np.arange(8000) * 0.55).astype(np.float32))
            stage("model", True)
            self.events.put(("ready", decoder))
        except Exception as exc:
            self.events.put(("load failed", str(exc) or type(exc).__name__))

    # -- receiving ----------------------------------------------------------
    def toggle(self):
        if self.state == "idle":
            self.begin(None)
        elif self.state == "waiting":
            self.state = "idle"
            self.next_job = None
        else:
            self.halt()
        self.mark_dirty()

    def begin(self, recording):
        """Start a source now, or as soon as the decoder and last source allow."""
        self.next_job = (recording,)
        if self.state in ("running", "stopping"):
            self.halt()
            return
        if self.decoder is None:
            self.state = "waiting"
            if self.load_error:
                self.load()
            return
        self.next_job = None
        self.recording = recording
        self.state = "running"
        self.clock = self.last_sound = 0.0
        self.stop = threading.Event()
        self.stations.clear()
        self.slots = [None] * MAX_CHANNELS
        self.pixels[:] = 0
        source = self.inputs.get(self.input.get())
        threading.Thread(target=self._receive_worker, args=(recording, source, self.stop),
                         daemon=True).start()

    def halt(self):
        self.state = "stopping"
        self.stop.set()

    def _receive_worker(self, recording, source, stop):
        def blocks(rate):
            spectrum = Spectrum(rate, self.HEIGHT)
            audio = (recording_blocks(recording, rate, stop) if recording
                     else microphone_blocks(rate, stop, source))
            seconds = 0.0
            for block in audio:
                seconds += len(block) / rate
                self.events.put(("clock", seconds))
                self.events.put(("columns", spectrum.feed(block)))
                # Recordings decode faster than the window can draw them.
                while recording and self.events.qsize() > 300 and not stop.is_set():
                    time.sleep(0.01)
                yield block

        try:
            self.decoder.decode(blocks, self.events)
            self.events.put(("done", None))
        except Exception as exc:
            self.events.put(("done", str(exc) or type(exc).__name__))

    def poll(self):
        deadline = time.perf_counter() + 0.03
        while time.perf_counter() < deadline:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            self.handle(kind, value)
        if self.closing and self.state == "idle":
            self.root.destroy()
            return
        if self.dirty or self.decoder is None:
            self.draw()
        self.root.after(40, self.poll)

    def handle(self, kind, value):
        if kind == "level":
            db = 60 + 20 * math.log10(max(value, 1e-6))
            self.meter["value"] = max(0, db)
            if db > 6:
                self.last_sound = self.clock
            return
        self.dirty = True
        if kind == "columns":
            self.pixels = np.concatenate((self.pixels, value), axis=1)[:, -self.WATERFALL:]
        elif kind == "clock":
            self.clock = value
        elif kind == "frequency":
            key, hz = value
            if key not in self.stations:
                self.stations[key] = Station(self.free_slot(hz), hz, self.timestamp())
                self.slots[self.stations[key].slot] = self.stations[key]
            self.stations[key].hz = hz
        elif kind == "signal":
            key, wpm, contrast = value
            self.stations[key].wpm = wpm
            self.stations[key].contrast = contrast
            if wpm:
                self.stations[key].speeds.append(wpm)
        elif kind == "text":
            key, text = value
            station = self.stations[key]
            station.text += text
            # Spacing of the last few words can still change as more arrives.
            tail = station.text[-200:]
            station.shown = tidy_spacing(tail if len(tail) < 200 else tail.partition(" ")[2])
        elif kind == "inactive":
            self.finish(value)
        elif kind == "stage":
            name, now, done = value
            if done:
                self.stages[name] = now - self.stage_started[name]
            else:
                self.stage_started[name] = now
                self.stages[name] = None
        elif kind == "ready":
            self.decoder = value
            if self.state == "waiting":
                self.state = "idle"
                self.begin(*self.next_job)
        elif kind == "load failed":
            self.load_error = value
            self.state = "idle"
        elif kind == "done":
            for key in list(self.stations):
                self.finish(key)
            self.meter["value"] = 0
            self.state = "idle"
            self.notice = value
            if value is None and self.recording and not self.stop.is_set():
                self.notice_done = Path(self.recording).name
            if self.next_job and not self.closing:
                self.begin(*self.next_job)

    def timestamp(self):
        if self.recording:
            seconds = int(self.clock)
            return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
        return time.strftime("%H:%M:%S")

    def free_slot(self, hz):
        """Give a station the free row nearest its trace, and keep it there."""
        def cost(i):
            row_hz = HIGH_HZ - (i + 0.5) / MAX_CHANNELS * (HIGH_HZ - LOW_HZ)
            station = self.slots[i]
            # Reuse an empty row before one still showing a finished message.
            return bool(station and station.active), station is not None, abs(row_hz - hz)

        return min(range(MAX_CHANNELS), key=cost)

    def finish(self, key):
        station = self.stations.pop(key, None)
        if station is None:
            return
        station.active = False
        text = tidy_spacing(station.text)
        if not text:
            if self.slots[station.slot] is station:
                self.slots[station.slot] = None
            return
        speed = f"{np.median(station.speeds):.0f} WPM" if station.speeds else "–"
        at_end = self.log.yview()[1] > 0.99
        self.log.configure(state="normal")
        self.log.insert("end", f"{station.started}    {station.hz} Hz    {speed}\t",
                        ("meta", "entry"), text + "\n", "entry")
        self.log.configure(state="disabled")
        if at_end:
            self.log.see("end")
        self._log_buttons()

    # -- controls -----------------------------------------------------------
    def set_squelch(self, value):
        self.settings.squelch_db = round(float(value))
        self.squelch_label.configure(text=f"Squelch {self.settings.squelch_db} dB")

    def refresh_inputs(self):
        self.inputs = list_inputs()
        self.input.configure(values=list(self.inputs))

    def change_input(self, _event):
        self.input.selection_clear()
        if self.state == "running" and not self.recording:
            self.begin(None)

    def open_recording(self):
        path = filedialog.askopenfilename(parent=self.root, title="Open recording",
                                          filetypes=[("WAV audio", "*.wav *.WAV")])
        if path:
            self.begin(path)
            self.mark_dirty()

    def _log_buttons(self):
        state = "normal" if self.log.get("1.0", "end").strip() else "disabled"
        self.save_button.configure(state=state)
        self.clear_button.configure(state=state)

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._log_buttons()

    def save_log(self):
        text = self.log.get("1.0", "end").strip()
        if not text:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Save transmissions",
                                            defaultextension=".txt",
                                            initialfile=time.strftime("morse-%Y%m%d-%H%M.txt"))
        if path:
            try:
                Path(path).write_text(text + "\n", encoding="utf-8")
            except OSError as exc:
                self.notice = f"Couldn't save the transmissions. {exc}"
                self.mark_dirty()

    def close(self):
        self.closing = True
        self.next_job = None
        if self.state in ("running", "stopping"):
            self.halt()
            self.root.withdraw()
        else:
            self.root.destroy()

    # -- drawing ------------------------------------------------------------
    def draw(self):
        self.dirty = False
        rgb = self.palette[self.pixels]
        header = f"P6 {self.WATERFALL} {self.HEIGHT} 255 ".encode()
        self.photo.configure(data=header + rgb.tobytes(), format="ppm")
        self.canvas.delete("live")
        busy = self.state != "idle"
        self.main_button.configure(text="Stop" if busy else "Listen",
                                   state="disabled" if self.state == "stopping" else "normal")
        if self.decoder is None:
            self.draw_startup()
        elif any(self.slots):
            for i, station in enumerate(self.slots):
                if station:
                    self.draw_station(i, station)
        else:
            self.draw_message(
                "Listening for Morse" if busy else "Ready",
                "Each signal gets a row here, joined to its trace on the left." if busy else
                "Pick an input and press Listen, or open a WAV recording. To decode a web "
                "receiver playing in your browser, choose the Computer audio input.")
        self.draw_status()

    def draw_message(self, title, body, color=INK):
        x = self.AXIS + self.WATERFALL + 32
        width = max(200, self.canvas.winfo_width() - x - 8)
        item = self.canvas.create_text(x, 120, text=title, anchor="nw", font=self.pitch, fill=color,
                                       width=width, tags="live")
        self.canvas.create_text(x, self.canvas.bbox(item)[3] + 8, text=body, anchor="nw",
                                font=self.ui, fill=MUTED, width=width, tags="live")

    def draw_startup(self):
        if self.load_error:
            self.draw_message("The decoder didn't load",
                              f"{self.load_error}\n\nPress Listen to try again.", FAULT)
            return
        x, y = self.AXIS + self.WATERFALL + 32, 120
        self.canvas.create_text(x, y, text="Starting the decoder", anchor="nw", font=self.pitch,
                                fill=INK, tags="live")
        for i, (name, label) in enumerate(self.STAGES):
            row = y + 50 + 28 * i
            started, seconds = name in self.stages, self.stages.get(name)
            fill = DIAL if seconds is not None else LAMP if started else ""
            self.canvas.create_oval(x, row - 5, x + 10, row + 5, fill=fill,
                                    outline=DIAL if fill != LAMP else LAMP, tags="live")
            self.canvas.create_text(x + 22, row, text=label, anchor="w", font=self.ui,
                                    fill=INK if started else MUTED, tags="live")
            if started and seconds is None:
                seconds = time.perf_counter() - self.stage_started[name]
            if seconds is not None:
                self.canvas.create_text(x + 220, row, text=f"{seconds:.1f} s", anchor="e",
                                        font=self.ui, fill=MUTED, tags="live")

    def draw_station(self, i, station):
        height = self.HEIGHT / MAX_CHANNELS
        middle = (i + 0.5) * height
        edge = self.AXIS + self.WATERFALL
        left = edge + self.FAN
        right = self.canvas.winfo_width()
        ink = INK if station.active else MUTED
        if station.active:
            y = self.y(station.hz)
            self.canvas.create_line(edge - 10, y, edge + 8, y, left - 16, middle, left, middle,
                                    fill=LAMP, width=2, tags="live")
            self.canvas.create_rectangle(left, i * height + 3, right, (i + 1) * height - 3,
                                         fill=CARD, outline="", tags="live")
            self.canvas.create_line(left + 1, i * height + 3, left + 1, (i + 1) * height - 3,
                                    fill=LAMP, width=3, tags="live")
        self.canvas.create_text(left + 14, middle - 11, text=f"{station.hz} Hz", anchor="w",
                                font=self.pitch, fill=ink, tags="live")
        speed = f"{station.wpm:.0f} WPM" if station.wpm else "Timing…" if station.active else "–"
        detail = f"{speed}, {station.contrast:.0f} dB" if station.active else "Finished"
        self.canvas.create_text(left + 14, middle + 14, text=detail, anchor="w",
                                font=self.small, fill=MUTED, tags="live")
        x = left + 126
        columns = max(10, int((right - x - 12) / self.copy.measure("0")))
        lines = textwrap.wrap(station.shown, columns)
        self.canvas.create_text(x, middle, text="\n".join(lines[-2:]), anchor="w",
                                font=self.copy, fill=ink, tags="live")

    def draw_status(self):
        color = INK
        if self.state == "stopping":
            text = "Finishing the last characters…"
        elif self.state == "running":
            self.notice = self.notice_done = None
            if self.recording:
                text = f"Decoding {Path(self.recording).name}, {self.timestamp()}"
            elif self.clock - self.last_sound > 3:
                color = FAULT
                text = "No sound on this input. Pick another input or turn up its volume."
            else:
                active = sum(s.active for s in self.stations.values())
                text = f"Listening, {active} signal{'' if active == 1 else 's'}"
        elif self.state == "waiting":
            text = "Reception starts as soon as the decoder is ready."
        elif self.notice:
            color, text = FAULT, self.notice
        elif self.notice_done:
            text = f"Finished {self.notice_done}"
        else:
            text = ""
        self.status.set(text)
        self.status_label.configure(foreground=color)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Receive Morse from an audio input or recording.")
    parser.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Trained model.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--squelch-db", type=int, default=9, metavar="DB",
                        help="Minimum spectral contrast to open a row (8–40 dB, default 9).")
    args = parser.parse_args(argv)
    if not 8 <= args.squelch_db <= 40:
        parser.error("--squelch-db must be between 8 and 40")
    root = tk.Tk(className="morse-receiver")
    Receiver(root, args.checkpoint, args.device, args.squelch_db)
    root.mainloop()


if __name__ == "__main__":
    main()
