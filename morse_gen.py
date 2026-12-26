from __future__ import annotations

import argparse
import math
import wave
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import torch

# International Morse code table (45 common symbols)
MORSE_CODE: dict[str, str] = {
    "A": ".-",    "B": "-...",  "C": "-.-.",  "D": "-..",   "E": ".",
    "F": "..-.",  "G": "--.",   "H": "....",  "I": "..",    "J": ".---",
    "K": "-.-",   "L": ".-..",  "M": "--",    "N": "-.",    "O": "---",
    "P": ".--.",  "Q": "--.-",  "R": ".-.",   "S": "...",   "T": "-",
    "U": "..-",   "V": "...-",  "W": ".--",   "X": "-..-",  "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.",
    "=": "-...-",  "+": ".-.-.",  "-": "-....-", "'": ".----.", "!": "-.-.--",
}

NOISE_TYPES = ("none", "white", "pink", "brown", "crackle", "qsb", "mixed")

_RAMP_CACHE: dict[int, np.ndarray] = {}


def _get_raised_cosine_ramp(ramp_len: int) -> np.ndarray:
    ramp = _RAMP_CACHE.get(ramp_len)
    if ramp is None:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_len, dtype=np.float32)))
        _RAMP_CACHE[ramp_len] = ramp
    return ramp


def _make_envelope_segment(
    n_samples: int, sample_rate: int, is_mark: bool, ramp_ms: float = 5.0
) -> np.ndarray:
    """Builds one dit/dah (mark) or gap (space) with raised-cosine edge ramps."""
    if not is_mark:
        return np.zeros(n_samples, dtype=np.float32)

    seg = np.ones(n_samples, dtype=np.float32)
    # Clamp ramp to 25% of element duration so fast dits (40+ WPM) don't disappear
    ramp_len = min(int(sample_rate * ramp_ms / 1000.0), n_samples // 4)
    if ramp_len > 0:
        rise = _get_raised_cosine_ramp(ramp_len)
        seg[:ramp_len] = rise
        seg[-ramp_len:] = rise[::-1]
    return seg


def _build_timing_envelope(
    text: str,
    sample_rate: int,
    wpm: float,
    speed_deviation: bool,
    rng: np.random.Generator,
    pad_sec: float = 0.25,
) -> tuple[np.ndarray, str, list[float]]:
    """Converts text to an amplitude envelope using PARIS timing (dit = 1.2 / WPM)."""
    clean_words: list[str] = []
    for raw_word in text.upper().split():
        valid_chars = "".join(ch for ch in raw_word if ch in MORSE_CODE)
        if valid_chars:
            clean_words.append(valid_chars)

    if not clean_words:
        raise ValueError(f"No encodable Morse characters found in: {text!r}")

    clean_text = " ".join(clean_words)
    base_dit_sec = 1.2 / max(wpm, 1.0)
    min_elem_samples = max(4, int(0.008 * sample_rate))

    # Build (duration_in_dits, is_mark) schedule
    events: list[tuple[float, bool]] = []
    for w_idx, word in enumerate(clean_words):
        for c_idx, ch in enumerate(word):
            pattern = MORSE_CODE[ch]
            for e_idx, sym in enumerate(pattern):
                events.append((1.0 if sym == "." else 3.0, True))
                if e_idx < len(pattern) - 1:
                    events.append((1.0, False))  # intra-character gap
            if c_idx < len(word) - 1:
                events.append((3.0, False))      # inter-character gap
        if w_idx < len(clean_words) - 1:
            events.append((7.0, False))          # word gap

    # Slow speed wobble (sender speeding up / slowing down across the message)
    n_events = len(events)
    if speed_deviation:
        drift_slope = rng.uniform(-0.12, 0.12)
        t_ev = np.linspace(-0.5, 0.5, n_events) if n_events > 1 else np.array([0.0])
        slow_wpm_scale = 1.0 + drift_slope * t_ev
    else:
        slow_wpm_scale = np.ones(n_events)

    segments: list[np.ndarray] = []
    pad_samples = int(pad_sec * sample_rate)
    if pad_samples > 0:
        segments.append(np.zeros(pad_samples, dtype=np.float32))

    used_wpms: list[float] = []
    for idx, (dits, is_mark) in enumerate(events):
        scale = float(slow_wpm_scale[idx])
        if speed_deviation:
            # Per-element human "fist" jitter (~+-12%)
            jitter = float(rng.uniform(0.88, 1.12))
            scale *= jitter
        scale = float(np.clip(scale, 0.72, 1.35))

        dur_sec = base_dit_sec * dits * scale
        n_samp = max(min_elem_samples, int(round(dur_sec * sample_rate)))
        segments.append(_make_envelope_segment(n_samp, sample_rate, is_mark))
        used_wpms.append(1.2 / (base_dit_sec * scale))

    if pad_samples > 0:
        segments.append(np.zeros(pad_samples, dtype=np.float32))

    return np.concatenate(segments), clean_text, used_wpms


def _generate_colored_noise(
    n_samples: int, sample_rate: int, alpha: float, rng: np.random.Generator
) -> np.ndarray:
    """
    Generates noise with power spectrum ~ 1 / f^alpha via FFT shaping.
    alpha=0 -> white, alpha=1 -> pink, alpha=2 -> brown.
    """
    white = rng.standard_normal(n_samples)
    if alpha == 0.0:
        out = white
    else:
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        spec = np.fft.rfft(white)
        scale = np.zeros_like(freqs)
        scale[1:] = 1.0 / (freqs[1:] ** (alpha / 2.0))
        out = np.fft.irfft(spec * scale, n=n_samples)
        out -= out.mean()

    rms = float(np.sqrt(np.mean(out ** 2)))
    return (out / max(rms, 1e-8)).astype(np.float32)


def _generate_crackle_noise(
    n_samples: int, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """Simulates QRN static pops/clicks layered over light background static."""
    noise = 0.55 * _generate_colored_noise(n_samples, sample_rate, alpha=0.0, rng=rng)
    duration_sec = n_samples / sample_rate
    n_pops = max(1, int(duration_sec * rng.uniform(2.5, 7.0)))

    for _ in range(n_pops):
        start = int(rng.integers(0, max(1, n_samples - 1)))
        pop_len = int(rng.uniform(0.002, 0.015) * sample_rate)
        end = min(n_samples, start + pop_len)
        t = np.arange(end - start, dtype=np.float32) / sample_rate
        tau = float(rng.uniform(0.0005, 0.004))
        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 9.0))
        burst = amp * np.exp(-t / tau) * rng.uniform(0.5, 1.0, size=end - start).astype(np.float32)
        noise[start:end] += burst

    rms = float(np.sqrt(np.mean(noise ** 2)))
    return (noise / max(rms, 1e-8)).astype(np.float32)


def _apply_qsb_fading(
    signal: np.ndarray, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """Applies slow ionospheric-style amplitude fading (QSB)."""
    t = np.arange(len(signal), dtype=np.float32) / sample_rate
    f1 = float(rng.uniform(0.12, 0.35))
    f2 = float(rng.uniform(0.30, 0.75))
    p1 = float(rng.uniform(0.0, 2.0 * np.pi))
    p2 = float(rng.uniform(0.0, 2.0 * np.pi))
    fade = 0.58 + 0.28 * np.sin(2.0 * np.pi * f1 * t + p1) + 0.14 * np.sin(2.0 * np.pi * f2 * t + p2)
    fade = np.clip(fade, 0.12, 1.0)
    return (signal * fade).astype(np.float32)


def generate_morse_sample(
    data: str,
    pitch: float = 700.0,
    speed: float = 20.0,
    noise_intensity: Optional[float] = 10.0,
    noise_type: str = "white",
    speed_deviation: bool = False,
    drift: bool = False,
    sample_rate: int = 8000,
    pad_sec: float = 0.25,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate one labeled Morse audio sample in memory (float32, range ~[-1, 1])."""
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {noise_type!r}")
    if not (100.0 <= pitch <= sample_rate * 0.45):
        raise ValueError(f"pitch must be between 100 and {sample_rate * 0.45:.0f} Hz")

    rng = np.random.default_rng(seed)

    env, clean_text, used_wpms = _build_timing_envelope(
        text=data,
        sample_rate=sample_rate,
        wpm=speed,
        speed_deviation=speed_deviation,
        rng=rng,
        pad_sec=pad_sec,
    )
    n_samples = len(env)
    t_sec = np.arange(n_samples, dtype=np.float64) / sample_rate

    if drift:
        t_norm = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        linear_drift_hz = rng.uniform(-35.0, 35.0)
        wobble_hz = rng.uniform(3.0, 12.0)
        wobble_rate = rng.uniform(0.12, 0.45)
        wobble_phase = rng.uniform(0.0, 2.0 * np.pi)
        freq_t = (
            pitch
            + linear_drift_hz * (t_norm - 0.5)
            + wobble_hz * np.sin(2.0 * np.pi * wobble_rate * t_sec + wobble_phase)
        )
        freq_t = np.clip(freq_t, 100.0, sample_rate * 0.45)
    else:
        freq_t = np.full(n_samples, pitch, dtype=np.float64)

    start_phase = rng.uniform(0.0, 2.0 * np.pi)
    phase = start_phase + 2.0 * np.pi * np.cumsum(freq_t) / sample_rate
    clean_signal = (env * np.sin(phase).astype(np.float32)).astype(np.float32)

    active_mask = env > 0.5
    active_rms = float(np.sqrt(np.mean(clean_signal[active_mask] ** 2))) if np.any(active_mask) else 0.707

    audio = clean_signal
    if noise_type in ("qsb", "mixed"):
        audio = _apply_qsb_fading(audio, sample_rate, rng)

    if noise_type != "none" and noise_intensity is not None:
        if noise_type in ("white", "qsb"):
            unit_noise = _generate_colored_noise(n_samples, sample_rate, alpha=0.0, rng=rng)
        elif noise_type == "pink":
            unit_noise = _generate_colored_noise(n_samples, sample_rate, alpha=1.0, rng=rng)
        elif noise_type == "brown":
            unit_noise = _generate_colored_noise(n_samples, sample_rate, alpha=2.0, rng=rng)
        elif noise_type == "crackle":
            unit_noise = _generate_crackle_noise(n_samples, sample_rate, rng=rng)
        elif noise_type == "mixed":
            pink = _generate_colored_noise(n_samples, sample_rate, alpha=1.0, rng=rng)
            crackle = _generate_crackle_noise(n_samples, sample_rate, rng=rng)
            unit_noise = 0.65 * pink + 0.35 * crackle
            unit_noise /= max(float(np.sqrt(np.mean(unit_noise ** 2))), 1e-8)

        noise_rms = active_rms / (10.0 ** (noise_intensity / 20.0))
        audio = audio + noise_rms * unit_noise

    ref = float(np.percentile(np.abs(audio), 99.5))
    if ref > 1e-8:
        audio = audio * (0.85 / ref)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    meta: dict[str, Any] = {
        "text": clean_text,
        "sample_rate": sample_rate,
        "duration_sec": round(n_samples / sample_rate, 3),
        "pitch_hz": round(float(pitch), 1),
        "freq_range_hz": (round(float(freq_t.min()), 1), round(float(freq_t.max()), 1)),
        "wpm_target": round(float(speed), 1),
        "wpm_range": (round(min(used_wpms), 1), round(max(used_wpms), 1)),
        "snr_db": None if (noise_type == "none" or noise_intensity is None) else float(noise_intensity),
        "noise_type": noise_type,
        "speed_deviation": speed_deviation,
        "drift": drift,
    }
    return audio, meta


def _sample_range(
    val: Union[float, Tuple[float, float]], rng: np.random.Generator
) -> float:
    if isinstance(val, (tuple, list)):
        lo, hi = float(val[0]), float(val[1])
        return lo if hi <= lo else float(rng.uniform(lo, hi))
    return float(val)


def _plan_clip_marks(
    text: str,
    sample_rate: int,
    wpm: float,
    speed_deviation: bool,
    farnsworth: bool,
    long_pause_prob: float,
    long_pause_sec: Union[float, Tuple[float, float]],
    long_pause_token: str,
    pad_sec: Union[float, Tuple[float, float]],
    empty_duration_sec: Union[float, Tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], int, str, int, tuple[float, float]]:
    """
    Plans (start_sample, mark_len) intervals for one clip without allocating audio yet.
    Returns: (mark_spans, total_samples, clean_text, num_long_pauses, wpm_range)
    """
    raw = text.upper()
    # Split into valid words while remembering whether each gap was an explicit long_pause_token
    words: list[str] = []
    seps: list[str] = []  # len(seps) == max(0, len(words) - 1)
    cur_chars: list[str] = []
    pending_sep: Optional[str] = None

    for ch in raw:
        if ch == long_pause_token:
            if cur_chars:
                words.append("".join(cur_chars))
                cur_chars.clear()
                pending_sep = long_pause_token
            elif words:
                pending_sep = long_pause_token
        elif ch.isspace():
            if cur_chars:
                words.append("".join(cur_chars))
                cur_chars.clear()
                if pending_sep != long_pause_token:
                    pending_sep = " "
        elif ch in MORSE_CODE:
            if not cur_chars and words:
                seps.append(pending_sep if pending_sep is not None else " ")
                pending_sep = None
            cur_chars.append(ch)
    if cur_chars:
        words.append("".join(cur_chars))

    # Dead air / empty clip
    if not words:
        dur_sec = _sample_range(empty_duration_sec, rng)
        total_samples = max(int(0.1 * sample_rate), int(round(dur_sec * sample_rate)))
        return [], total_samples, "", 0, (round(float(wpm), 1), round(float(wpm), 1))

    base_dit_sec = 1.2 / max(float(wpm), 1.0)
    min_elem_samples = max(4, int(0.008 * sample_rate))
    fw_mult = float(rng.uniform(1.5, 2.5)) if farnsworth else 1.0

    # Schedule of (duration_value, is_mark, is_abs_seconds)
    events: list[tuple[float, bool, bool]] = []
    out_parts: list[str] = []
    num_long_pauses = 0

    for w_idx, word in enumerate(words):
        out_parts.append(word)
        for c_idx, ch in enumerate(word):
            pattern = MORSE_CODE[ch]
            for e_idx, sym in enumerate(pattern):
                events.append((1.0 if sym == "." else 3.0, True, False))
                if e_idx < len(pattern) - 1:
                    events.append((1.0, False, False))           # intra-character gap
            if c_idx < len(word) - 1:
                events.append((3.0 * fw_mult, False, False))     # inter-character gap

        if w_idx < len(words) - 1:
            sep = seps[w_idx]
            is_lp = (sep == long_pause_token) or (
                long_pause_prob > 0.0 and rng.random() < long_pause_prob
            )
            if is_lp:
                out_parts.append(long_pause_token)
                events.append((_sample_range(long_pause_sec, rng), False, True))
                num_long_pauses += 1
            else:
                out_parts.append(" ")
                events.append((7.0 * fw_mult, False, False))     # word gap

    clean_text = "".join(out_parts)
    n_events = len(events)

    if speed_deviation:
        drift_slope = float(rng.uniform(-0.12, 0.12))
        t_ev = np.linspace(-0.5, 0.5, n_events, dtype=np.float64) if n_events > 1 else np.zeros(1)
        slow_wpm_scale = 1.0 + drift_slope * t_ev
        jitters = rng.uniform(0.88, 1.12, size=n_events)
        scales = np.clip(slow_wpm_scale * jitters, 0.72, 1.35)
    else:
        scales = np.ones(n_events, dtype=np.float64)

    lead_pad = max(0, int(round(_sample_range(pad_sec, rng) * sample_rate)))
    trail_pad = max(0, int(round(_sample_range(pad_sec, rng) * sample_rate)))

    pos = lead_pad
    mark_spans: list[tuple[int, int]] = []
    min_wpm = float("inf")
    max_wpm = 0.0

    for idx, (val, is_mark, is_abs_sec) in enumerate(events):
        if is_abs_sec:
            n_samp = max(min_elem_samples, int(round(val * sample_rate)))
        else:
            sc = float(scales[idx])
            dur_sec = base_dit_sec * val * sc
            n_samp = max(min_elem_samples, int(round(dur_sec * sample_rate)))
            eff_wpm = 1.2 / (base_dit_sec * sc)
            if eff_wpm < min_wpm:
                min_wpm = eff_wpm
            if eff_wpm > max_wpm:
                max_wpm = eff_wpm

        if is_mark:
            mark_spans.append((pos, n_samp))
        pos += n_samp

    total_samples = max(1, pos + trail_pad)
    if not math.isfinite(min_wpm):
        min_wpm = max_wpm = float(wpm)

    return mark_spans, total_samples, clean_text, num_long_pauses, (round(min_wpm, 1), round(max_wpm, 1))


@torch.no_grad()
def generate_morse_batch(
    texts: Sequence[str],
    pitches: Sequence[float],
    speeds: Sequence[float],
    noise_intensities: Sequence[Optional[float]],
    noise_types: Sequence[str],
    speed_deviations: Optional[Sequence[bool]] = None,
    drifts: Optional[Sequence[bool]] = None,
    farnsworth: Optional[Sequence[bool]] = None,
    long_pause_prob: float = 0.0,
    long_pause_sec: Union[float, Tuple[float, float]] = (1.5, 4.0),
    long_pause_token: str = "\n",
    sample_rate: int = 8000,
    pad_sec: Union[float, Tuple[float, float]] = (0.15, 0.35),
    empty_duration_sec: Union[float, Tuple[float, float]] = (1.5, 4.0),
    seed: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    return_meta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[str], Optional[list[dict[str, Any]]]]:
    """
    Batched GPU/CPU Morse audio synthesizer matching `generate_morse_sample` acoustics.
    Returns (audio_batch [B, T], lengths [B], clean_texts, metas_or_None).
    """
    B = len(texts)
    if B == 0:
        raise ValueError("generate_morse_batch requires at least one text entry.")

    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    t_gen = torch.Generator(device=dev)
    t_gen.manual_seed(int(rng.integers(0, 2**31 - 1)))

    speed_devs = list(speed_deviations) if speed_deviations is not None else [False] * B
    drift_flags = list(drifts) if drifts is not None else [False] * B
    fw_flags = list(farnsworth) if farnsworth is not None else [False] * B
    nt_list = list(noise_types)
    snr_list = list(noise_intensities)

    for nt in nt_list:
        if nt not in NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {nt!r}")

    # 1. Plan timing spans on CPU and fill a single contiguous (B, max_len) envelope buffer
    all_spans: list[list[tuple[int, int]]] = []
    lengths_list: list[int] = []
    clean_texts: list[str] = []
    num_lps: list[int] = []
    wpm_ranges: list[tuple[float, float]] = []

    for i in range(B):
        spans, total_samp, clean_txt, n_lp, wpm_rng = _plan_clip_marks(
            text=texts[i],
            sample_rate=sample_rate,
            wpm=float(speeds[i]),
            speed_deviation=bool(speed_devs[i]),
            farnsworth=bool(fw_flags[i]),
            long_pause_prob=float(long_pause_prob),
            long_pause_sec=long_pause_sec,
            long_pause_token=long_pause_token,
            pad_sec=pad_sec,
            empty_duration_sec=empty_duration_sec,
            rng=rng,
        )
        all_spans.append(spans)
        lengths_list.append(total_samp)
        clean_texts.append(clean_txt)
        num_lps.append(n_lp)
        wpm_ranges.append(wpm_rng)

    max_len = max(lengths_list)
    if dev.type == "cuda":
        env_cpu = torch.zeros((B, max_len), dtype=torch.float32, pin_memory=True)
        env_np = env_cpu.numpy()
    else:
        env_cpu = None
        env_np = np.zeros((B, max_len), dtype=np.float32)
    ramp_max = int(sample_rate * 5.0 / 1000.0)

    for i, spans in enumerate(all_spans):
        row = env_np[i]
        for pos, n_samp in spans:
            row[pos : pos + n_samp] = 1.0
            ramp_len = min(ramp_max, n_samp // 4)
            if ramp_len > 0:
                rise = _get_raised_cosine_ramp(ramp_len)
                row[pos : pos + ramp_len] = rise
                row[pos + n_samp - ramp_len : pos + n_samp] = rise[::-1]

    env = env_cpu.to(dev, non_blocking=True) if env_cpu is not None else torch.from_numpy(env_np).to(dev)
    lengths = torch.tensor(lengths_list, dtype=torch.long, device=dev)
    t_idx = torch.arange(max_len, device=dev, dtype=torch.long)
    valid_mask = t_idx.unsqueeze(0) < lengths.unsqueeze(1)
    valid_f = valid_mask.to(torch.float32)
    valid_counts = lengths.clamp(min=1).to(torch.float32)

    # 2. Vectorized continuous-phase carrier synthesis on target device (float64 phase)
    pitches_t = torch.tensor(
        [float(np.clip(p, 100.0, sample_rate * 0.45)) for p in pitches],
        dtype=torch.float64,
        device=dev,
    )
    start_phases = torch.rand((B,), device=dev, dtype=torch.float64, generator=t_gen) * (2.0 * math.pi)
    t_sec_64 = t_idx.to(torch.float64).unsqueeze(0) / float(sample_rate)

    any_drift = any(drift_flags)
    freq_t: Optional[torch.Tensor] = None
    if any_drift:
        drift_mask = torch.tensor(drift_flags, dtype=torch.bool, device=dev).unsqueeze(1)
        lin_drift = -35.0 + 70.0 * torch.rand((B,), device=dev, dtype=torch.float64, generator=t_gen)
        wob_hz = 3.0 + 9.0 * torch.rand((B,), device=dev, dtype=torch.float64, generator=t_gen)
        wob_rate = 0.12 + 0.33 * torch.rand((B,), device=dev, dtype=torch.float64, generator=t_gen)
        wob_phase = torch.rand((B,), device=dev, dtype=torch.float64, generator=t_gen) * (2.0 * math.pi)

        denom = (lengths.clamp(min=2) - 1).to(torch.float64).unsqueeze(1)
        t_norm = (t_idx.to(torch.float64).unsqueeze(0) / denom).clamp(max=1.0)

        drifted_freq = (
            pitches_t.unsqueeze(1)
            + lin_drift.unsqueeze(1) * (t_norm - 0.5)
            + wob_hz.unsqueeze(1) * torch.sin(2.0 * math.pi * wob_rate.unsqueeze(1) * t_sec_64 + wob_phase.unsqueeze(1))
        ).clamp(100.0, sample_rate * 0.45)

        freq_t = torch.where(drift_mask, drifted_freq, pitches_t.unsqueeze(1).expand(B, max_len))
        phase = start_phases.unsqueeze(1) + (2.0 * math.pi / float(sample_rate)) * torch.cumsum(freq_t, dim=1)
        if not return_meta:
            freq_t = None
    else:
        phase = start_phases.unsqueeze(1) + 2.0 * math.pi * pitches_t.unsqueeze(1) * t_sec_64

    clean_signal = env * torch.sin(phase).to(torch.float32)

    # Measure active tone RMS before QSB fading so SNR calibration matches generate_morse_sample
    active_mask = (env > 0.5) & valid_mask
    active_count = active_mask.sum(dim=1)
    active_sq = (clean_signal.square() * active_mask.to(torch.float32)).sum(dim=1)
    active_rms = torch.where(
        active_count > 0,
        torch.sqrt(active_sq / active_count.clamp(min=1).to(torch.float32)),
        torch.full((B,), 0.70710678, device=dev, dtype=torch.float32),
    )

    audio = clean_signal

    # 3. QSB fading on GPU
    qsb_flags = [nt in ("qsb", "mixed") for nt in nt_list]
    if any(qsb_flags):
        t_sec_32 = t_sec_64.to(torch.float32)
        f1 = 0.12 + 0.23 * torch.rand((B, 1), device=dev, dtype=torch.float32, generator=t_gen)
        f2 = 0.30 + 0.45 * torch.rand((B, 1), device=dev, dtype=torch.float32, generator=t_gen)
        p1 = torch.rand((B, 1), device=dev, dtype=torch.float32, generator=t_gen) * (2.0 * math.pi)
        p2 = torch.rand((B, 1), device=dev, dtype=torch.float32, generator=t_gen) * (2.0 * math.pi)
        fade = (0.58 + 0.28 * torch.sin(2.0 * math.pi * f1 * t_sec_32 + p1) + 0.14 * torch.sin(2.0 * math.pi * f2 * t_sec_32 + p2)).clamp(0.12, 1.0)
        qsb_mask = torch.tensor(qsb_flags, dtype=torch.bool, device=dev).unsqueeze(1)
        audio = torch.where(qsb_mask, audio * fade, audio)

    # 4. Calibrated additive noise (white, pink, brown, crackle, qsb, mixed) on GPU
    has_noise_list = [nt != "none" and snr_list[i] is not None for i, nt in enumerate(nt_list)]
    if any(has_noise_list):
        def _normalize_valid_rms(x: torch.Tensor) -> torch.Tensor:
            x_v = x * valid_f
            mean = x_v.sum(dim=1, keepdim=True) / valid_counts.unsqueeze(1)
            x_c = (x_v - mean) * valid_f
            rms = torch.sqrt(x_c.square().sum(dim=1, keepdim=True) / valid_counts.unsqueeze(1)).clamp(min=1e-8)
            return x_c / rms

        # Base white noise & colored noise via power-of-2 batched FFT
        # (prevents cuFFT plan cache from leaking VRAM on arbitrary sequence lengths)
        alphas = [
            1.0 if nt in ("pink", "mixed") else (2.0 if nt == "brown" else 0.0)
            for nt in nt_list
        ]
        colored_rows = [i for i, a in enumerate(alphas) if a > 0.0]
        if colored_rows and max_len > 1:
            if dev.type == "cuda" and torch.backends.cuda.cufft_plan_cache.max_size > 32:
                torch.backends.cuda.cufft_plan_cache.max_size = 32
            n_col = len(colored_rows)
            n_fft = 1 << (max_len - 1).bit_length()
            white_fft = torch.randn((n_col, n_fft), device=dev, dtype=torch.float32, generator=t_gen)
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate), device=dev)
            alpha_t = torch.tensor([alphas[i] for i in colored_rows], dtype=torch.float32, device=dev).unsqueeze(1)
            spec = torch.fft.rfft(white_fft, dim=1)
            scale_f = torch.zeros((n_col, freqs.numel()), device=dev, dtype=torch.float32)
            scale_f[:, 1:] = freqs[1:].unsqueeze(0).pow(-alpha_t / 2.0)
            colored = torch.fft.irfft(spec * scale_f, n=n_fft, dim=1)[:, :max_len]
            if n_col == B:
                base_noise = colored
            else:
                base_noise = torch.randn((B, max_len), device=dev, dtype=torch.float32, generator=t_gen)
                base_noise[torch.tensor(colored_rows, dtype=torch.long, device=dev)] = colored
        else:
            base_noise = torch.randn((B, max_len), device=dev, dtype=torch.float32, generator=t_gen)

        unit_noise = _normalize_valid_rms(base_noise)

        # Crackle pops (for "crackle" and "mixed") — compute only for crackle/mixed rows
        crk_rows = [
            i for i in range(B) if has_noise_list[i] and nt_list[i] in ("crackle", "mixed")
        ]
        if crk_rows:
            n_crk = len(crk_rows)
            crk_idx_t = torch.tensor(crk_rows, dtype=torch.long, device=dev)
            crk_valid_f = valid_f[crk_idx_t]
            crk_valid_counts = valid_counts[crk_idx_t].unsqueeze(1)

            def _norm_crk_rms(x: torch.Tensor) -> torch.Tensor:
                x_v = x * crk_valid_f
                mean = x_v.sum(dim=1, keepdim=True) / crk_valid_counts
                x_c = (x_v - mean) * crk_valid_f
                rms = torch.sqrt(x_c.square().sum(dim=1, keepdim=True) / crk_valid_counts).clamp(min=1e-8)
                return x_c / rms

            crackle_bg = _norm_crk_rms(
                torch.randn((n_crk, max_len), device=dev, dtype=torch.float32, generator=t_gen)
            )
            crackle_bursts = torch.zeros((n_crk, max_len), device=dev, dtype=torch.float32)
            max_pop = max(2, int(0.015 * sample_rate))
            min_pop = max(1, int(0.002 * sample_rate))

            b_idx_parts: list[np.ndarray] = []
            starts_parts: list[np.ndarray] = []
            plens_parts: list[np.ndarray] = []
            taus_parts: list[np.ndarray] = []
            amps_parts: list[np.ndarray] = []

            for local_i, orig_i in enumerate(crk_rows):
                L_i = lengths_list[orig_i]
                n_pops = max(1, int((L_i / float(sample_rate)) * float(rng.uniform(2.5, 7.0))))
                b_idx_parts.append(np.full(n_pops, local_i, dtype=np.int64))
                starts_parts.append(rng.integers(0, max(1, L_i - 1), size=n_pops, dtype=np.int64))
                plens_parts.append(rng.integers(min_pop, max_pop + 1, size=n_pops, dtype=np.int64))
                taus_parts.append(rng.uniform(0.0005, 0.004, size=n_pops).astype(np.float32))
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_pops)
                amps_parts.append((signs * rng.uniform(2.5, 9.0, size=n_pops)).astype(np.float32))

            if b_idx_parts:
                b_idx_t = torch.from_numpy(np.concatenate(b_idx_parts)).to(dev)
                starts_t = torch.from_numpy(np.concatenate(starts_parts)).to(dev)
                plens_t = torch.from_numpy(np.concatenate(plens_parts)).to(dev)
                taus_t = torch.from_numpy(np.concatenate(taus_parts)).to(dev)
                amps_t = torch.from_numpy(np.concatenate(amps_parts)).to(dev)

                k = torch.arange(max_pop, device=dev, dtype=torch.long).unsqueeze(0)
                t_pop = k.to(torch.float32) / float(sample_rate)
                pos = starts_t.unsqueeze(1) + k
                crk_lengths = lengths[crk_idx_t]
                clip_lens_pop = crk_lengths[b_idx_t].unsqueeze(1)
                in_bounds = (k < plens_t.unsqueeze(1)) & (pos < clip_lens_pop)
                rand_mod = 0.5 + 0.5 * torch.rand((b_idx_t.numel(), max_pop), device=dev, generator=t_gen)
                vals = amps_t.unsqueeze(1) * torch.exp(-t_pop / taus_t.unsqueeze(1)) * rand_mod
                vals = vals * in_bounds.to(torch.float32)

                flat_idx = b_idx_t.unsqueeze(1) * max_len + pos.clamp(max=max_len - 1)
                crackle_bursts.view(-1).scatter_add_(0, flat_idx.reshape(-1), vals.reshape(-1))

            crackle_unit = _norm_crk_rms(0.55 * crackle_bg + crackle_bursts)
            is_mixed_crk = torch.tensor(
                [nt_list[i] == "mixed" for i in crk_rows], dtype=torch.bool, device=dev
            ).unsqueeze(1)
            mixed_unit = _norm_crk_rms(0.65 * unit_noise[crk_idx_t] + 0.35 * crackle_unit)
            unit_noise[crk_idx_t] = torch.where(is_mixed_crk, mixed_unit, crackle_unit)

        snr_vals = torch.tensor(
            [0.0 if s is None else float(s) for s in snr_list],
            dtype=torch.float32,
            device=dev,
        )
        has_noise_mask = torch.tensor(has_noise_list, dtype=torch.bool, device=dev).unsqueeze(1)
        noise_rms = active_rms / torch.pow(10.0, snr_vals / 20.0)
        audio = torch.where(has_noise_mask, audio + noise_rms.unsqueeze(1) * unit_noise, audio)

    # 5. Exact per-clip 99.5th-percentile normalization ignoring padding
    q_idx = ((lengths - 1).to(torch.float32) * 0.995).round().long().clamp(min=0)
    max_d = max((L - 1) - int(round((L - 1) * 0.995)) for L in lengths_list)
    k_top = min(max_len, max(1, max_d + 3))
    if k_top <= 2048:
        abs_for_topk = audio.abs().masked_fill(~valid_mask, -1.0)
        top_vals, _ = abs_for_topk.topk(k_top, dim=1, largest=True, sorted=True)
        d_idx = (lengths - 1 - q_idx).clamp(0, k_top - 1)
        ref = top_vals.gather(1, d_idx.unsqueeze(1)).squeeze(1)
    else:
        abs_for_sort = audio.abs().masked_fill(~valid_mask, float("inf"))
        sorted_abs, _ = abs_for_sort.sort(dim=1)
        ref = sorted_abs.gather(1, q_idx.unsqueeze(1)).squeeze(1)
    scale = torch.where(ref > 1e-8, 0.85 / ref.clamp(min=1e-8), torch.ones_like(ref))
    audio = (audio * scale.unsqueeze(1)).clamp(-1.0, 1.0) * valid_f

    metas: Optional[list[dict[str, Any]]] = None
    if return_meta:
        metas = []
        freq_cpu = freq_t.cpu().numpy() if freq_t is not None else None
        for i in range(B):
            L_i = lengths_list[i]
            if freq_cpu is not None and drift_flags[i]:
                f_slice = freq_cpu[i, :L_i]
                f_range = (round(float(f_slice.min()), 1), round(float(f_slice.max()), 1))
            else:
                p_val = round(float(pitches[i]), 1)
                f_range = (p_val, p_val)
            metas.append(
                {
                    "text": clean_texts[i],
                    "sample_rate": sample_rate,
                    "duration_sec": round(L_i / float(sample_rate), 3),
                    "pitch_hz": round(float(pitches[i]), 1),
                    "freq_range_hz": f_range,
                    "wpm_target": round(float(speeds[i]), 1),
                    "wpm_range": wpm_ranges[i],
                    "snr_db": None if not has_noise_list[i] else float(snr_list[i]),
                    "noise_type": nt_list[i],
                    "speed_deviation": bool(speed_devs[i]),
                    "drift": bool(drift_flags[i]),
                    "farnsworth": bool(fw_flags[i]),
                    "num_long_pauses": num_lps[i],
                    "is_dead_air": len(clean_texts[i]) == 0,
                }
            )

    return audio, lengths, clean_texts, metas


def save_wav(path: str, audio: np.ndarray, sample_rate: int = 8000) -> None:
    """Saves float32 [-1, 1] audio to a 16-bit mono PCM WAV file."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="On-the-fly synthetic Morse code audio generator.")
    parser.add_argument("--data", required=True, help="Message to encode (e.g., 'CQ DE W1AW').")
    parser.add_argument("--pitch", type=float, default=700.0, help="Base tone pitch in Hz.")
    parser.add_argument("--speed", type=float, default=20.0, help="Speed in WPM (PARIS standard).")
    parser.add_argument(
        "--noise-intensity",
        type=float,
        default=10.0,
        help="SNR in dB (higher=cleaner, 0=equal power, negative=noisier).",
    )
    parser.add_argument("--noise-type", choices=NOISE_TYPES, default="white", help="Background noise type.")
    parser.add_argument("--speed-deviation", action="store_true", help="Enable human fist jitter and slow speed drift.")
    parser.add_argument("--drift", action="store_true", help="Enable continuous frequency drift.")
    parser.add_argument("--sample-rate", type=int, default=8000, help="Sample rate in Hz.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument("--out", default="sample.wav", help="Output WAV path.")
    args = parser.parse_args()

    audio, meta = generate_morse_sample(
        data=args.data,
        pitch=args.pitch,
        speed=args.speed,
        noise_intensity=args.noise_intensity,
        noise_type=args.noise_type,
        speed_deviation=args.speed_deviation,
        drift=args.drift,
        sample_rate=args.sample_rate,
        seed=args.seed,
    )
    save_wav(args.out, audio, sample_rate=args.sample_rate)
    print(f"Saved {args.out} ({meta['duration_sec']}s) -> {meta}")


if __name__ == "__main__":
    main()