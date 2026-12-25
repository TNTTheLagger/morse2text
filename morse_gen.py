from __future__ import annotations

import argparse
import wave
from typing import Any, Optional

import numpy as np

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
        rise = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_len, dtype=np.float32)))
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
        scale[1:] = 1.0 / (freqs[1:] ** (alpha / 2.0))  # amplitude scales as 1 / f^(alpha/2)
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
    """
    Generate one labeled Morse audio sample in memory (float32, range ~[-1, 1]).

    Args:
        data: Text to encode as Morse code (A-Z, 0-9, basic punctuation).
        pitch: Base tone frequency in Hz (e.g., 300.0 - 1500.0).
        speed: Base speed in WPM (PARIS standard).
        noise_intensity: Target SNR in dB measured against active tone RMS.
            Lower or negative = noisier (e.g., 20=very clean, 0=equal power, -8=heavy noise).
            Pass None to disable additive noise completely.
        noise_type: One of ("none", "white", "pink", "brown", "crackle", "qsb", "mixed").
        speed_deviation: If True, adds per-element human "fist" jitter and slight speed drift.
        drift: If True, adds smooth oscillator frequency drift across the clip.
        sample_rate: Audio sample rate in Hz (8000 is lean and great for neural Morse models).
        pad_sec: Leading and trailing silence in seconds.
        seed: Optional integer seed for reproducible validation samples.

    Returns:
        (audio, metadata) where audio is a 1D np.float32 array.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {noise_type!r}")
    if not (100.0 <= pitch <= sample_rate * 0.45):
        raise ValueError(f"pitch must be between 100 and {sample_rate * 0.45:.0f} Hz")

    rng = np.random.default_rng(seed)

    # 1. Build amplitude envelope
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

    # 2. Generate carrier tone with continuous-phase frequency drift (no clicks!)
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

    # Integrate instantaneous frequency in float64 so phase never jumps or loses precision
    start_phase = rng.uniform(0.0, 2.0 * np.pi)
    phase = start_phase + 2.0 * np.pi * np.cumsum(freq_t) / sample_rate
    clean_signal = (env * np.sin(phase).astype(np.float32)).astype(np.float32)

    # Measure active tone RMS *before* fading so SNR stays meaningful
    active_mask = env > 0.5
    active_rms = float(np.sqrt(np.mean(clean_signal[active_mask] ** 2))) if np.any(active_mask) else 0.707

    # 3. Apply fading (if requested) and add calibrated noise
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

    # 4. Safe level normalization (clips rare static spikes instead of crushing the tone)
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