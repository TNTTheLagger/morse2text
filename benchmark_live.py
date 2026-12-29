"""Exercise the streaming receiver with known Morse messages on CPU."""

import time
from pathlib import Path

import numpy as np
import torch

from morse_gen import MORSE_CODE, generate_morse_sample
from train_morse import LiveDecoder, compute_cer


MESSAGES = (("CQ DX K7ABC TEST", 513), ("HELLO WORLD 599", 701), ("QTH PARIS 73 TU", 962))
CONDITIONS = (("clean", False, None), ("jitter", True, None),
              ("10 dB", False, 10), ("0 dB", False, 0), ("-6 dB", True, -6))
SPEED_SEQUENCES = (
    (30, 30, 30, 30), (20, 40, 20, 40), (40, 20, 40, 20), (25, 55, 25, 55),
    (18, 48, 30, 70), (60, 35, 60, 35), (15, 30, 60, 15), (12, 48, 12, 48),
    (10, 20, 40, 70), (8, 12, 16, 24), (20, 30, 40, 50), (20, 60, 20, 60),
    (60, 20, 60, 20), (40, 80, 40, 80), (70, 30, 20, 12),
)


def error_rate(decoder, audio, message):
    # Count stray transcripts as errors in these single-station clips.
    text = " ".join(row.text for row in decoder.transcribe(audio))
    return compute_cer(message, text)


def changing_speeds(decoder):
    messages = ("CQ TEST K7ABC TU", "HELLO HI 599 SOS", "FAST TEST WORDS 73", "DE K1ABC 73 K")
    exact = 0
    print("Mean character error rate over four messages with one speed per word")
    for speeds in SPEED_SEQUENCES:
        errors = []
        for seed, message in enumerate(messages):
            # Each word contributes half of the seven-unit word space.
            audio = np.concatenate([
                generate_morse_sample(
                    word, pitch=701, speed=wpm, noise_type="none", pad_sec=4.2 / wpm,
                    sample_rate=decoder.cfg.sample_rate, seed=seed + i,
                )[0]
                for i, (word, wpm) in enumerate(zip(message.split(), speeds))
            ])
            errors.append(error_rate(decoder, audio, message))
        exact += errors.count(0.0)
        print(f"{' → '.join(map(str, speeds)):>17} WPM   {np.mean(errors):6.1%}", flush=True)
    print(f"{exact}/{len(messages) * len(SPEED_SEQUENCES)} exact transcripts.")


def weighted_signal(message, speed, hz, weight, seed, rate=8000):
    """Simulate a key that transfers part of every space to the preceding mark."""
    rng = np.random.default_rng(seed)
    segments = [np.zeros(rate // 5)]
    for i, char in enumerate(message):
        if char == " ":
            continue
        for j, symbol in enumerate(MORSE_CODE[char]):
            if i or j:
                gap = 1 if j else (7 if message[i - 1] == " " else 3)
                units = (gap - weight) * rng.uniform(0.91, 1.09)
                segments.append(np.zeros(round(units * rate * 1.2 / speed)))
            units = ((1 if symbol == "." else 3) + weight) * rng.uniform(0.91, 1.09)
            segments.append(np.ones(round(units * rate * 1.2 / speed)))
    envelope = np.concatenate(segments)
    ramp = np.hanning(round(rate * 0.005))
    envelope = np.convolve(envelope, ramp / ramp.sum(), mode="same")
    tone = np.sin(2 * np.pi * hz * np.arange(len(envelope)) / rate)
    return (0.3 * envelope * tone + rng.normal(0, 0.03, len(tone))).astype(np.float32)


def weighted_keying(decoder):
    print("Mean character error rate with long marks and short gaps")
    for weight in (0.2, 0.35, 0.5):
        errors = []
        for speed in (15, 20, 30, 45):
            for seed, (message, hz) in enumerate(MESSAGES):
                audio = weighted_signal(message, speed, hz, weight, seed, decoder.cfg.sample_rate)
                errors.append(error_rate(decoder, audio, message))
        print(f"Mark extended by {weight:.0%} of a dot   {np.mean(errors):6.1%}"
              f"   {errors.count(0.0)}/{len(errors)} exact", flush=True)


def parallel_signals(decoder):
    """Count a mix only if both texts and frequencies match with no stray rows."""
    print("Exact two-station mixes at 17, 30, 55 and 70 WPM with three seeds per speed")
    total = exact = 0
    for spacing in (14, 18, 21, 25, 30, 35, 40, 45, 50, 55, 60):
        expected = [(1260 - spacing, "HELLO 73 TU"), (1260, "CQ DX K7ABC")]
        successes = trials = 0
        for speed in (17, 30, 55, 70):
            for seed in range(1, 4):
                weak, strong = [
                    generate_morse_sample(text, pitch=hz, speed=wpm, seed=key,
                                          noise_type="none", sample_rate=decoder.cfg.sample_rate)[0]
                    for (hz, text), wpm, key in zip(expected, (speed + 1, speed), (seed + 2, seed))
                ]
                mix = np.zeros(max(len(weak), len(strong)), np.float32)
                mix[:len(strong)] += 0.6 * strong
                mix[:len(weak)] += 0.39 * weak
                rows = sorted(decoder.transcribe(mix), key=lambda row: row.hz)
                if len(rows) == 2 and all(abs(row.hz - hz) <= 3 and row.text == text
                                          for row, (hz, text) in zip(rows, expected)):
                    successes += 1
                trials += 1
        print(f"{spacing:2d} Hz   {successes:2d}/{trials}", flush=True)
        exact += successes
        total += trials
    print(f"{exact}/{total} exact two-station mixes.")


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    decoder = LiveDecoder(Path(__file__).with_name("morse_128x16V2.pt"), "cpu")
    print("Mean character error rate over three messages. The -6 dB case also has jitter.")
    print("WPM " + "".join(f"{name:>10}" for name, _, _ in CONDITIONS))
    duration = elapsed = 0.0
    for speed in (20, 30, 40, 50, 60, 70):
        scores = []
        for _, jitter, snr in CONDITIONS:
            errors = []
            for seed, (message, hz) in enumerate(MESSAGES):
                audio, _ = generate_morse_sample(
                    message, pitch=hz, speed=speed, speed_deviation=jitter,
                    noise_intensity=snr, noise_type="white", seed=seed,
                    sample_rate=decoder.cfg.sample_rate,
                )
                start = time.perf_counter()
                errors.append(error_rate(decoder, audio, message))
                elapsed += time.perf_counter() - start
                duration += len(audio) / decoder.cfg.sample_rate
            scores.append(np.mean(errors))
        print(f"{speed:3d} " + "".join(f"{score:10.1%}" for score in scores), flush=True)
    print(f"Decoded {duration:.1f} s of audio in {elapsed:.1f} s on CPU.")
    changing_speeds(decoder)
    weighted_keying(decoder)
    parallel_signals(decoder)


if __name__ == "__main__":
    main()
