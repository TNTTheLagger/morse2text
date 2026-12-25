from __future__ import annotations

import argparse
import math
import wave
from typing import Any, Optional, Sequence, Union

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

# Precomputed alternating [mark, intra-gap, mark, ..., mark] dit durations per symbol
_CHAR_DITS: dict[str, tuple[float, ...]] = {}
for _ch, _pat in MORSE_CODE.items():
    _seq: list[float] = []
    for _i, _sym in enumerate(_pat):
        _seq.append(1.0 if _sym == "." else 3.0)
        if _i < len(_pat) - 1:
            _seq.append(1.0)
    _CHAR_DITS[_ch] = tuple(_seq)

NOISE_TYPES = ("none", "white", "pink", "brown", "crackle", "qsb", "mixed")
_NOISE_SET = set(NOISE_TYPES)


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None and str(device) != "auto":
        return torch.device(device)
    if torch.utils.data.get_worker_info() is None and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _broadcast_param(
    val: Union[Any, Sequence[Any]], batch_size: int, name: str
) -> list[Any]:
    if isinstance(val, (list, tuple)):
        if len(val) != batch_size:
            raise ValueError(f"{name} length ({len(val)}) must match batch size ({batch_size})")
        return list(val)
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return [val.item()] * batch_size
        if len(val) != batch_size:
            raise ValueError(f"{name} length ({len(val)}) must match batch size ({batch_size})")
        return val.tolist()
    if isinstance(val, torch.Tensor):
        if val.ndim == 0:
            return [val.item()] * batch_size
        if len(val) != batch_size:
            raise ValueError(f"{name} length ({len(val)}) must match batch size ({batch_size})")
        return val.detach().cpu().tolist()
    return [val] * batch_size


def _sample_range(
    spec: Union[float, tuple[float, float]], rng: np.random.Generator
) -> float:
    if isinstance(spec, (tuple, list)):
        lo, hi = float(spec[0]), float(spec[1])
        return lo if hi <= lo else float(rng.uniform(lo, hi))
    return float(spec)


def _next_fast_fft_len(n: int) -> int:
    """Smallest even 5-smooth length (2^a * 3^b * 5^c) >= n for optimal cuFFT speed."""
    if n <= 2:
        return 2
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            rem = (n + p35 - 1) // p35
            p2 = 2 if rem <= 2 else (1 << (rem - 1).bit_length())
            cand = p2 * p35
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def _build_mark_schedule(
    text: str,
    sample_rate: int,
    wpm: float,
    speed_deviation: bool,
    farnsworth: bool,
    long_pause_prob: float,
    long_pause_sec: tuple[float, float],
    long_pause_token: str,
    pad_sec: Union[float, tuple[float, float]],
    empty_duration_sec: Union[float, tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int, str, tuple[float, float], int, float, float]:
    """
    Fast CPU Morse timing parser with realistic long pauses, variable dead-air padding,
    Farnsworth spacing, and empty (pure dead-air) clip support.

    Marks and gaps strictly alternate (even indices = marks, odd indices = gaps),
    returning compact mark [start, end) arrays for GPU rendering.
    """
    lead_sec = max(0.0, _sample_range(pad_sec, rng))
    trail_sec = max(0.0, _sample_range(pad_sec, rng))

    # Split into explicit pause-separated lines, then words per line
    clean_lines: list[list[str]] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line_words: list[str] = []
        for raw_word in raw_line.upper().split():
            valid_chars = "".join(ch for ch in raw_word if ch in _CHAR_DITS)
            if valid_chars:
                line_words.append(valid_chars)
        if line_words:
            clean_lines.append(line_words)

    wpm_f = max(float(wpm), 1.0)

    # Pure dead-air / noise-only clip (empty CTC target)
    if not clean_lines:
        dur_sec = max(0.2, _sample_range(empty_duration_sec, rng))
        clip_len = max(16, int(round(dur_sec * sample_rate)))
        empty_arr = np.empty(0, dtype=np.int64)
        wpm_r = round(wpm_f, 1)
        return empty_arr, empty_arr, clip_len, "", (wpm_r, wpm_r), 0, dur_sec, 0.0

    # gap_types: 0 = mark or intra-char gap, 1 = inter-char gap, 2 = word gap, 3 = long pause
    dits_list: list[float] = []
    gap_types: list[int] = []
    out_tokens: list[str] = []
    num_long_pauses = 0
    first_word = True

    for line_words in clean_lines:
        for w_idx, word in enumerate(line_words):
            if not first_word:
                is_explicit_pause = w_idx == 0
                is_random_pause = (
                    (not is_explicit_pause)
                    and (long_pause_prob > 0.0)
                    and (float(rng.random()) < long_pause_prob)
                )
                if is_explicit_pause or is_random_pause:
                    dits_list.append(0.0)  # filled directly in seconds below
                    gap_types.append(3)
                    out_tokens.append(long_pause_token)
                    num_long_pauses += 1
                else:
                    dits_list.append(7.0)
                    gap_types.append(2)
                    out_tokens.append(" ")
            first_word = False
            out_tokens.append(word)

            for c_idx, ch in enumerate(word):
                if c_idx > 0:
                    dits_list.append(3.0)
                    gap_types.append(1)
                seq = _CHAR_DITS[ch]
                dits_list.extend(seq)
                gap_types.extend([0] * len(seq))

    clean_text = "".join(out_tokens)
    base_dit_sec = 1.2 / wpm_f
    min_elem_samples = max(4, int(0.008 * sample_rate))

    dits_arr = np.asarray(dits_list, dtype=np.float32)
    gtype_arr = np.asarray(gap_types, dtype=np.int8)
    n_events = dits_arr.size

    # Optional Farnsworth spacing (widens char/word gaps, keeps character dit speed intact)
    fw_word = 1.0
    if farnsworth:
        fw_char = float(rng.uniform(1.4, 2.8))
        fw_word = float(rng.uniform(1.4, 2.4))
        dits_arr[gtype_arr == 1] *= fw_char
        dits_arr[gtype_arr == 2] *= fw_word

    # Optional human fist jitter + slow speed drift
    if speed_deviation:
        drift_slope = float(rng.uniform(-0.12, 0.12))
        t_ev = np.linspace(-0.5, 0.5, n_events, dtype=np.float32) if n_events > 1 else np.zeros(1, dtype=np.float32)
        scale = (1.0 + drift_slope * t_ev) * rng.uniform(0.88, 1.12, size=n_events).astype(np.float32)
        np.clip(scale, 0.72, 1.35, out=scale)
        mark_scales = scale[0::2]
        wpm_range = (
            round(float(1.2 / (base_dit_sec * mark_scales.max())), 1),
            round(float(1.2 / (base_dit_sec * mark_scales.min())), 1),
        )
        n_samps = np.maximum(
            min_elem_samples,
            np.rint(dits_arr * (base_dit_sec * sample_rate) * scale).astype(np.int64),
        )
    else:
        wpm_r = round(wpm_f, 1)
        wpm_range = (wpm_r, wpm_r)
        n_samps = np.maximum(
            min_elem_samples,
            np.rint(dits_arr * (base_dit_sec * sample_rate)).astype(np.int64),
        )

    # Fill long pauses directly in seconds, staying strictly longer than normal word gaps
    if num_long_pauses > 0:
        lp_mask = gtype_arr == 3
        normal_word_sec = 7.0 * base_dit_sec * fw_word * (1.35 if speed_deviation else 1.0)
        lp_lo = max(float(long_pause_sec[0]), 2.2 * normal_word_sec)
        lp_hi = max(float(long_pause_sec[1]), lp_lo + 0.5)
        lp_durs = rng.uniform(lp_lo, lp_hi, size=num_long_pauses)
        n_samps[lp_mask] = np.maximum(
            min_elem_samples, np.rint(lp_durs * sample_rate).astype(np.int64)
        )

    lead_samples = int(round(lead_sec * sample_rate))
    trail_samples = int(round(trail_sec * sample_rate))

    ends = np.cumsum(n_samps, dtype=np.int64)
    if lead_samples > 0:
        ends += lead_samples

    # Even indices are marks; odd indices are gaps
    mark_ends = ends[0::2]
    mark_starts = np.empty_like(mark_ends)
    mark_starts[0] = lead_samples
    if mark_ends.size > 1:
        mark_starts[1:] = ends[1::2]

    clip_len = int(ends[-1]) + trail_samples
    return mark_starts, mark_ends, clip_len, clean_text, wpm_range, num_long_pauses, lead_sec, trail_sec


@torch.no_grad()
def _render_envelopes_gpu(
    m_clip: torch.Tensor,
    m_start: torch.Tensor,
    m_end: torch.Tensor,
    batch_size: int,
    t_max: int,
    sample_rate: int,
    device: torch.device,
    ramp_ms: float = 5.0,
) -> torch.Tensor:
    """
    Renders batched raised-cosine Morse envelopes on GPU using a single contiguous
    boxcar cumsum_ + edge-only ramp scatter. Handles empty/dead-air clips cleanly.
    """
    env = torch.zeros((batch_size, t_max), device=device, dtype=torch.float32)
    if m_start.numel() == 0:
        return env

    env_flat = env.view(-1)

    # 1. Exact boxcar marks via +1 at start, -1 at end, then in-place cumsum
    base_offset = m_clip * t_max
    ones = torch.ones_like(m_start, dtype=torch.float32)
    env_flat.scatter_add_(0, base_offset + m_start, ones)

    end_in_bounds = m_end < t_max
    end_vals = torch.where(end_in_bounds, -ones, torch.zeros_like(ones))
    end_idx = base_offset + torch.clamp(m_end, max=t_max - 1)
    env_flat.scatter_add_(0, end_idx, end_vals)
    env.cumsum_(dim=1)

    # 2. Apply raised-cosine ramps ONLY on the short mark edges (<= 40 samples at 8 kHz)
    max_ramp = int(sample_rate * ramp_ms / 1000.0)
    if max_ramp > 0:
        ramp_len = torch.clamp((m_end - m_start) // 4, max=max_ramp)
        k = torch.arange(max_ramp, device=device, dtype=torch.int64).unsqueeze(0)
        valid_k = k < ramp_len.unsqueeze(1)

        denom = torch.clamp(ramp_len - 1, min=1).unsqueeze(1).to(torch.float32)
        frac = torch.clamp(k.to(torch.float32) / denom, 0.0, 1.0)
        delta = torch.where(valid_k, -0.5 * (1.0 + torch.cos(math.pi * frac)), torch.zeros_like(frac))

        zeros_idx = torch.zeros_like(k)
        left_idx = torch.where(valid_k, (base_offset + m_start).unsqueeze(1) + k, zeros_idx)
        right_idx = torch.where(valid_k, (base_offset + m_end - 1).unsqueeze(1) - k, zeros_idx)

        delta_flat = delta.reshape(-1)
        env_flat.scatter_add_(0, left_idx.reshape(-1), delta_flat)
        env_flat.scatter_add_(0, right_idx.reshape(-1), delta_flat)

    return env


@torch.no_grad()
def _generate_colored_noise_gpu(
    alphas: torch.Tensor,
    sub_lengths: torch.Tensor,
    sub_mask: torch.Tensor,
    t_max: int,
    sample_rate: int,
    device: torch.device,
    gen: Optional[torch.Generator],
) -> torch.Tensor:
    """Direct frequency-domain 1 / f^alpha noise on GPU with 5-smooth FFT padding."""
    K = alphas.shape[0]
    n_fft = _next_fast_fft_len(t_max)
    n_bins = n_fft // 2 + 1

    re = torch.randn((K, n_bins), device=device, dtype=torch.float32, generator=gen)
    im = torch.randn((K, n_bins), device=device, dtype=torch.float32, generator=gen)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate, device=device, dtype=torch.float32)

    scale = torch.zeros((K, n_bins), device=device, dtype=torch.float32)
    scale[:, 1:] = freqs[1:].unsqueeze(0).pow(-alphas.unsqueeze(1) * 0.5)
    re.mul_(scale)
    im.mul_(scale)
    im[:, 0] = 0.0
    im[:, -1] = 0.0

    out = torch.fft.irfft(torch.complex(re, im), n=n_fft, dim=1)[:, :t_max]
    del re, im, scale

    denom = sub_lengths.unsqueeze(1).to(torch.float32).clamp_(min=1.0)
    mean = (out * sub_mask).sum(dim=1, keepdim=True) / denom
    out = (out - mean) * sub_mask
    rms = torch.sqrt((out.pow(2) * sub_mask).sum(dim=1, keepdim=True) / denom).clamp_(min=1e-8)
    out.div_(rms)
    return out


@torch.no_grad()
def _generate_crackle_noise_gpu(
    sub_lengths_np: np.ndarray,
    sub_lengths: torch.Tensor,
    sub_mask: torch.Tensor,
    t_max: int,
    sample_rate: int,
    device: torch.device,
    np_rng: np.random.Generator,
    gen: Optional[torch.Generator],
) -> torch.Tensor:
    """Batched QRN static pops on GPU with zero CPU-GPU syncs."""
    K = len(sub_lengths_np)
    denom = sub_lengths.unsqueeze(1).to(torch.float32).clamp_(min=1.0)

    noise = torch.randn((K, t_max), device=device, dtype=torch.float32, generator=gen)
    noise.mul_(sub_mask)
    bg_rms = torch.sqrt(noise.pow(2).sum(dim=1, keepdim=True) / denom).clamp_(min=1e-8)
    noise.mul_(0.55 / bg_rms)

    durations = sub_lengths_np.astype(np.float32) / float(sample_rate)
    pop_rates = np_rng.uniform(2.5, 7.0, size=K).astype(np.float32)
    n_pops_np = np.maximum(1, (durations * pop_rates).astype(np.int64))
    total_pops = int(n_pops_np.sum())

    if total_pops > 0:
        max_pop_len = max(1, int(math.ceil(0.015 * sample_rate)))
        clip_ids_np = np.repeat(np.arange(K, dtype=np.int64), n_pops_np)
        non_blocking = device.type == "cuda"
        clip_ids = torch.from_numpy(clip_ids_np).to(device, non_blocking=non_blocking)
        clip_lens = sub_lengths[clip_ids]

        starts = torch.floor(
            torch.rand((total_pops,), device=device, dtype=torch.float32, generator=gen)
            * torch.clamp(clip_lens - 1, min=1).to(torch.float32)
        ).to(torch.int64)
        pop_lens = torch.clamp(
            ((0.002 + 0.013 * torch.rand((total_pops,), device=device, dtype=torch.float32, generator=gen))
             * sample_rate).to(torch.int64),
            min=1,
            max=max_pop_len,
        )
        taus = 0.0005 + 0.0035 * torch.rand((total_pops, 1), device=device, dtype=torch.float32, generator=gen)
        signs = (torch.randint(0, 2, (total_pops, 1), device=device, generator=gen) * 2 - 1).to(torch.float32)
        amps = signs * (2.5 + 6.5 * torch.rand((total_pops, 1), device=device, dtype=torch.float32, generator=gen))

        k = torch.arange(max_pop_len, device=device, dtype=torch.int64).unsqueeze(0)
        t_pop = k.to(torch.float32) * (1.0 / float(sample_rate))
        jitter = 0.5 + 0.5 * torch.rand((total_pops, max_pop_len), device=device, dtype=torch.float32, generator=gen)
        bursts = amps * torch.exp(-t_pop / taus) * jitter

        pos = starts.unsqueeze(1) + k
        valid_pop = (k < pop_lens.unsqueeze(1)) & (pos < clip_lens.unsqueeze(1))
        bursts = torch.where(valid_pop, bursts, torch.zeros_like(bursts))

        flat_idx = (clip_ids.unsqueeze(1) * t_max + torch.clamp(pos, max=t_max - 1)).reshape(-1)
        noise.view(-1).scatter_add_(0, flat_idx, bursts.reshape(-1))

    noise.mul_(sub_mask)
    rms = torch.sqrt(noise.pow(2).sum(dim=1, keepdim=True) / denom).clamp_(min=1e-8)
    noise.div_(rms)
    return noise


@torch.no_grad()
def _normalize_995_percentile_gpu(
    audio: torch.Tensor,
    lengths: torch.Tensor,
    valid_mask: torch.Tensor,
    min_len_cpu: int,
) -> torch.Tensor:
    """Fast GPU 99.5th-percentile level normalization via strided topk."""
    _, T_max = audio.shape
    stride = max(1, min(min_len_cpu // 2048, T_max // 8192))

    if stride > 1:
        sub_audio = audio[:, ::stride]
        sub_mask = valid_mask[:, ::stride]
        sub_lengths = (lengths + (stride - 1)) // stride
        T_sub = sub_audio.shape[1]
    else:
        sub_audio = audio
        sub_mask = valid_mask
        sub_lengths = lengths
        T_sub = T_max

    abs_sub = torch.where(sub_mask, sub_audio.abs(), torch.full_like(sub_audio, -1.0))
    k_top = min(T_sub, int(math.ceil(0.005 * max(T_sub - 1, 0))) + 1)
    top_vals, _ = torch.topk(abs_sub, k=k_top, dim=1, largest=True, sorted=True)

    desc = 0.005 * torch.clamp(sub_lengths - 1, min=0).to(torch.float32)
    d_lo = torch.floor(desc).to(torch.int64)
    d_hi = torch.clamp(torch.ceil(desc).to(torch.int64), max=k_top - 1)
    w = desc - d_lo.to(torch.float32)

    v_lo = top_vals.gather(1, d_lo.unsqueeze(1)).squeeze(1)
    v_hi = top_vals.gather(1, d_hi.unsqueeze(1)).squeeze(1)
    ref = v_lo * (1.0 - w) + v_hi * w

    scale = torch.where(ref > 1e-8, 0.85 / ref.clamp(min=1e-8), torch.ones_like(ref))
    audio.mul_(scale.unsqueeze(1))
    audio.clamp_(-1.0, 1.0)
    audio.mul_(valid_mask.to(torch.float32))
    return audio


@torch.no_grad()
def generate_morse_batch(
    texts: Sequence[str],
    pitches: Union[float, Sequence[float]] = 700.0,
    speeds: Union[float, Sequence[float]] = 20.0,
    noise_intensities: Union[Optional[float], Sequence[Optional[float]]] = 10.0,
    noise_types: Union[str, Sequence[str]] = "white",
    speed_deviations: Union[bool, Sequence[bool]] = False,
    drifts: Union[bool, Sequence[bool]] = False,
    farnsworth: Union[bool, Sequence[bool]] = False,
    long_pause_prob: Union[float, Sequence[float]] = 0.0,
    long_pause_sec: tuple[float, float] = (1.5, 4.0),
    long_pause_token: str = "\n",
    sample_rate: int = 8000,
    pad_sec: Union[float, tuple[float, float]] = 0.25,
    empty_duration_sec: Union[float, tuple[float, float]] = (1.5, 4.0),
    seed: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = "auto",
    return_meta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[str], Optional[list[dict[str, Any]]]]:
    """
    High-throughput GPU batched Morse audio generator with realistic pauses & dead air.

    Args:
        texts: Sequence of strings to encode. Supports explicit '\\n' for guaranteed long
            pauses and empty strings "" for pure dead-air/noise-only clips.
        farnsworth: Stretches inter-character and word gaps while preserving character WPM.
        long_pause_prob: Probability (0.0 - 1.0) that any word space stretches into a long
            pause and emits `long_pause_token` in the returned `clean_texts`.
        long_pause_sec: (min_sec, max_sec) duration range for long pauses / transmission breaks.
        long_pause_token: Token emitted in `clean_texts` for long pauses ('\\n' recommended
            for new 48-token models; pass ' ' to stay compatible with 47-token models).
        pad_sec: Leading/trailing dead air in seconds. Pass a float for fixed padding or a
            (min_sec, max_sec) tuple to randomize start and end dead air independently.
        empty_duration_sec: Duration (or (min, max) range) in seconds for empty "" clips.
    """
    B = len(texts)
    if B == 0:
        raise ValueError("texts must be a non-empty sequence")

    dev = _resolve_device(device)
    non_blocking = dev.type == "cuda"

    pitch_list = [float(p) for p in _broadcast_param(pitches, B, "pitches")]
    speed_list = [float(s) for s in _broadcast_param(speeds, B, "speeds")]
    snr_list = _broadcast_param(noise_intensities, B, "noise_intensities")
    ntype_list = [str(nt) for nt in _broadcast_param(noise_types, B, "noise_types")]
    sdev_list = [bool(sd) for sd in _broadcast_param(speed_deviations, B, "speed_deviations")]
    drift_list = [bool(dr) for dr in _broadcast_param(drifts, B, "drifts")]
    fw_list = [bool(fw) for fw in _broadcast_param(farnsworth, B, "farnsworth")]
    lp_prob_list = [float(lp) for lp in _broadcast_param(long_pause_prob, B, "long_pause_prob")]

    max_pitch = sample_rate * 0.45
    for p in pitch_list:
        if not (100.0 <= p <= max_pitch):
            raise ValueError(f"pitch must be between 100 and {max_pitch:.0f} Hz, got {p}")
    for nt in ntype_list:
        if nt not in _NOISE_SET:
            raise ValueError(f"noise_type must be one of {NOISE_TYPES}, got {nt!r}")

    np_rng = np.random.default_rng(seed)
    torch_gen: Optional[torch.Generator] = None
    if seed is not None:
        torch_gen = torch.Generator(device=dev)
        torch_gen.manual_seed(int(seed))

    # 1. Build flat mark schedules on CPU (supports empty dead-air clips and long pauses)
    m_starts_parts: list[np.ndarray] = []
    m_ends_parts: list[np.ndarray] = []
    m_counts = np.empty(B, dtype=np.int64)
    clip_lengths = np.empty(B, dtype=np.int64)
    clean_texts: list[str] = []
    wpm_ranges: list[tuple[float, float]] = []
    lp_counts: list[int] = []
    pad_pairs: list[tuple[float, float]] = []

    for i in range(B):
        ms, me, clen, ctxt, wr, n_lp, l_pad, t_pad = _build_mark_schedule(
            text=texts[i],
            sample_rate=sample_rate,
            wpm=speed_list[i],
            speed_deviation=sdev_list[i],
            farnsworth=fw_list[i],
            long_pause_prob=lp_prob_list[i],
            long_pause_sec=long_pause_sec,
            long_pause_token=long_pause_token,
            pad_sec=pad_sec,
            empty_duration_sec=empty_duration_sec,
            rng=np_rng,
        )
        m_starts_parts.append(ms)
        m_ends_parts.append(me)
        m_counts[i] = ms.size
        clip_lengths[i] = clen
        clean_texts.append(ctxt)
        wpm_ranges.append(wr)
        lp_counts.append(n_lp)
        pad_pairs.append((round(l_pad, 3), round(t_pad, 3)))

    T_max = int(clip_lengths.max())
    min_len_cpu = int(clip_lengths.min())

    m_clip_np = np.repeat(np.arange(B, dtype=np.int64), m_counts)
    m_start_np = np.concatenate(m_starts_parts)
    m_end_np = np.concatenate(m_ends_parts)

    m_clip = torch.from_numpy(m_clip_np).to(dev, non_blocking=non_blocking)
    m_start = torch.from_numpy(m_start_np).to(dev, non_blocking=non_blocking)
    m_end = torch.from_numpy(m_end_np).to(dev, non_blocking=non_blocking)
    lengths = torch.from_numpy(clip_lengths).to(dev, non_blocking=non_blocking)

    t_i32 = torch.arange(T_max, device=dev, dtype=torch.int32).unsqueeze(0)
    valid_mask = t_i32 < lengths.to(torch.int32).unsqueeze(1)

    # 2. Render raised-cosine Morse envelopes on GPU
    env = _render_envelopes_gpu(m_clip, m_start, m_end, B, T_max, sample_rate, dev)

    # 3. Analytical float32 carrier + continuous-phase drift (zero float64, zero cumsum)
    pitch_np = np.asarray(pitch_list, dtype=np.float64)
    r_np = pitch_np / float(sample_rate)
    r_block_np = (1024.0 * r_np) % 1.0
    start_phase_np = np_rng.uniform(0.0, 2.0 * math.pi, size=B).astype(np.float32)

    r_t = torch.from_numpy(r_np.astype(np.float32)).to(dev, non_blocking=non_blocking).unsqueeze(1)
    r_block_t = torch.from_numpy(r_block_np.astype(np.float32)).to(dev, non_blocking=non_blocking).unsqueeze(1)
    start_phase_t = torch.from_numpy(start_phase_np).to(dev, non_blocking=non_blocking).unsqueeze(1)

    k_div = (t_i32 >> 10).to(torch.float32)
    k_rem = (t_i32 & 1023).to(torch.float32)
    cycles = r_block_t * k_div + r_t * k_rem
    del k_div, k_rem

    has_any_drift = any(drift_list)
    qsb_idx_list = [i for i, nt in enumerate(ntype_list) if nt in ("qsb", "mixed")]
    t_f32: Optional[torch.Tensor] = None
    if has_any_drift or qsb_idx_list:
        t_f32 = t_i32.to(torch.float32).mul_(1.0 / float(sample_rate))

    freq_ranges: Optional[list[tuple[float, float]]] = None
    if has_any_drift:
        assert t_f32 is not None
        drift_mask_np = np.asarray(drift_list, dtype=np.bool_)
        headroom = np.minimum(pitch_np - 100.0, max_pitch - pitch_np)
        lin_drift_np = np_rng.uniform(-35.0, 35.0, size=B)
        wob_hz_np = np_rng.uniform(3.0, 12.0, size=B)
        wob_rate_np = np_rng.uniform(0.12, 0.45, size=B)
        wob_phase_np = np_rng.uniform(0.0, 2.0 * math.pi, size=B)

        peak_dev = 0.5 * np.abs(lin_drift_np) + wob_hz_np
        shrink = np.where(peak_dev > headroom, headroom / np.maximum(peak_dev, 1e-6), 1.0)
        lin_drift_np = np.where(drift_mask_np, lin_drift_np * shrink, 0.0)
        wob_hz_np = np.where(drift_mask_np, wob_hz_np * shrink, 0.0)

        inv_dur_np = float(sample_rate) / np.maximum(clip_lengths - 1, 1).astype(np.float64)
        lin_t = torch.from_numpy(lin_drift_np.astype(np.float32)).to(dev, non_blocking=non_blocking).unsqueeze(1)
        inv_dur_t = torch.from_numpy(inv_dur_np.astype(np.float32)).to(dev, non_blocking=non_blocking).unsqueeze(1)
        wob_amp_t = torch.from_numpy((-(wob_hz_np / (2.0 * math.pi * wob_rate_np))).astype(np.float32)).to(
            dev, non_blocking=non_blocking
        ).unsqueeze(1)
        wob_omega_t = torch.from_numpy((2.0 * math.pi * wob_rate_np).astype(np.float32)).to(
            dev, non_blocking=non_blocking
        ).unsqueeze(1)
        wob_phase_t = torch.from_numpy(wob_phase_np.astype(np.float32)).to(dev, non_blocking=non_blocking).unsqueeze(1)

        cycles.add_(0.5 * lin_t * t_f32 * (t_f32 * inv_dur_t - 1.0))
        cycles.add_(wob_amp_t * torch.cos(wob_omega_t * t_f32 + wob_phase_t))

        if return_meta:
            freq_ranges = []
            u = np.linspace(0.0, 1.0, 256, dtype=np.float64)
            for i in range(B):
                if drift_mask_np[i]:
                    dur_i = max(clip_lengths[i] - 1, 1) / float(sample_rate)
                    f_grid = (
                        pitch_np[i]
                        + lin_drift_np[i] * (u - 0.5)
                        + wob_hz_np[i] * np.sin(2.0 * math.pi * wob_rate_np[i] * (u * dur_i) + wob_phase_np[i])
                    )
                    freq_ranges.append((round(float(f_grid.min()), 1), round(float(f_grid.max()), 1)))
                else:
                    p_r = round(pitch_list[i], 1)
                    freq_ranges.append((p_r, p_r))
    elif return_meta:
        freq_ranges = [(round(p, 1), round(p, 1)) for p in pitch_list]

    cycles.mul_(2.0 * math.pi).add_(start_phase_t).sin_()
    cycles.mul_(env)
    audio = cycles

    # Active tone RMS measured before fading (falls back to 0.707 on pure dead-air clips)
    active_mask = env > 0.5
    active_counts = active_mask.sum(dim=1)
    active_sq = (audio.pow(2) * active_mask.to(torch.float32)).sum(dim=1)
    active_rms = torch.where(
        active_counts > 0,
        torch.sqrt(active_sq / active_counts.clamp(min=1).to(torch.float32)),
        torch.full((B,), 0.707, device=dev, dtype=torch.float32),
    )
    del env, active_mask

    # 4. Apply QSB fading on GPU
    if qsb_idx_list:
        assert t_f32 is not None
        K = len(qsb_idx_list)
        f1_np = (2.0 * math.pi * np_rng.uniform(0.12, 0.35, size=K)).astype(np.float32)
        f2_np = (2.0 * math.pi * np_rng.uniform(0.30, 0.75, size=K)).astype(np.float32)
        p1_np = np_rng.uniform(0.0, 2.0 * math.pi, size=K).astype(np.float32)
        p2_np = np_rng.uniform(0.0, 2.0 * math.pi, size=K).astype(np.float32)

        f1 = torch.from_numpy(f1_np).to(dev, non_blocking=non_blocking).unsqueeze(1)
        f2 = torch.from_numpy(f2_np).to(dev, non_blocking=non_blocking).unsqueeze(1)
        p1 = torch.from_numpy(p1_np).to(dev, non_blocking=non_blocking).unsqueeze(1)
        p2 = torch.from_numpy(p2_np).to(dev, non_blocking=non_blocking).unsqueeze(1)

        fade = (0.58 + 0.28 * torch.sin(f1 * t_f32 + p1) + 0.14 * torch.sin(f2 * t_f32 + p2)).clamp_(0.12, 1.0)
        if K == B:
            audio.mul_(fade)
        else:
            qsb_idx = torch.tensor(qsb_idx_list, device=dev, dtype=torch.int64)
            audio[qsb_idx] *= fade
        del fade

    del t_f32

    # 5. Synthesize calibrated additive noise on GPU
    has_noise_list = [(ntype_list[i] != "none") and (snr_list[i] is not None) for i in range(B)]
    if any(has_noise_list):
        valid_f32 = valid_mask.to(torch.float32)

        white_idx_list = [i for i in range(B) if has_noise_list[i] and ntype_list[i] in ("white", "qsb")]
        colored_idx_list = [i for i in range(B) if has_noise_list[i] and ntype_list[i] in ("pink", "brown", "mixed")]
        crackle_idx_list = [i for i in range(B) if has_noise_list[i] and ntype_list[i] in ("crackle", "mixed")]

        snr_safe = [float(snr_list[i]) if has_noise_list[i] else 0.0 for i in range(B)]
        snr_t = torch.tensor(snr_safe, device=dev, dtype=torch.float32)
        has_noise_t = torch.tensor(has_noise_list, device=dev, dtype=torch.bool)
        noise_rms = torch.where(
            has_noise_t,
            active_rms / torch.pow(10.0, snr_t / 20.0),
            torch.zeros_like(active_rms),
        )

        # White noise ('white', 'qsb')
        if white_idx_list:
            K = len(white_idx_list)
            w_noise = torch.randn((K, T_max), device=dev, dtype=torch.float32, generator=torch_gen)
            if K == B:
                w_noise.mul_(valid_f32)
                w_denom = lengths.unsqueeze(1).to(torch.float32).clamp_(min=1.0)
                w_rms = torch.sqrt(w_noise.pow(2).sum(dim=1, keepdim=True) / w_denom).clamp_(min=1e-8)
                audio.add_(w_noise * (noise_rms.unsqueeze(1) / w_rms))
            else:
                w_idx = torch.tensor(white_idx_list, device=dev, dtype=torch.int64)
                w_mask = valid_f32[w_idx]
                w_noise.mul_(w_mask)
                w_denom = lengths[w_idx].unsqueeze(1).to(torch.float32).clamp_(min=1.0)
                w_rms = torch.sqrt(w_noise.pow(2).sum(dim=1, keepdim=True) / w_denom).clamp_(min=1e-8)
                audio[w_idx] += w_noise * (noise_rms[w_idx].unsqueeze(1) / w_rms)
            del w_noise

        # Colored noise ('pink', 'brown', plus pink part of 'mixed')
        colored_buf: Optional[torch.Tensor] = None
        if colored_idx_list:
            col_alphas = torch.tensor(
                [2.0 if ntype_list[i] == "brown" else 1.0 for i in colored_idx_list],
                device=dev,
                dtype=torch.float32,
            )
            if len(colored_idx_list) == B:
                colored_buf = _generate_colored_noise_gpu(
                    col_alphas, lengths, valid_f32, T_max, sample_rate, dev, torch_gen
                )
            else:
                c_idx = torch.tensor(colored_idx_list, device=dev, dtype=torch.int64)
                colored_buf = _generate_colored_noise_gpu(
                    col_alphas, lengths[c_idx], valid_f32[c_idx], T_max, sample_rate, dev, torch_gen
                )

            pure_col_pairs = [(p, i) for p, i in enumerate(colored_idx_list) if ntype_list[i] != "mixed"]
            if pure_col_pairs:
                if len(pure_col_pairs) == B:
                    audio.add_(colored_buf * noise_rms.unsqueeze(1))
                else:
                    p_pos = torch.tensor([p for p, _ in pure_col_pairs], device=dev, dtype=torch.int64)
                    b_ids = torch.tensor([i for _, i in pure_col_pairs], device=dev, dtype=torch.int64)
                    audio[b_ids] += colored_buf[p_pos] * noise_rms[b_ids].unsqueeze(1)

        # Crackle noise ('crackle', plus crackle part of 'mixed')
        if crackle_idx_list:
            crk_lens_np = clip_lengths[crackle_idx_list]
            if len(crackle_idx_list) == B:
                crackle_buf = _generate_crackle_noise_gpu(
                    crk_lens_np, lengths, valid_f32, T_max, sample_rate, dev, np_rng, torch_gen
                )
            else:
                k_idx = torch.tensor(crackle_idx_list, device=dev, dtype=torch.int64)
                crackle_buf = _generate_crackle_noise_gpu(
                    crk_lens_np, lengths[k_idx], valid_f32[k_idx], T_max, sample_rate, dev, np_rng, torch_gen
                )

            pure_crk_pairs = [(p, i) for p, i in enumerate(crackle_idx_list) if ntype_list[i] == "crackle"]
            if pure_crk_pairs:
                if len(pure_crk_pairs) == B:
                    audio.add_(crackle_buf * noise_rms.unsqueeze(1))
                else:
                    p_pos = torch.tensor([p for p, _ in pure_crk_pairs], device=dev, dtype=torch.int64)
                    b_ids = torch.tensor([i for _, i in pure_crk_pairs], device=dev, dtype=torch.int64)
                    audio[b_ids] += crackle_buf[p_pos] * noise_rms[b_ids].unsqueeze(1)

            mix_crk_pairs = [(p, i) for p, i in enumerate(crackle_idx_list) if ntype_list[i] == "mixed"]
            if mix_crk_pairs and colored_buf is not None:
                mix_col_pos = [p for p, i in enumerate(colored_idx_list) if ntype_list[i] == "mixed"]
                if len(mix_crk_pairs) == B:
                    blended = colored_buf.mul_(0.65).add_(crackle_buf, alpha=0.35)
                    m_denom = lengths.unsqueeze(1).to(torch.float32).clamp_(min=1.0)
                    m_rms = torch.sqrt(blended.pow(2).sum(dim=1, keepdim=True) / m_denom).clamp_(min=1e-8)
                    audio.add_(blended * (noise_rms.unsqueeze(1) / m_rms))
                else:
                    c_pos = torch.tensor(mix_col_pos, device=dev, dtype=torch.int64)
                    k_pos = torch.tensor([p for p, _ in mix_crk_pairs], device=dev, dtype=torch.int64)
                    b_ids = torch.tensor([i for _, i in mix_crk_pairs], device=dev, dtype=torch.int64)
                    blended = 0.65 * colored_buf[c_pos] + 0.35 * crackle_buf[k_pos]
                    m_denom = lengths[b_ids].unsqueeze(1).to(torch.float32).clamp_(min=1.0)
                    m_rms = torch.sqrt(blended.pow(2).sum(dim=1, keepdim=True) / m_denom).clamp_(min=1e-8)
                    audio[b_ids] += blended * (noise_rms[b_ids].unsqueeze(1) / m_rms)
            del crackle_buf
        del colored_buf, valid_f32

    # 6. Fast 99.5th-percentile level normalization on GPU
    audio = _normalize_995_percentile_gpu(audio, lengths, valid_mask, min_len_cpu)

    metas: Optional[list[dict[str, Any]]] = None
    if return_meta:
        assert freq_ranges is not None
        metas = [
            {
                "text": clean_texts[i],
                "is_empty": clean_texts[i] == "",
                "sample_rate": sample_rate,
                "duration_sec": round(float(clip_lengths[i]) / sample_rate, 3),
                "pad_sec": pad_pairs[i],
                "num_long_pauses": lp_counts[i],
                "pitch_hz": round(pitch_list[i], 1),
                "freq_range_hz": freq_ranges[i],
                "wpm_target": round(speed_list[i], 1),
                "wpm_range": wpm_ranges[i],
                "snr_db": None if (ntype_list[i] == "none" or snr_list[i] is None) else float(snr_list[i]),
                "noise_type": ntype_list[i],
                "speed_deviation": sdev_list[i],
                "drift": drift_list[i],
                "farnsworth": fw_list[i],
            }
            for i in range(B)
        ]

    return audio, lengths, clean_texts, metas


def generate_morse_sample(
    data: str,
    pitch: float = 700.0,
    speed: float = 20.0,
    noise_intensity: Optional[float] = 10.0,
    noise_type: str = "white",
    speed_deviation: bool = False,
    drift: bool = False,
    farnsworth: bool = False,
    long_pause_prob: float = 0.0,
    long_pause_sec: tuple[float, float] = (1.5, 4.0),
    long_pause_token: str = "\n",
    sample_rate: int = 8000,
    pad_sec: Union[float, tuple[float, float]] = 0.25,
    empty_duration_sec: Union[float, tuple[float, float]] = (1.5, 4.0),
    seed: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = "auto",
    return_tensor: bool = False,
) -> tuple[Union[np.ndarray, torch.Tensor], dict[str, Any]]:
    """Drop-in single-sample API (CUDA in main process, CPU inside DataLoader workers)."""
    audio_b, lengths, _, metas = generate_morse_batch(
        texts=[data],
        pitches=pitch,
        speeds=speed,
        noise_intensities=noise_intensity,
        noise_types=noise_type,
        speed_deviations=speed_deviation,
        drifts=drift,
        farnsworth=farnsworth,
        long_pause_prob=long_pause_prob,
        long_pause_sec=long_pause_sec,
        long_pause_token=long_pause_token,
        sample_rate=sample_rate,
        pad_sec=pad_sec,
        empty_duration_sec=empty_duration_sec,
        seed=seed,
        device=device,
        return_meta=True,
    )
    assert metas is not None
    sig = audio_b[0, : int(lengths[0].item())]
    if return_tensor:
        return sig, metas[0]
    return sig.detach().cpu().numpy().astype(np.float32, copy=False), metas[0]


def save_wav(path: str, audio: Union[np.ndarray, torch.Tensor], sample_rate: int = 8000) -> None:
    """Saves float32 [-1, 1] audio (NumPy array or PyTorch tensor) to 16-bit mono PCM WAV."""
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-accelerated Morse generator with realistic pauses & dead air.")
    parser.add_argument("--data", default="", help="Message to encode (use '\\n' for explicit long pauses, or '' for dead air).")
    parser.add_argument("--pitch", type=float, default=700.0, help="Base tone pitch in Hz.")
    parser.add_argument("--speed", type=float, default=20.0, help="Speed in WPM (PARIS standard).")
    parser.add_argument("--noise-intensity", type=float, default=10.0, help="SNR in dB.")
    parser.add_argument("--noise-type", choices=NOISE_TYPES, default="white", help="Background noise type.")
    parser.add_argument("--speed-deviation", action="store_true", help="Enable human fist jitter and slow speed drift.")
    parser.add_argument("--drift", action="store_true", help="Enable continuous frequency drift.")
    parser.add_argument("--farnsworth", action="store_true", help="Enable wider inter-char and word spacing.")
    parser.add_argument("--long-pause-prob", type=float, default=0.0, help="Probability (0-1) of turning word gaps into long pauses.")
    parser.add_argument("--long-pause-min", type=float, default=1.5, help="Minimum long pause duration in seconds.")
    parser.add_argument("--long-pause-max", type=float, default=4.0, help="Maximum long pause duration in seconds.")
    parser.add_argument("--long-pause-token", default="\\n", help="Token for long pauses in metadata text ('\\n' or ' ').")
    parser.add_argument("--pad-min", type=float, default=0.25, help="Min leading/trailing dead air in seconds.")
    parser.add_argument("--pad-max", type=float, default=None, help="Max leading/trailing dead air in seconds (randomizes if set).")
    parser.add_argument("--sample-rate", type=int, default=8000, help="Sample rate in Hz.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument("--device", default="auto", help="Compute device: 'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--out", default="sample.wav", help="Output WAV path.")
    args = parser.parse_args()

    # Allow passing literal "\n" on PowerShell CLI
    data_str = args.data.replace("\\n", "\n")
    lp_token = "\n" if args.long_pause_token == "\\n" else args.long_pause_token
    pad_spec: Union[float, tuple[float, float]] = (
        args.pad_min if args.pad_max is None else (args.pad_min, args.pad_max)
    )

    audio, meta = generate_morse_sample(
        data=data_str,
        pitch=args.pitch,
        speed=args.speed,
        noise_intensity=args.noise_intensity,
        noise_type=args.noise_type,
        speed_deviation=args.speed_deviation,
        drift=args.drift,
        farnsworth=args.farnsworth,
        long_pause_prob=args.long_pause_prob,
        long_pause_sec=(args.long_pause_min, args.long_pause_max),
        long_pause_token=lp_token,
        sample_rate=args.sample_rate,
        pad_sec=pad_spec,
        seed=args.seed,
        device=args.device,
    )
    save_wav(args.out, audio, sample_rate=args.sample_rate)
    print(f"Saved {args.out} ({meta['duration_sec']}s)")
    print(f"Target text: {meta['text']!r}")
    print(f"Meta: {meta}")


if __name__ == "__main__":
    main()