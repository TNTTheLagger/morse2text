from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
import wave
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from morse_gen import MORSE_CODE, generate_morse_batch


# ===========================================================================
# 0. Logging Setup
# ===========================================================================
class PrettyFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[36m",     # cyan
        logging.INFO: "\033[32m",      # green
        logging.WARNING: "\033[33m",   # yellow
        logging.ERROR: "\033[31m",     # red
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"
    DIM = "\033[2m"

    def __init__(self, use_color: bool = True):
        super().__init__()
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(record.created))
        level = f"{record.levelname:<7}"
        msg = record.getMessage()
        if self.use_color:
            color = self.COLORS.get(record.levelno, "")
            return f"{self.DIM}{ts}{self.RESET} │ {color}{level}{self.RESET} │ {msg}"
        return f"{ts} | {level} | {msg}"


def setup_logger(level: str = "INFO", use_color: bool = True) -> logging.Logger:
    logger = logging.getLogger("morse_ai")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    handler.setFormatter(PrettyFormatter(use_color=use_color and is_tty))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_banner(logger: logging.Logger, title: str, width: int = 78) -> None:
    bar = "═" * width
    logger.info(bar)
    logger.info(f"  {title}")
    logger.info(bar)


def log_kv_table(logger: logging.Logger, rows: List[Tuple[str, Any]]) -> None:
    key_w = max(len(k) for k, _ in rows) + 2
    for k, v in rows:
        logger.info(f"  {k:<{key_w}}: {v}")


def format_inline_text(text: str) -> str:
    """Formats transcript for single-line validation logs (shows '\\n' as '↵')."""
    if not text:
        return "<dead air / silence>"
    return text.replace("\n", " ↵ ")


# ===========================================================================
# 1. Vocabulary, Text Generators & Streaming CTC Decoding
# ===========================================================================
BLANK_ID = 0
ALL_MORSE_CHARS: List[str] = sorted(MORSE_CODE.keys())
VOCAB: List[str] = ["<blank>", " ", "\n"] + ALL_MORSE_CHARS
CHAR_TO_ID: Dict[str, int] = {ch: idx for idx, ch in enumerate(VOCAB)}
ID_TO_CHAR: Dict[int, str] = {idx: ch for idx, ch in enumerate(VOCAB)}

COMMON_WORDS = [
    "CQ", "DE", "RST", "599", "579", "QTH", "QSL", "QRM", "QRN", "QSB", "QRZ",
    "TU", "TNX", "FB", "OM", "YL", "RIG", "ANT", "PWR", "WX", "TEMP", "NAME",
    "TEST", "MORSE", "CODE", "RADIO", "SIGNAL", "NOISE", "COPY", "SOLID",
    "HELLO", "WORLD", "FROM", "HERE", "OVER", "BACK", "GOOD", "LUCK", "BEST",
    "73", "88", "K", "KN", "BK", "PSE", "UR", "MY", "IS", "IN", "ON", "THE",
    "AND", "FOR", "WITH", "BAND", "WAVE", "FREQ", "TIME", "SPEED", "CLEAR",
]
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = list("0123456789")
ALPHANUM = LETTERS + DIGITS
PUNCT = list(".,?/=+-'!")


def generate_mixed_text(rng: np.random.Generator, target_chars: int) -> str:
    """
    Balanced mix of random alphanumeric/punctuation groups, synthetic callsigns,
    and amateur-radio words used during Phases 1-4.
    """
    mode = rng.choice(["words", "callsigns", "random_groups", "mixed"], p=[0.20, 0.15, 0.45, 0.20])
    parts: List[str] = []
    cur_len = 0

    while cur_len < target_chars:
        kind = mode if mode != "mixed" else rng.choice(["words", "callsigns", "random_groups"], p=[0.25, 0.25, 0.50])
        if kind == "words":
            token = str(rng.choice(COMMON_WORDS))
        elif kind == "callsigns":
            prefix = "".join(rng.choice(LETTERS, size=int(rng.integers(1, 3))))
            digit = str(rng.integers(0, 10))
            suffix = "".join(rng.choice(LETTERS, size=int(rng.integers(1, 4))))
            token = f"{prefix}{digit}{suffix}"
        else:
            grp_len = int(rng.integers(1, 7))
            pool = ALPHANUM + (PUNCT if rng.random() < 0.30 else [])
            token = "".join(rng.choice(pool, size=grp_len))

        parts.append(token)
        cur_len += len(token) + 1

    text = " ".join(parts).strip()
    return text[: max(3, target_chars)].strip()


def generate_arbitrary_random_text(rng: np.random.Generator, target_chars: int) -> str:
    """
    Zero-prior arbitrary random Morse generator (Phase 5).
    Eliminates all English/ham-radio language bias by training across:
      - Uniform random groups over all 45 Morse symbols (including 1-char bursts)
      - Repeat-stress sequences (e.g. 'EE', '55', '//') to sharpen CTC blank timing
      - Numeric & punctuation-heavy telemetry/code groups
      - Unbroken space-free cipher/ID streams (with occasional explicit '\\n' pauses)
    """
    target_chars = max(1, int(target_chars))
    if target_chars == 1:
        return str(rng.choice(ALL_MORSE_CHARS))

    pattern = str(
        rng.choice(
            ["uniform_groups", "repeat_stress", "numeric_punct", "unbroken_stream"],
            p=[0.45, 0.20, 0.20, 0.15],
        )
    )

    if pattern == "unbroken_stream":
        chars = rng.choice(ALL_MORSE_CHARS, size=target_chars).tolist()
        # Occasionally insert a mid-stream explicit long pause ('\n')
        if target_chars >= 6 and rng.random() < 0.30:
            split_at = int(rng.integers(2, target_chars - 2))
            return "".join(chars[:split_at]) + "\n" + "".join(chars[split_at:])
        return "".join(chars)

    if pattern == "repeat_stress":
        out: List[str] = []
        prev_ch = str(rng.choice(ALL_MORSE_CHARS))
        out.append(prev_ch)
        chars_since_space = 1
        next_gap_at = int(rng.integers(1, 7))
        while len(out) < target_chars:
            if chars_since_space >= next_gap_at and len(out) < target_chars - 1:
                out.append(" ")
                chars_since_space = 0
                next_gap_at = int(rng.integers(1, 7))
                prev_ch = str(rng.choice(ALL_MORSE_CHARS))
                out.append(prev_ch)
                chars_since_space = 1
            else:
                # 25% chance to deliberately repeat the previous symbol
                ch = prev_ch if rng.random() < 0.25 else str(rng.choice(ALL_MORSE_CHARS))
                out.append(ch)
                prev_ch = ch
                chars_since_space += 1
        return "".join(out).strip()

    # "uniform_groups" or "numeric_punct"
    pool = ALL_MORSE_CHARS if pattern == "uniform_groups" else (DIGITS * 3 + PUNCT * 2 + LETTERS)
    parts: List[str] = []
    cur_len = 0
    while cur_len < target_chars:
        grp_len = int(rng.integers(1, 9 if pattern == "uniform_groups" else 7))
        token = "".join(rng.choice(pool, size=grp_len))
        parts.append(token)
        cur_len += len(token) + 1

    text = " ".join(parts)[:target_chars].strip()
    return text if text else str(rng.choice(ALL_MORSE_CHARS))


def generate_text_for_mode(rng: np.random.Generator, target_chars: int, text_mode: str) -> str:
    if text_mode == "pure_random":
        return generate_arbitrary_random_text(rng, target_chars)
    return generate_mixed_text(rng, target_chars)


def encode_text(text: str, char_to_id: Dict[str, int] = CHAR_TO_ID) -> List[int]:
    return [char_to_id[ch] for ch in text if ch in char_to_id and ch != "<blank>"]


def greedy_ctc_decode(
    logits_2d: torch.Tensor,
    valid_len: Optional[int] = None,
    id_to_char: Dict[int, str] = ID_TO_CHAR,
) -> str:
    """Greedy CTC decode for a single (T, V) tensor."""
    if valid_len is not None:
        logits_2d = logits_2d[:valid_len]
    ids = logits_2d.argmax(dim=-1).tolist()
    out: List[str] = []
    prev = BLANK_ID
    for tok in ids:
        if tok != BLANK_ID and tok != prev:
            out.append(id_to_char[tok])
        prev = tok
    return "".join(out)


class StreamingCTCDecoder:
    """Maintains previous raw token across chunk boundaries to collapse repeats cleanly."""

    def __init__(self, id_to_char: Optional[Dict[int, str]] = None) -> None:
        self.id_to_char = id_to_char if id_to_char is not None else ID_TO_CHAR
        self.prev_token: int = BLANK_ID
        self.emitted: List[str] = []

    def reset(self) -> None:
        self.prev_token = BLANK_ID
        self.emitted.clear()

    def decode_chunk(self, logits_chunk: torch.Tensor) -> str:
        """
        logits_chunk: (1, T_tok, V) or (T_tok, V)
        Returns ONLY the newly decoded characters produced by this chunk.
        """
        if logits_chunk.ndim == 3:
            logits_chunk = logits_chunk[0]
        ids = logits_chunk.argmax(dim=-1).tolist()
        delta: List[str] = []
        for tok in ids:
            if tok != BLANK_ID and tok != self.prev_token:
                ch = self.id_to_char[tok]
                delta.append(ch)
                self.emitted.append(ch)
            self.prev_token = tok
        return "".join(delta)

    @property
    def full_text(self) -> str:
        return "".join(self.emitted)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via Levenshtein edit distance (supports empty dead-air targets)."""
    ref = reference.strip()
    hyp = hypothesis.strip()
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0

    prev_row = list(range(len(hyp) + 1))
    for i, r_ch in enumerate(ref, start=1):
        curr_row = [i]
        for j, h_ch in enumerate(hyp, start=1):
            cost = 0 if r_ch == h_ch else 1
            curr_row.append(
                min(
                    prev_row[j] + 1,      # deletion
                    curr_row[j - 1] + 1,  # insertion
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1] / len(ref)


# ===========================================================================
# 2. Causal Streaming-Invariant Spectrogram Front-End (1D & Batched GPU)
# ===========================================================================
@dataclass
class FrontendConfig:
    sample_rate: int = 8000
    n_fft: int = 512
    hop_length: int = 96       # 12.0 ms hop at 8000 Hz
    bin_low: int = 16          # 16 * (8000/512) = 250.0 Hz
    bin_high: int = 81         # 81 - 16 = 65 bins -> up to 1250.0 Hz

    @property
    def n_freq(self) -> int:
        return self.bin_high - self.bin_low

    @property
    def hop_ms(self) -> float:
        return 1000.0 * self.hop_length / self.sample_rate


class CausalSpectrogramFrontend(nn.Module):
    """
    Converts 1D (T,) or batched 2D (B, T) float32 audio into normalized log-magnitude
    spectrograms using `center=False` and per-frame frequency noise-floor normalization.
    Offline batched GPU training and chunk-by-chunk WAV streaming produce mathematically
    identical frames.
    """

    def __init__(self, cfg: FrontendConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("window", torch.hann_window(cfg.n_fft), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        is_1d = audio.ndim == 1
        if audio.size(-1) < self.cfg.n_fft:
            audio = F.pad(audio, (0, self.cfg.n_fft - audio.size(-1)))

        stft = torch.stft(
            audio,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.window.to(audio.device),
            center=False,
            return_complex=True,
        )

        if is_1d:
            mag = stft[self.cfg.bin_low : self.cfg.bin_high, :].abs()
        else:
            mag = stft[:, self.cfg.bin_low : self.cfg.bin_high, :].abs()

        log_mag = torch.log1p(mag)
        med = log_mag.median(dim=-2, keepdim=True).values
        std = log_mag.std(dim=-2, keepdim=True).clamp(min=0.5)
        norm = (log_mag - med) / std

        if is_1d:
            return norm.unsqueeze(0)  # (1, n_freq, T_frames)
        return norm.unsqueeze(1)      # (B, 1, n_freq, T_frames)

    @torch.no_grad()
    def forward_batch(
        self, audio_batch: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched GPU front-end for variable-length waveforms."""
        specs = self.forward(audio_batch)

        mel_lens = torch.where(
            lengths >= self.cfg.n_fft,
            (lengths - self.cfg.n_fft) // self.cfg.hop_length + 1,
            torch.ones_like(lengths),
        )

        t_mel = specs.size(-1)
        if t_mel < 2:
            specs = F.pad(specs, (0, 2 - t_mel))
        elif t_mel % 2 == 1:
            specs = F.pad(specs, (0, 1))

        frame_idx = torch.arange(specs.size(-1), device=specs.device).unsqueeze(0)
        valid_frames = (frame_idx < mel_lens.unsqueeze(1))[:, None, None, :]
        specs = specs * valid_frames.to(specs.dtype)

        token_lengths = (mel_lens // 2).clamp(min=1)
        return specs, token_lengths


# ===========================================================================
# 3. Rotary Positional Embedding (RoPE) for Bounded Streaming Windows
# ===========================================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_window: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_window)

    def _build_cache(self, max_window: int) -> None:
        positions = torch.arange(max_window, device=self.inv_freq.device).float()
        freqs = torch.outer(positions, self.inv_freq)
        self.register_buffer("cos_table", freqs.cos(), persistent=False)
        self.register_buffer("sin_table", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        T = x.size(2)
        needed = start_pos + T
        if needed > self.cos_table.size(0):
            self._build_cache(max(needed, self.cos_table.size(0) * 2))

        cos = self.cos_table[start_pos:needed].to(x.dtype)[None, None, :, :]
        sin = self.sin_table[start_pos:needed].to(x.dtype)[None, None, :, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ===========================================================================
# 4. Causal 2D CNN Stem (2x time downsampling, 4x freq downsampling)
# ===========================================================================
class CausalCNNStem(nn.Module):
    def __init__(self, n_freq: int, d_model: int, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(3, 3), stride=(2, 2), padding=0)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(3, 3), stride=(2, 1), padding=0)
        self.bn2 = nn.BatchNorm2d(channels)

        f1 = (n_freq + 2 - 3) // 2 + 1
        f2 = (f1 + 2 - 3) // 2 + 1
        self.proj = nn.Linear(channels * f2, d_model)

    def forward(
        self,
        x: torch.Tensor,
        c1_cache: Optional[torch.Tensor] = None,
        c2_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if c1_cache is None:
            c1_in = F.pad(x, (1, 0, 0, 0))
        else:
            c1_in = torch.cat([c1_cache, x], dim=-1)
        new_c1_cache = c1_in[:, :, :, -1:]
        x1 = F.silu(self.bn1(self.conv1(F.pad(c1_in, (0, 0, 1, 1)))))

        if c2_cache is None:
            c2_in = F.pad(x1, (2, 0, 0, 0))
        else:
            c2_in = torch.cat([c2_cache, x1], dim=-1)
        new_c2_cache = c2_in[:, :, :, -2:]
        x2 = F.silu(self.bn2(self.conv2(F.pad(c2_in, (0, 0, 1, 1)))))

        out = x2.permute(0, 3, 1, 2).contiguous().flatten(2)
        return self.proj(out), new_c1_cache, new_c2_cache


# ===========================================================================
# 5. Chunked Multi-Head Self-Attention with Rolling Unrotated KV Cache
# ===========================================================================
class ChunkedSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int,
        left_chunks: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.left_chunks = left_chunks
        self.max_left = chunk_size * left_chunks
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward_offline(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        valid_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = rope.apply(self._split_heads(q), start_pos=0)
        k = rope.apply(self._split_heads(k), start_pos=0)
        v = self._split_heads(v)

        idx = torch.arange(T, device=x.device)
        chunk_id = idx // self.chunk_size
        q_c = chunk_id[:, None]
        k_c = chunk_id[None, :]
        mask = (k_c <= q_c) & (k_c >= q_c - self.left_chunks)

        if valid_lengths is not None:
            k_valid = idx[None, :] < valid_lengths[:, None]
            q_pad = ~k_valid
            eye = torch.eye(T, dtype=torch.bool, device=x.device)
            mask = (mask[None, :, :] & k_valid[:, None, :]) | (q_pad[:, :, None] & eye[None, :, :])
            mask = mask[:, None, :, :]

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(attn_out)

    def forward_chunk(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k_new, v_new = self.qkv(x).chunk(3, dim=-1)
        q = self._split_heads(q)
        k_new = self._split_heads(k_new)
        v_new = self._split_heads(v_new)

        if k_cache is None or v_cache is None:
            left_len = 0
            k_all = k_new
            v_all = v_new
        else:
            left_len = k_cache.size(2)
            k_all = torch.cat([k_cache, k_new], dim=2)
            v_all = torch.cat([v_cache, v_new], dim=2)

        q_rot = rope.apply(q, start_pos=left_len)
        k_rot = rope.apply(k_all, start_pos=0)

        attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)

        new_k_cache = k_all[:, :, -self.max_left :, :]
        new_v_cache = v_all[:, :, -self.max_left :, :]
        return self.out_proj(attn_out), new_k_cache, new_v_cache


# ===========================================================================
# 6. Pre-Norm Transformer Block & Full Streaming CTC Encoder
# ===========================================================================
class StreamingTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        chunk_size: int,
        left_chunks: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ChunkedSelfAttention(d_model, n_heads, chunk_size, left_chunks, dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward_offline(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        valid_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn.forward_offline(self.norm1(x), rope, valid_lengths))
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_chunk(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, new_k, new_v = self.attn.forward_chunk(
            self.norm1(x), rope, k_cache, v_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_k, new_v


@dataclass
class StreamingState:
    c1_cache: Optional[torch.Tensor]
    c2_cache: Optional[torch.Tensor]
    k_caches: List[Optional[torch.Tensor]]
    v_caches: List[Optional[torch.Tensor]]


@dataclass
class ModelConfig:
    n_freq: int = 65
    vocab_size: int = len(VOCAB)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_dim: int = 512
    chunk_size: int = 16
    left_chunks: int = 16
    max_offline_tokens: int = 2048
    dropout: float = 0.1


class StreamingMorseTransformer(nn.Module):
    def __init__(
        self,
        n_freq: int = 65,
        vocab_size: int = len(VOCAB),
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_dim: int = 512,
        chunk_size: int = 16,
        left_chunks: int = 16,
        max_offline_tokens: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.left_chunks = left_chunks
        self.n_layers = n_layers
        max_pos = max(max_offline_tokens, chunk_size * (left_chunks + 1))
        self.rope = RotaryEmbedding(d_model // n_heads, max_window=max_pos)

        self.stem = CausalCNNStem(n_freq=n_freq, d_model=d_model, channels=32)
        self.blocks = nn.ModuleList(
            [
                StreamingTransformerBlock(
                    d_model, n_heads, ffn_dim, chunk_size, left_chunks, dropout
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.ctc_head = nn.Linear(d_model, vocab_size)

    def init_state(self) -> StreamingState:
        return StreamingState(
            c1_cache=None,
            c2_cache=None,
            k_caches=[None] * self.n_layers,
            v_caches=[None] * self.n_layers,
        )

    def forward(
        self, spec: torch.Tensor, valid_lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x, _, _ = self.stem(spec)
        for block in self.blocks:
            x = block.forward_offline(x, self.rope, valid_lengths=valid_lengths)
        return self.ctc_head(self.final_norm(x))

    @torch.no_grad()
    def forward_chunk(
        self, spec_chunk: torch.Tensor, state: StreamingState
    ) -> Tuple[torch.Tensor, StreamingState]:
        x, new_c1, new_c2 = self.stem(spec_chunk, state.c1_cache, state.c2_cache)
        new_ks, new_vs = [], []
        for i, block in enumerate(self.blocks):
            x, k_i, v_i = block.forward_chunk(
                x, self.rope, state.k_caches[i], state.v_caches[i]
            )
            new_ks.append(k_i)
            new_vs.append(v_i)

        logits = self.ctc_head(self.final_norm(x))
        return logits, StreamingState(new_c1, new_c2, new_ks, new_vs)


# ===========================================================================
# 7. 5-Phase Curriculum & Direct GPU Batch Synthesis
# ===========================================================================
@dataclass
class CurriculumStage:
    name: str
    wpm_range: Tuple[float, float]
    pitch_range: Tuple[float, float]
    snr_range: Tuple[float, float]
    noise_types: Tuple[str, ...]
    p_speed_dev: float
    p_drift: float
    p_farnsworth: float = 0.0
    long_pause_prob: float = 0.0
    long_pause_sec: Tuple[float, float] = (1.5, 4.0)
    pad_sec: Tuple[float, float] = (0.15, 0.35)
    p_dead_air: float = 0.0
    empty_duration_sec: Tuple[float, float] = (1.5, 4.0)
    target_sec_range: Tuple[float, float] = (3.0, 7.5)
    text_mode: str = "mixed"  # "mixed" (ham + callsigns + random) or "pure_random" (zero language prior)


CURRICULUM_STAGES: List[CurriculumStage] = [
    CurriculumStage(
        name="Phase 1: Clean Warmup (Learn Codebook)",
        wpm_range=(15.0, 26.0),
        pitch_range=(550.0, 850.0),
        snr_range=(14.0, 28.0),
        noise_types=("none", "white"),
        p_speed_dev=0.0,
        p_drift=0.0,
        p_farnsworth=0.0,
        long_pause_prob=0.0,
        pad_sec=(0.15, 0.35),
        p_dead_air=0.0,
        target_sec_range=(3.0, 7.5),
        text_mode="mixed",
    ),
    CurriculumStage(
        name="Phase 2: Generalization (Speed, Pitch & Fading)",
        wpm_range=(10.0, 34.0),
        pitch_range=(400.0, 1100.0),
        snr_range=(4.0, 22.0),
        noise_types=("none", "white", "pink", "brown", "qsb"),
        p_speed_dev=0.50,
        p_drift=0.35,
        p_farnsworth=0.10,
        long_pause_prob=0.0,
        pad_sec=(0.15, 0.45),
        p_dead_air=0.0,
        target_sec_range=(3.0, 7.5),
        text_mode="mixed",
    ),
    CurriculumStage(
        name="Phase 3: Hard Mode (Low SNR, Crackle & Full Drift)",
        wpm_range=(6.0, 42.0),
        pitch_range=(300.0, 1200.0),
        snr_range=(-6.0, 18.0),
        noise_types=("none", "white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.75,
        p_drift=0.60,
        p_farnsworth=0.20,
        long_pause_prob=0.0,
        pad_sec=(0.15, 0.50),
        p_dead_air=0.0,
        target_sec_range=(3.0, 7.5),
        text_mode="mixed",
    ),
    CurriculumStage(
        name="Phase 4: Dead Air, Long Pauses & Real-World CW",
        wpm_range=(6.0, 42.0),
        pitch_range=(300.0, 1200.0),
        snr_range=(-6.0, 18.0),
        noise_types=("none", "white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.75,
        p_drift=0.60,
        p_farnsworth=0.25,
        long_pause_prob=0.28,
        long_pause_sec=(1.5, 4.0),
        pad_sec=(0.15, 2.2),
        p_dead_air=0.12,
        empty_duration_sec=(1.5, 4.5),
        target_sec_range=(2.5, 5.5),
        text_mode="mixed",
    ),
    CurriculumStage(
        name="Phase 5: Arbitrary Random Sequences, Spaces & Dead Air",
        wpm_range=(6.0, 42.0),
        pitch_range=(300.0, 1200.0),
        snr_range=(-6.0, 18.0),
        noise_types=("none", "white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.75,
        p_drift=0.60,
        p_farnsworth=0.25,
        long_pause_prob=0.30,
        long_pause_sec=(1.5, 4.0),
        pad_sec=(0.15, 2.5),
        p_dead_air=0.15,
        empty_duration_sec=(1.5, 5.0),
        target_sec_range=(1.5, 5.0),
        text_mode="pure_random",
    ),
]


def get_stage_for_epoch(epoch: int, total_epochs: int, use_curriculum: bool) -> CurriculumStage:
    if not use_curriculum:
        return CURRICULUM_STAGES[-1]
    frac = (epoch - 1) / max(1, total_epochs)
    if frac < 0.15:
        return CURRICULUM_STAGES[0]
    if frac < 0.35:
        return CURRICULUM_STAGES[1]
    if frac < 0.55:
        return CURRICULUM_STAGES[2]
    if frac < 0.75:
        return CURRICULUM_STAGES[3]
    return CURRICULUM_STAGES[4]


@torch.no_grad()
def generate_gpu_batch(
    stage: CurriculumStage,
    batch_size: int,
    frontend: CausalSpectrogramFrontend,
    rng: np.random.Generator,
    device: torch.device,
    return_meta: bool = False,
) -> Dict[str, Any]:
    """
    Synthesizes a complete training/validation batch directly on `device` (CUDA)
    using `generate_morse_batch` + batched STFT, with zero DataLoader overhead.
    """
    wpms = rng.uniform(stage.wpm_range[0], stage.wpm_range[1], size=batch_size).tolist()
    pitches = rng.uniform(stage.pitch_range[0], stage.pitch_range[1], size=batch_size).tolist()
    noise_types = rng.choice(stage.noise_types, size=batch_size).tolist()
    snrs = [
        None if nt == "none" else float(rng.uniform(*stage.snr_range))
        for nt in noise_types
    ]
    speed_devs = (rng.random(batch_size) < stage.p_speed_dev).tolist()
    drifts = (rng.random(batch_size) < stage.p_drift).tolist()
    farnsworths = (rng.random(batch_size) < stage.p_farnsworth).tolist()

    min_chars = 1 if stage.text_mode == "pure_random" else 4
    texts: List[str] = []
    for i in range(batch_size):
        if stage.p_dead_air > 0.0 and rng.random() < stage.p_dead_air:
            texts.append("")  # pure dead-air / static clip
        else:
            target_sec = float(rng.uniform(*stage.target_sec_range))
            est_chars = int(np.clip(round((wpms[i] * 5.0 / 60.0) * target_sec), min_chars, 28))
            texts.append(generate_text_for_mode(rng, target_chars=est_chars, text_mode=stage.text_mode))

    audio_b, lengths, clean_texts, metas = generate_morse_batch(
        texts=texts,
        pitches=pitches,
        speeds=wpms,
        noise_intensities=snrs,
        noise_types=noise_types,
        speed_deviations=speed_devs,
        drifts=drifts,
        farnsworth=farnsworths,
        long_pause_prob=stage.long_pause_prob,
        long_pause_sec=stage.long_pause_sec,
        long_pause_token="\n",
        sample_rate=frontend.cfg.sample_rate,
        pad_sec=stage.pad_sec,
        empty_duration_sec=stage.empty_duration_sec,
        seed=int(rng.integers(0, 2**31 - 1)),
        device=device,
        return_meta=return_meta,
    )

    specs, token_lengths = frontend.forward_batch(audio_b, lengths)
    audio_sec = float(lengths.sum().item()) / float(frontend.cfg.sample_rate)

    encoded = [encode_text(txt) for txt in clean_texts]
    flat_targets = [tok for seq in encoded for tok in seq]
    targets = torch.tensor(flat_targets, dtype=torch.long, device=device)
    target_lengths = torch.tensor([len(seq) for seq in encoded], dtype=torch.long, device=device)

    return {
        "specs": specs,
        "token_lengths": token_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": clean_texts,
        "metas": metas,
        "audio_sec": audio_sec,
    }


def compute_ctc_and_dead_air_loss(
    logits: torch.Tensor,
    tok_lens: torch.Tensor,
    targets: torch.Tensor,
    tgt_lens: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss,
) -> torch.Tensor:
    """
    Computes exact CTC loss for active Morse clips and masked <blank> negative
    log-likelihood for pure dead-air clips (target_length == 0).
    Avoids cuDNN CTCLoss crashes or silent zero_infinity drops on empty targets.
    """
    B = logits.size(0)
    log_probs = logits.float().log_softmax(dim=-1)  # (B, T, V)

    non_empty = tgt_lens > 0
    n_non_empty = int(non_empty.sum().item())
    n_empty = B - n_non_empty

    if n_non_empty == B:
        return ctc_loss_fn(log_probs.transpose(0, 1), targets, tok_lens, tgt_lens)

    loss_parts: List[torch.Tensor] = []

    if n_non_empty > 0:
        ctc_loss = ctc_loss_fn(
            log_probs[non_empty].transpose(0, 1),
            targets,
            tok_lens[non_empty],
            tgt_lens[non_empty],
        )
        loss_parts.append(ctc_loss * (n_non_empty / B))

    if n_empty > 0:
        empty = ~non_empty
        blank_lp = log_probs[empty, :, BLANK_ID]  # (K, T)
        t_idx = torch.arange(log_probs.size(1), device=logits.device).unsqueeze(0)
        valid_mask = (t_idx < tok_lens[empty].unsqueeze(1)).float()
        dead_loss = (-(blank_lp * valid_mask).sum(dim=1) / tok_lens[empty].clamp(min=1).float()).mean()
        loss_parts.append(dead_loss * (n_empty / B))

    return loss_parts[0] if len(loss_parts) == 1 else (loss_parts[0] + loss_parts[1])


def build_fixed_validation_set(
    frontend: CausalSpectrogramFrontend,
    n_samples: int,
    device: torch.device,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Creates a fixed, reproducible validation suite split evenly across all 5
    curriculum buckets: Easy / Med / Hard / Dead Air & Pauses / Arbitrary Random.
    """
    rng = np.random.default_rng(seed)
    buckets = [
        ("easy", CURRICULUM_STAGES[0]),
        ("med", CURRICULUM_STAGES[1]),
        ("hard", CURRICULUM_STAGES[2]),
        ("dead", CURRICULUM_STAGES[3]),
        ("rand", CURRICULUM_STAGES[4]),
    ]
    per_bucket = max(1, n_samples // len(buckets))
    remainder = max(0, n_samples - per_bucket * len(buckets))

    val_items: List[Dict[str, Any]] = []
    for b_idx, (bucket_name, stage) in enumerate(buckets):
        count = per_bucket + (1 if b_idx < remainder else 0)
        val_stage = stage
        if bucket_name == "dead":
            val_stage = CurriculumStage(
                **{
                    **asdict(stage),
                    "p_dead_air": 0.25,
                    "long_pause_prob": 0.35,
                }
            )
        elif bucket_name == "rand":
            val_stage = CurriculumStage(
                **{
                    **asdict(stage),
                    "p_dead_air": 0.15,
                    "long_pause_prob": 0.30,
                }
            )

        batch = generate_gpu_batch(
            stage=val_stage,
            batch_size=count,
            frontend=frontend,
            rng=rng,
            device=device,
            return_meta=True,
        )
        specs_cpu = batch["specs"].cpu()
        tok_lens_cpu = batch["token_lengths"].cpu()
        assert batch["metas"] is not None

        for i in range(count):
            t_mel = int(tok_lens_cpu[i].item()) * 2
            spec_i = specs_cpu[i, :, :, :t_mel].clone()
            text_i = batch["texts"][i]
            val_items.append(
                {
                    "spec": spec_i,
                    "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                    "text": text_i,
                    "meta": batch["metas"][i],
                    "bucket": bucket_name,
                }
            )
    return val_items


def collate_val_items(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pads a slice of pre-built CPU validation items into one batch."""
    max_mel = max(item["spec"].size(-1) for item in items)
    if max_mel < 2:
        max_mel = 2
    elif max_mel % 2 == 1:
        max_mel += 1

    n_freq = items[0]["spec"].size(1)
    B = len(items)
    specs = torch.zeros((B, 1, n_freq, max_mel), dtype=torch.float32)
    token_lengths = torch.zeros(B, dtype=torch.long)
    target_lengths = torch.zeros(B, dtype=torch.long)
    targets_list: List[torch.Tensor] = []

    for i, item in enumerate(items):
        t_mel = item["spec"].size(-1)
        specs[i, :, :, :t_mel] = item["spec"]
        token_lengths[i] = max(1, t_mel // 2)
        targets_list.append(item["targets"])
        target_lengths[i] = item["targets"].numel()

    return {
        "specs": specs,
        "token_lengths": token_lengths,
        "targets": torch.cat(targets_list, dim=0),
        "target_lengths": target_lengths,
    }


# ===========================================================================
# 8. Training & Validation Loop
# ===========================================================================
@torch.no_grad()
def evaluate_validation(
    model: StreamingMorseTransformer,
    val_items: List[Dict[str, Any]],
    ctc_loss_fn: nn.CTCLoss,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    bucket_cers: Dict[str, List[float]] = {"easy": [], "med": [], "hard": [], "dead": [], "rand": []}
    all_cers: List[float] = []
    examples: Dict[str, Tuple[str, str, float, Dict[str, Any]]] = {}

    for start in range(0, len(val_items), batch_size):
        slice_items = val_items[start : start + batch_size]
        batch = collate_val_items(slice_items)
        specs = batch["specs"].to(device)
        tok_lens = batch["token_lengths"].to(device)
        targets = batch["targets"].to(device)
        tgt_lens = batch["target_lengths"].to(device)

        logits = model(specs, valid_lengths=tok_lens)
        loss = compute_ctc_and_dead_air_loss(logits, tok_lens, targets, tgt_lens, ctc_loss_fn)
        total_loss += float(loss.item()) * len(slice_items)
        total_samples += len(slice_items)

        logits_cpu = logits.cpu()
        for i, item in enumerate(slice_items):
            pred = greedy_ctc_decode(logits_cpu[i], valid_len=int(batch["token_lengths"][i]))
            ref = item["text"]
            cer = compute_cer(ref, pred)
            bucket = item["bucket"]
            all_cers.append(cer)
            bucket_cers[bucket].append(cer)

            if bucket not in examples:
                examples[bucket] = (ref, pred, cer, item["meta"])
            elif bucket in ("dead", "rand") and ("\n" not in examples[bucket][0]) and ("\n" in ref):
                examples[bucket] = (ref, pred, cer, item["meta"])

    return {
        "loss": total_loss / max(1, total_samples),
        "cer": float(np.mean(all_cers)) if all_cers else 1.0,
        "easy_cer": float(np.mean(bucket_cers["easy"])) if bucket_cers["easy"] else 1.0,
        "med_cer": float(np.mean(bucket_cers["med"])) if bucket_cers["med"] else 1.0,
        "hard_cer": float(np.mean(bucket_cers["hard"])) if bucket_cers["hard"] else 1.0,
        "dead_cer": float(np.mean(bucket_cers["dead"])) if bucket_cers["dead"] else 1.0,
        "rand_cer": float(np.mean(bucket_cers["rand"])) if bucket_cers["rand"] else 1.0,
        "examples": examples,
    }


def save_checkpoint(
    path: str,
    model: StreamingMorseTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    model_cfg: ModelConfig,
    fe_cfg: FrontendConfig,
    epoch: int,
    best_cer: float,
    best_val_loss: float,
    sched_steps: int,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "model_cfg": asdict(model_cfg),
            "frontend_cfg": asdict(fe_cfg),
            "vocab": VOCAB,
            "epoch": epoch,
            "best_cer": best_cer,
            "best_val_loss": best_val_loss,
            "sched_steps": sched_steps,
        },
        path,
    )


def run_training(args: argparse.Namespace, logger: logging.Logger) -> None:
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"

    fe_cfg = FrontendConfig()
    frontend = CausalSpectrogramFrontend(fe_cfg).to(device)
    model_cfg = ModelConfig(
        n_freq=fe_cfg.n_freq,
        vocab_size=len(VOCAB),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ffn_dim=args.d_model * 4,
        chunk_size=args.chunk_size,
        left_chunks=args.left_chunks,
        dropout=args.dropout,
    )

    model = StreamingMorseTransformer(**asdict(model_cfg)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * args.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.08,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

    start_epoch = 1
    best_cer = float("inf")
    best_val_loss = float("inf")
    sched_steps = 0

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_vocab = ckpt.get("vocab", [])
        if len(ckpt_vocab) != len(VOCAB):
            raise ValueError(
                f"Checkpoint vocab size ({len(ckpt_vocab)}) does not match current vocab ({len(VOCAB)} with '\\n'). "
                f"Start a fresh run (without --resume) or save to a new --checkpoint path."
            )
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", float("inf")))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        sched_steps = int(ckpt.get("sched_steps", (start_epoch - 1) * args.steps_per_epoch))
        logger.info(
            f"Resumed checkpoint '{args.checkpoint}' from epoch {start_epoch - 1} "
            f"(best CER: {best_cer:.2%}, best val loss: {best_val_loss:.3f})"
        )

    n_params = sum(p.numel() for p in model.parameters())
    chunk_ms = model_cfg.chunk_size * 2 * fe_cfg.hop_ms
    ctx_sec = (model_cfg.chunk_size * model_cfg.left_chunks * 2 * fe_cfg.hop_ms) / 1000.0

    log_banner(logger, "STREAMING MORSE TRANSFORMER — GPU GENERATOR TRAINING")
    log_kv_table(
        logger,
        [
            ("Device", f"{device} (AMP: {'ON' if use_amp else 'OFF'})"),
            ("Audio Synthesis", f"Direct batched on {device.type.upper()} (zero DataLoader overhead)"),
            ("Parameters", f"{n_params:,}"),
            ("Vocab Size", f"{len(VOCAB)} tokens (blank + space + newline + {len(MORSE_CODE)} symbols)"),
            ("Audio Front-End", f"{fe_cfg.sample_rate} Hz | FFT={fe_cfg.n_fft} | Hop={fe_cfg.hop_ms:.1f} ms | {fe_cfg.n_freq} bins (250–1250 Hz)"),
            ("Streaming Window", f"Chunk={model_cfg.chunk_size} tok ({chunk_ms:.0f} ms) | Left Cache={model_cfg.left_chunks} chunks ({ctx_sec:.2f} s)"),
            ("Schedule", f"{args.epochs} epochs x {args.steps_per_epoch} steps (batch={args.batch_size}, total={total_steps:,} steps)"),
            ("Curriculum", "ON (5-phase ramp incl. Dead Air & Arbitrary Random)" if args.curriculum else "OFF (Phase 5 Arbitrary Random from Epoch 1)"),
            ("Checkpoint Path", args.checkpoint),
        ],
    )

    logger.info(f"Building fixed validation suite ({args.val_samples} deterministic samples across easy/med/hard/dead/rand)...")
    t_val_build = time.perf_counter()
    val_items = build_fixed_validation_set(frontend, n_samples=args.val_samples, device=device, seed=2026)
    logger.info(f"Validation suite ready in {time.perf_counter() - t_val_build:.2f}s.")

    prev_stage_name: Optional[str] = None
    global_step = (start_epoch - 1) * args.steps_per_epoch
    train_start_time = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        stage = get_stage_for_epoch(epoch, args.epochs, use_curriculum=args.curriculum)
        if stage.name != prev_stage_name:
            log_banner(logger, f"CURRICULUM -> {stage.name}")
            log_kv_table(
                logger,
                [
                    ("Text Mode", "100% Arbitrary Random (0% ham bias)" if stage.text_mode == "pure_random" else "Mixed (random groups + callsigns + ham words)"),
                    ("WPM Range", f"{stage.wpm_range[0]:.0f} – {stage.wpm_range[1]:.0f} WPM"),
                    ("Pitch Range", f"{stage.pitch_range[0]:.0f} – {stage.pitch_range[1]:.0f} Hz"),
                    ("SNR Range", f"{stage.snr_range[0]:+.1f} to {stage.snr_range[1]:+.1f} dB"),
                    ("Noise Types", ", ".join(stage.noise_types)),
                    ("Speed Dev / Drift / FW", f"{stage.p_speed_dev:.0%} / {stage.p_drift:.0%} / {stage.p_farnsworth:.0%}"),
                    (
                        "Long Pauses / Dead Air",
                        f"Pause prob {stage.long_pause_prob:.0%} ({stage.long_pause_sec[0]:.1f}–{stage.long_pause_sec[1]:.1f}s -> '\\n') | "
                        f"Pad {stage.pad_sec[0]:.2f}–{stage.pad_sec[1]:.2f}s | Pure dead air {stage.p_dead_air:.0%}",
                    ),
                ],
            )
            prev_stage_name = stage.name

        epoch_rng = np.random.default_rng(epoch * 100_000 + args.seed)

        model.train()
        epoch_t0 = time.perf_counter()
        window_t0 = epoch_t0
        window_loss = 0.0
        window_grad = 0.0
        window_finite_grads = 0
        window_skipped = 0
        window_audio_sec = 0.0
        window_steps = 0

        for step_in_epoch in range(1, args.steps_per_epoch + 1):
            batch = generate_gpu_batch(
                stage=stage,
                batch_size=args.batch_size,
                frontend=frontend,
                rng=epoch_rng,
                device=device,
                return_meta=False,
            )

            specs = batch["specs"]
            tok_lens = batch["token_lengths"]
            targets = batch["targets"]
            tgt_lens = batch["target_lengths"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(specs, valid_lengths=tok_lens)
                loss = compute_ctc_and_dead_air_loss(logits, tok_lens, targets, tgt_lens, ctc_loss_fn)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))

            scale_before = scaler.get_scale() if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()

            # Only advance LR scheduler when optimizer actually stepped (fixes PyTorch AMP warning)
            step_skipped = use_amp and (scaler.get_scale() < scale_before)
            if not step_skipped and sched_steps < total_steps:
                scheduler.step()
                sched_steps += 1
            elif step_skipped:
                window_skipped += 1

            global_step += 1
            window_loss += float(loss.item())
            if math.isfinite(grad_norm):
                window_grad += grad_norm
                window_finite_grads += 1
            window_audio_sec += float(batch["audio_sec"])
            window_steps += 1

            if step_in_epoch % args.log_every == 0 or step_in_epoch == args.steps_per_epoch:
                dt = max(1e-6, time.perf_counter() - window_t0)
                avg_loss = window_loss / window_steps
                avg_grad = (window_grad / window_finite_grads) if window_finite_grads > 0 else float("nan")
                audio_rate = window_audio_sec / dt
                lr_now = scheduler.get_last_lr()[0]
                elapsed = time.perf_counter() - train_start_time
                eta_sec = (elapsed / max(1, global_step)) * max(0, total_steps - global_step)
                skip_note = f" │ Skipped {window_skipped}" if window_skipped > 0 else ""

                logger.info(
                    f"Epoch {epoch:02d}/{args.epochs:02d} │ "
                    f"Step {step_in_epoch:04d}/{args.steps_per_epoch:04d} │ "
                    f"Loss {avg_loss:6.3f} │ "
                    f"Grad {avg_grad:5.2f} │ "
                    f"LR {lr_now:.2e} │ "
                    f"Audio {audio_rate:7.1f} s/s │ "
                    f"ETA {eta_sec/60:4.1f}m{skip_note}"
                )
                window_t0 = time.perf_counter()
                window_loss = 0.0
                window_grad = 0.0
                window_finite_grads = 0
                window_skipped = 0
                window_audio_sec = 0.0
                window_steps = 0

        # --- End-of-epoch validation ---
        val_t0 = time.perf_counter()
        metrics = evaluate_validation(model, val_items, ctc_loss_fn, device, batch_size=args.batch_size)
        val_dt = time.perf_counter() - val_t0
        ep_dt = time.perf_counter() - epoch_t0

        logger.info("─" * 78)
        logger.info(
            f"EPOCH {epoch:02d} SUMMARY ({ep_dt:.1f}s train, {val_dt:.1f}s val) │ "
            f"Val Loss: {metrics['loss']:.3f} │ "
            f"Overall CER: {metrics['cer']:.2%} "
            f"[Easy {metrics['easy_cer']:.2%} | Med {metrics['med_cer']:.2%} | "
            f"Hard {metrics['hard_cer']:.2%} | Dead {metrics['dead_cer']:.2%} | Rand {metrics['rand_cer']:.2%}]"
        )

        for bucket_key in ("easy", "med", "hard", "dead", "rand"):
            if bucket_key in metrics["examples"]:
                ref, pred, cer, m = metrics["examples"][bucket_key]
                snr_str = "clean" if m["snr_db"] is None else f"{m['snr_db']:+.1f}dB"
                lp_str = f" | {m['num_long_pauses']}p" if m.get("num_long_pauses", 0) > 0 else ""
                logger.info(
                    f"  [{bucket_key.upper():<4}] {m['wpm_target']:4.1f} WPM | {m['pitch_hz']:6.1f} Hz | "
                    f"{m['noise_type']:<7} ({snr_str}{lp_str}) | CER={cer:.1%}"
                )
                logger.info(f"         TGT: {format_inline_text(ref)}")
                logger.info(f"         PRD: {format_inline_text(pred)}")

        # Always save latest; update best on lower CER, or tied CER with lower val loss
        improved = (metrics["cer"] < best_cer - 1e-6) or (
            abs(metrics["cer"] - best_cer) <= 1e-6 and metrics["loss"] < best_val_loss
        )
        if improved:
            best_cer = metrics["cer"]
            best_val_loss = metrics["loss"]
            save_checkpoint(
                args.checkpoint, model, optimizer, scheduler, scaler,
                model_cfg, fe_cfg, epoch, best_cer, best_val_loss, sched_steps,
            )
            logger.info(
                f"  ★ New best checkpoint saved -> '{args.checkpoint}' "
                f"(CER: {best_cer:.2%}, Val Loss: {best_val_loss:.3f})"
            )

        last_path = os.path.splitext(args.checkpoint)[0] + "_last.pt"
        save_checkpoint(
            last_path, model, optimizer, scheduler, scaler,
            model_cfg, fe_cfg, epoch, best_cer, best_val_loss, sched_steps,
        )
        logger.info("─" * 78)

    total_min = (time.perf_counter() - train_start_time) / 60.0
    log_banner(logger, f"TRAINING COMPLETE in {total_min:.2f} min — Best Val CER: {best_cer:.2%}")


# ===========================================================================
# 9. Arbitrary-Length WAV Reader, Resampler & Streaming Decoder
# ===========================================================================
def load_wav_mono_float32(wav_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Loads 8/16/24/32-bit PCM WAV files of any channel count into mono float32 [-1, 1]."""
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        audio = padded.view(np.int32).reshape(-1).astype(np.float32) / float(2**31)
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / float(2**31)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    info = {
        "channels": n_channels,
        "bit_depth": sampwidth * 8,
        "orig_sr": orig_sr,
        "n_frames": n_frames,
        "duration_sec": n_frames / max(1, orig_sr),
    }
    return audio.astype(np.float32), info


def resample_audio_fft(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased FFT block resampler (pure NumPy, zero external dependencies)."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio

    block_in = orig_sr * 10
    chunks: List[np.ndarray] = []
    for start in range(0, len(audio), block_in):
        seg = audio[start : start + block_in]
        n_in = len(seg)
        n_out = max(1, int(round(n_in * target_sr / orig_sr)))
        spec = np.fft.rfft(seg)
        out_bins = n_out // 2 + 1
        new_spec = np.zeros(out_bins, dtype=np.complex128)
        copy_bins = min(len(spec), out_bins)
        new_spec[:copy_bins] = spec[:copy_bins]
        resampled = np.fft.irfft(new_spec, n=n_out) * (n_out / n_in)
        chunks.append(resampled.astype(np.float32))
    return np.concatenate(chunks)


@torch.no_grad()
def decode_wav_file(args: argparse.Namespace, logger: logging.Logger) -> str:
    if not os.path.exists(args.decode_wav):
        raise FileNotFoundError(f"WAV file not found: {args.decode_wav}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: '{args.checkpoint}'. Train a model first with --train."
        )

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model_cfg = ModelConfig(**ckpt["model_cfg"])
    fe_cfg = FrontendConfig(**ckpt["frontend_cfg"])
    ckpt_vocab: List[str] = ckpt.get("vocab", VOCAB)
    ckpt_id_to_char = {idx: ch for idx, ch in enumerate(ckpt_vocab)}

    model = StreamingMorseTransformer(**asdict(model_cfg)).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    frontend = CausalSpectrogramFrontend(fe_cfg).to(device)

    t_load0 = time.perf_counter()
    audio, wav_info = load_wav_mono_float32(args.decode_wav)
    resampled_note = "no"
    if wav_info["orig_sr"] != fe_cfg.sample_rate:
        audio = resample_audio_fft(audio, wav_info["orig_sr"], fe_cfg.sample_rate)
        resampled_note = f"yes ({wav_info['orig_sr']} Hz -> {fe_cfg.sample_rate} Hz)"
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    peak = float(np.percentile(np.abs(audio), 99.5)) if len(audio) > 0 else 0.0
    if peak > 1e-6:
        audio = np.clip(audio * (0.85 / peak), -1.0, 1.0).astype(np.float32)

    chunk_mel = model_cfg.chunk_size * 2
    chunk_samples = chunk_mel * fe_cfg.hop_length
    overlap_samples = fe_cfg.n_fft - fe_cfg.hop_length
    chunk_audio_ms = chunk_mel * fe_cfg.hop_ms

    log_banner(logger, "STREAMING MORSE WAV DECODER")
    log_kv_table(
        logger,
        [
            ("Input WAV", args.decode_wav),
            ("WAV Format", f"{wav_info['channels']}ch | {wav_info['bit_depth']}-bit PCM | {wav_info['orig_sr']} Hz | {wav_info['duration_sec']:.2f}s"),
            ("Resampled", f"{resampled_note} (loaded in {load_ms:.1f} ms)"),
            ("Checkpoint", f"{args.checkpoint} (epoch {ckpt.get('epoch', '?')}, vocab {len(ckpt_vocab)}, val CER {ckpt.get('best_cer', float('nan')):.2%})"),
            ("Device", f"{device} | Chunk={chunk_mel} frames ({chunk_audio_ms:.0f} ms audio/step)"),
        ],
    )

    state = model.init_state()
    decoder = StreamingCTCDecoder(id_to_char=ckpt_id_to_char)

    n_samples = len(audio)
    pos = 0
    chunk_idx = 0
    latencies_ms: List[float] = []
    decode_t0 = time.perf_counter()

    if n_samples < fe_cfg.n_fft:
        audio = np.pad(audio, (0, fe_cfg.n_fft - n_samples))
        n_samples = len(audio)

    while pos < n_samples:
        end = min(n_samples, pos + chunk_samples + overlap_samples)
        seg = audio[pos:end]
        if len(seg) < fe_cfg.n_fft:
            if chunk_idx == 0:
                seg = np.pad(seg, (0, fe_cfg.n_fft - len(seg)))
            else:
                break

        t0 = time.perf_counter()
        spec = frontend(torch.from_numpy(seg).to(device)).unsqueeze(0)

        if spec.size(-1) < 2:
            spec = F.pad(spec, (0, 2 - spec.size(-1)))
        elif spec.size(-1) % 2 == 1:
            spec = F.pad(spec, (0, 1))

        if spec.size(-1) > chunk_mel:
            spec = spec[:, :, :, :chunk_mel]

        logits, state = model.forward_chunk(spec, state)
        delta_text = decoder.decode_chunk(logits.cpu())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        chunk_idx += 1
        pos += chunk_samples
        audio_ts = min(wav_info["duration_sec"], pos / fe_cfg.sample_rate)

        if delta_text or chunk_idx % max(1, args.stream_log_every) == 0:
            rtf = dt_ms / max(1e-3, chunk_audio_ms)
            logger.info(
                f"Chunk {chunk_idx:04d} │ t={audio_ts:7.2f}s │ "
                f"{dt_ms:5.2f} ms (RTF {rtf:.3f}) │ +{delta_text!r}"
            )

    total_decode_s = time.perf_counter() - decode_t0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    speedup = wav_info["duration_sec"] / max(1e-6, total_decode_s)
    result_text = decoder.full_text.strip()

    log_banner(logger, "DECODED TRANSCRIPT")
    if result_text:
        for line in result_text.split("\n"):
            logger.info(f"  {line}")
    else:
        logger.info("  <empty / no Morse detected>")
    logger.info("─" * 78)
    log_kv_table(
        logger,
        [
            ("Total Chunks", chunk_idx),
            ("Audio Duration", f"{wav_info['duration_sec']:.2f} s"),
            ("Compute Time", f"{total_decode_s:.3f} s ({speedup:.1f}x faster than real-time)"),
            ("Mean Latency", f"{mean_ms:.2f} ms / {chunk_audio_ms:.0f} ms chunk"),
        ],
    )
    return result_text


# ===========================================================================
# 10. Equivalence Verification & CPU Latency Self-Test
# ===========================================================================
def run_verify(args: argparse.Namespace, logger: logging.Logger) -> None:
    torch.manual_seed(0)
    chunk_tokens = args.chunk_size
    chunk_mel = chunk_tokens * 2

    model = StreamingMorseTransformer(
        n_freq=65,
        vocab_size=len(VOCAB),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        chunk_size=chunk_tokens,
        left_chunks=args.left_chunks,
    ).eval()

    n_params = sum(p.numel() for p in model.parameters())
    total_mel = 20 * chunk_mel + 10
    full_spec = torch.randn(1, 1, 65, total_mel)

    with torch.no_grad():
        offline_logits = model(full_spec)

    state = model.init_state()
    streamed_chunks: List[torch.Tensor] = []
    timings_ms: List[float] = []
    for start in range(0, total_mel, chunk_mel):
        chunk = full_spec[:, :, :, start : start + chunk_mel]
        t0 = time.perf_counter()
        chunk_logits, state = model.forward_chunk(chunk, state)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        streamed_chunks.append(chunk_logits)

    online_logits = torch.cat(streamed_chunks, dim=1)
    max_diff = (offline_logits - online_logits).abs().max().item()

    log_banner(logger, "OFFLINE vs. STREAMING PARITY & CPU BENCHMARK")
    log_kv_table(
        logger,
        [
            ("Model Parameters", f"{n_params:,}"),
            ("Vocab Size", f"{len(VOCAB)} tokens"),
            ("Max |offline - online| Diff", f"{max_diff:.2e}"),
            ("Mean CPU Chunk Latency", f"{sum(timings_ms)/len(timings_ms):.2f} ms (for {chunk_mel * 12} ms audio)"),
            ("Status", "PASS ✓" if max_diff < 1e-4 else "FAIL ✗"),
        ],
    )
    assert max_diff < 1e-4, "Streaming output diverged from offline output!"


# ===========================================================================
# 11. CLI Entrypoint
# ===========================================================================
def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Streaming Morse Code Transformer — GPU On-the-Fly Trainer & Streaming WAV Decoder"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Train on GPU/CPU using batched GPU morse_gen synthesis.")
    mode.add_argument("--decode-wav", type=str, metavar="PATH", help="Decode any length WAV file via streaming inference.")
    mode.add_argument("--verify", action="store_true", help="Run offline-vs-online parity test and CPU latency check.")

    # Checkpoint & device
    p.add_argument("--checkpoint", type=str, default="morse_transformer_best.pt", help="Checkpoint file path.")
    p.add_argument("--resume", action="store_true", help="Resume training from --checkpoint if it exists.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    p.add_argument("--steps-per-epoch", type=int, default=400, help="Gradient steps per epoch.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    p.add_argument("--lr", type=float, default=2e-3, help="Peak OneCycle learning rate.")
    p.add_argument("--num-workers", type=int, default=0, help="Unused (synthesis runs directly on GPU); kept for CLI compatibility.")
    p.add_argument("--val-samples", type=int, default=100, help="Fixed validation samples (split easy/med/hard/dead/rand).")
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false", help="Disable 5-phase curriculum (start on Phase 5).")
    p.set_defaults(curriculum=True)
    p.add_argument("--seed", type=int, default=42, help="Random seed.")

    # Architecture options
    p.add_argument("--d-model", type=int, default=128, help="Transformer hidden size.")
    p.add_argument("--n-heads", type=int, default=4, help="Attention heads.")
    p.add_argument("--n-layers", type=int, default=4, help="Transformer layers.")
    p.add_argument("--chunk-size", type=int, default=16, help="Tokens per streaming chunk (16 = 384 ms).")
    p.add_argument("--left-chunks", type=int, default=16, help="Past chunks retained in KV cache.")
    p.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")

    # Logging options
    p.add_argument("--log-every", type=int, default=25, help="Log training metrics every N steps.")
    p.add_argument("--stream-log-every", type=int, default=10, help="Log silent WAV chunks every N chunks.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--no-color", action="store_true", help="Disable ANSI color codes in logs.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger = setup_logger(level=args.log_level, use_color=not args.no_color)

    if args.verify:
        run_verify(args, logger)
    elif args.train:
        run_training(args, logger)
    elif args.decode_wav:
        decode_wav_file(args, logger)