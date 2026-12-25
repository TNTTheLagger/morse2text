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
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from morse_gen import MORSE_CODE, generate_morse_sample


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


# ===========================================================================
# 1. Vocabulary, Text Generator & Streaming CTC Decoding
# ===========================================================================
BLANK_ID = 0
VOCAB: List[str] = ["<blank>", " "] + sorted(MORSE_CODE.keys())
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
ALPHANUM = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
PUNCT = list(".,?/=+-")


def generate_random_text(rng: np.random.Generator, target_chars: int) -> str:
    """
    Produces a balanced mix of amateur-radio prose, synthetic callsigns,
    and purely random alphanumeric/punctuation groups so the decoder learns
    true Morse timing rather than memorizing English spelling.
    """
    mode = rng.choice(["words", "callsigns", "random_groups", "mixed"], p=[0.30, 0.20, 0.30, 0.20])
    parts: List[str] = []
    cur_len = 0

    while cur_len < target_chars:
        kind = mode if mode != "mixed" else rng.choice(["words", "callsigns", "random_groups"])
        if kind == "words":
            token = str(rng.choice(COMMON_WORDS))
        elif kind == "callsigns":
            prefix = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), size=int(rng.integers(1, 3))))
            digit = str(rng.integers(0, 10))
            suffix = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), size=int(rng.integers(1, 4))))
            token = f"{prefix}{digit}{suffix}"
        else:
            grp_len = int(rng.integers(2, 6))
            pool = ALPHANUM + (PUNCT if rng.random() < 0.25 else [])
            token = "".join(rng.choice(pool, size=grp_len))

        parts.append(token)
        cur_len += len(token) + 1

    text = " ".join(parts).strip()
    return text[: max(3, target_chars)].strip()


def encode_text(text: str) -> List[int]:
    return [CHAR_TO_ID[ch] for ch in text if ch in CHAR_TO_ID and ch != "<blank>"]


def greedy_ctc_decode(logits_2d: torch.Tensor, valid_len: Optional[int] = None) -> str:
    """Greedy CTC decode for a single (T, V) tensor."""
    if valid_len is not None:
        logits_2d = logits_2d[:valid_len]
    ids = logits_2d.argmax(dim=-1).tolist()
    out: List[str] = []
    prev = BLANK_ID
    for tok in ids:
        if tok != BLANK_ID and tok != prev:
            out.append(ID_TO_CHAR[tok])
        prev = tok
    return "".join(out)


class StreamingCTCDecoder:
    """Maintains previous raw token across chunk boundaries to collapse repeats cleanly."""

    def __init__(self) -> None:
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
                ch = ID_TO_CHAR[tok]
                delta.append(ch)
                self.emitted.append(ch)
            self.prev_token = tok
        return "".join(delta)

    @property
    def full_text(self) -> str:
        return "".join(self.emitted)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via Levenshtein edit distance."""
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
# 2. Causal Streaming-Invariant Spectrogram Front-End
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
    Converts 1D float32 audio into (1, n_freq, T_frames) normalized log-magnitude
    spectrograms using `center=False` and per-frame frequency noise-floor normalization.
    Because every frame depends ONLY on its own 512 samples, offline training and
    infinite chunk-by-chunk WAV streaming produce mathematically identical inputs.
    """

    def __init__(self, cfg: FrontendConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("window", torch.hann_window(cfg.n_fft), persistent=False)

    def forward(self, audio_1d: torch.Tensor) -> torch.Tensor:
        if audio_1d.numel() < self.cfg.n_fft:
            pad_len = self.cfg.n_fft - audio_1d.numel()
            audio_1d = F.pad(audio_1d, (0, pad_len))

        stft = torch.stft(
            audio_1d,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.window.to(audio_1d.device),
            center=False,
            return_complex=True,
        )
        mag = stft[self.cfg.bin_low : self.cfg.bin_high, :].abs()
        log_mag = torch.log1p(mag)

        # Frame-local noise-floor subtraction + clamped scale (silence stays 0, noise ~N(0,1))
        med = log_mag.median(dim=0, keepdim=True).values
        std = log_mag.std(dim=0, keepdim=True).clamp(min=0.5)
        norm = (log_mag - med) / std
        return norm.unsqueeze(0)  # (1, n_freq, T_frames)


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
        freqs = torch.outer(positions, self.inv_freq)  # (max_window, head_dim // 2)
        self.register_buffer("cos_table", freqs.cos(), persistent=False)
        self.register_buffer("sin_table", freqs.sin(), persistent=False)

    def apply(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """
        x: (B, H, T, D)
        Rotates tokens along time using positions [start_pos, ..., start_pos + T - 1].
        """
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
    """
    Expects spectrograms of shape (B, 1, F, T_mel).
    Uses left-only time padding so streaming chunks never leak future frames.
    """

    def __init__(self, n_freq: int, d_model: int, channels: int = 32):
        super().__init__()
        # Layer 1: kernel=(3,3), stride=(2,2) -> left time pad = k_t - s_t = 1
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(3, 3), stride=(2, 2), padding=0)
        self.bn1 = nn.BatchNorm2d(channels)
        # Layer 2: kernel=(3,3), stride=(2,1) -> left time pad = k_t - s_t = 2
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
        # --- Conv1 with 1-frame left time cache ---
        if c1_cache is None:
            c1_in = F.pad(x, (1, 0, 0, 0))  # pad left time by 1 zero frame
        else:
            c1_in = torch.cat([c1_cache, x], dim=-1)
        new_c1_cache = c1_in[:, :, :, -1:]
        # Symmetric padding on frequency axis (top=1, bottom=1)
        x1 = F.silu(self.bn1(self.conv1(F.pad(c1_in, (0, 0, 1, 1)))))

        # --- Conv2 with 2-frame left time cache ---
        if c2_cache is None:
            c2_in = F.pad(x1, (2, 0, 0, 0))  # pad left time by 2 zero frames
        else:
            c2_in = torch.cat([c2_cache, x1], dim=-1)
        new_c2_cache = c2_in[:, :, :, -2:]
        x2 = F.silu(self.bn2(self.conv2(F.pad(c2_in, (0, 0, 1, 1)))))

        # (B, C, F2, T_tok) -> (B, T_tok, d_model)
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
        """Full-sequence parallel pass used during GPU training."""
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = rope.apply(self._split_heads(q), start_pos=0)
        k = rope.apply(self._split_heads(k), start_pos=0)
        v = self._split_heads(v)

        # Whole-chunk mask: token i attends to chunk(i) - left_chunks .. chunk(i)
        idx = torch.arange(T, device=x.device)
        chunk_id = idx // self.chunk_size
        q_c = chunk_id[:, None]
        k_c = chunk_id[None, :]
        mask = (k_c <= q_c) & (k_c >= q_c - self.left_chunks)  # (T, T)

        if valid_lengths is not None:
            k_valid = idx[None, :] < valid_lengths[:, None]  # (B, T)
            q_pad = ~k_valid
            eye = torch.eye(T, dtype=torch.bool, device=x.device)
            # Mask padded keys for valid queries; allow self-attend on padded queries to avoid NaN
            mask = (mask[None, :, :] & k_valid[:, None, :]) | (q_pad[:, :, None] & eye[None, :, :])
            mask = mask[:, None, :, :]  # (B, 1, T, T)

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
        """
        Online streaming pass for one chunk of tokens (T <= chunk_size).
        Stores UNROTATED keys so window positions stay bounded forever.
        """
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

        # Local-window RoPE: identical relative offsets (k_pos - q_pos) to offline
        q_rot = rope.apply(q, start_pos=left_len)
        k_rot = rope.apply(k_all, start_pos=0)

        # No mask needed: k_all holds exclusively the valid left cache + current chunk
        attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)

        # Retain the most recent `max_left` unrotated K/V tokens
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
        """
        Offline parallel forward pass for training.
        spec: (B, 1, F, T_mel) -> logits: (B, T_tok, vocab_size)
        """
        x, _, _ = self.stem(spec)
        for block in self.blocks:
            x = block.forward_offline(x, self.rope, valid_lengths=valid_lengths)
        return self.ctc_head(self.final_norm(x))

    @torch.no_grad()
    def forward_chunk(
        self, spec_chunk: torch.Tensor, state: StreamingState
    ) -> Tuple[torch.Tensor, StreamingState]:
        """
        Streaming forward pass for ONE chunk of length T_mel = 2 * chunk_size
        (only the final EOF chunk may be shorter, minimum 2 frames).
        """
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
# 7. Curriculum Stages & On-the-Fly Generator Dataset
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


CURRICULUM_STAGES: List[CurriculumStage] = [
    CurriculumStage(
        name="Phase 1: Clean Warmup (Learn Codebook)",
        wpm_range=(15.0, 26.0),
        pitch_range=(550.0, 850.0),
        snr_range=(14.0, 28.0),
        noise_types=("none", "white"),
        p_speed_dev=0.0,
        p_drift=0.0,
    ),
    CurriculumStage(
        name="Phase 2: Generalization (Speed, Pitch & Fading)",
        wpm_range=(10.0, 34.0),
        pitch_range=(400.0, 1100.0),
        snr_range=(4.0, 22.0),
        noise_types=("none", "white", "pink", "brown", "qsb"),
        p_speed_dev=0.50,
        p_drift=0.35,
    ),
    CurriculumStage(
        name="Phase 3: Hard Mode (Low SNR, Crackle & Full Drift)",
        wpm_range=(6.0, 42.0),
        pitch_range=(300.0, 1200.0),
        snr_range=(-6.0, 18.0),
        noise_types=("none", "white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.75,
        p_drift=0.60,
    ),
]


def get_stage_for_epoch(epoch: int, total_epochs: int, use_curriculum: bool) -> CurriculumStage:
    if not use_curriculum:
        return CURRICULUM_STAGES[-1]
    frac = (epoch - 1) / max(1, total_epochs)
    if frac < 0.25:
        return CURRICULUM_STAGES[0]
    if frac < 0.60:
        return CURRICULUM_STAGES[1]
    return CURRICULUM_STAGES[2]


def synthesize_one_item(
    stage: CurriculumStage,
    frontend: CausalSpectrogramFrontend,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Generates one fresh Morse audio clip in RAM and converts it to a spectrogram."""
    wpm = float(rng.uniform(*stage.wpm_range))
    pitch = float(rng.uniform(*stage.pitch_range))
    noise_type = str(rng.choice(stage.noise_types))
    snr_db = None if noise_type == "none" else float(rng.uniform(*stage.snr_range))
    speed_dev = bool(rng.random() < stage.p_speed_dev)
    drift = bool(rng.random() < stage.p_drift)

    # Aim for ~3 to 8 seconds of audio regardless of WPM (keeps batch padding tight)
    target_sec = float(rng.uniform(3.0, 8.0))
    est_chars = int(np.clip(round((wpm * 5.0 / 60.0) * target_sec), 4, 28))
    text = generate_random_text(rng, target_chars=est_chars)

    audio_np, meta = generate_morse_sample(
        data=text,
        pitch=pitch,
        speed=wpm,
        noise_intensity=snr_db,
        noise_type=noise_type,
        speed_deviation=speed_dev,
        drift=drift,
        sample_rate=frontend.cfg.sample_rate,
        pad_sec=float(rng.uniform(0.15, 0.35)),
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    with torch.no_grad():
        spec = frontend(torch.from_numpy(audio_np))  # (1, 65, T_mel)

    targets = torch.tensor(encode_text(meta["text"]), dtype=torch.long)
    return {
        "spec": spec,
        "targets": targets,
        "text": meta["text"],
        "meta": meta,
    }


class OnlineMorseDataset(IterableDataset):
    """Infinite on-the-fly Morse generator dataset (zero audio stored on disk)."""

    def __init__(
        self,
        stage: CurriculumStage,
        frontend_cfg: FrontendConfig,
        samples_per_epoch: int,
        base_seed: int,
    ):
        super().__init__()
        self.stage = stage
        self.frontend_cfg = frontend_cfg
        self.samples_per_epoch = samples_per_epoch
        self.base_seed = base_seed

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            worker_id = 0
            n_workers = 1
        else:
            worker_id = worker_info.id
            n_workers = worker_info.num_workers

        count = math.ceil(self.samples_per_epoch / n_workers)
        rng = np.random.default_rng(self.base_seed + worker_id * 1_000_003)
        frontend = CausalSpectrogramFrontend(self.frontend_cfg)

        for _ in range(count):
            yield synthesize_one_item(self.stage, frontend, rng)


def collate_morse_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Right-pads spectrograms to even T_mel and concatenates CTC targets."""
    max_mel = max(item["spec"].size(-1) for item in batch)
    if max_mel % 2 == 1:
        max_mel += 1

    n_freq = batch[0]["spec"].size(1)
    B = len(batch)
    specs = torch.zeros((B, 1, n_freq, max_mel), dtype=torch.float32)
    token_lengths = torch.zeros(B, dtype=torch.long)
    target_lengths = torch.zeros(B, dtype=torch.long)
    targets_list: List[torch.Tensor] = []
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    total_audio_sec = 0.0

    for i, item in enumerate(batch):
        t_mel = item["spec"].size(-1)
        specs[i, :, :, :t_mel] = item["spec"]
        token_lengths[i] = t_mel // 2  # 2x time downsampling in CausalCNNStem
        targets_list.append(item["targets"])
        target_lengths[i] = item["targets"].numel()
        texts.append(item["text"])
        metas.append(item["meta"])
        total_audio_sec += float(item["meta"]["duration_sec"])

    return {
        "specs": specs,
        "token_lengths": token_lengths,
        "targets": torch.cat(targets_list, dim=0),
        "target_lengths": target_lengths,
        "texts": texts,
        "metas": metas,
        "audio_sec": total_audio_sec,
    }


def build_fixed_validation_set(
    frontend_cfg: FrontendConfig,
    n_samples: int,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Creates a fixed, reproducible validation suite split evenly across
    Easy / Medium / Hard curriculum buckets so epoch metrics stay apples-to-apples.
    """
    frontend = CausalSpectrogramFrontend(frontend_cfg)
    rng = np.random.default_rng(seed)
    buckets = [("easy", CURRICULUM_STAGES[0]), ("med", CURRICULUM_STAGES[1]), ("hard", CURRICULUM_STAGES[2])]
    val_items: List[Dict[str, Any]] = []
    for idx in range(n_samples):
        bucket_name, stage = buckets[idx % len(buckets)]
        item = synthesize_one_item(stage, frontend, rng)
        item["bucket"] = bucket_name
        val_items.append(item)
    return val_items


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
    total_batches = 0
    bucket_cers: Dict[str, List[float]] = {"easy": [], "med": [], "hard": []}
    all_cers: List[float] = []
    examples: Dict[str, Tuple[str, str, float, Dict[str, Any]]] = {}

    for start in range(0, len(val_items), batch_size):
        slice_items = val_items[start : start + batch_size]
        batch = collate_morse_batch(slice_items)
        specs = batch["specs"].to(device)
        tok_lens = batch["token_lengths"].to(device)
        targets = batch["targets"].to(device)
        tgt_lens = batch["target_lengths"].to(device)

        logits = model(specs, valid_lengths=tok_lens)
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)  # (T, B, V)
        loss = ctc_loss_fn(log_probs, targets, tok_lens, tgt_lens)
        total_loss += float(loss.item())
        total_batches += 1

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

    return {
        "loss": total_loss / max(1, total_batches),
        "cer": float(np.mean(all_cers)) if all_cers else 1.0,
        "easy_cer": float(np.mean(bucket_cers["easy"])) if bucket_cers["easy"] else 1.0,
        "med_cer": float(np.mean(bucket_cers["med"])) if bucket_cers["med"] else 1.0,
        "hard_cer": float(np.mean(bucket_cers["hard"])) if bucket_cers["hard"] else 1.0,
        "examples": examples,
    }


def save_checkpoint(
    path: str,
    model: StreamingMorseTransformer,
    optimizer: torch.optim.Optimizer,
    model_cfg: ModelConfig,
    fe_cfg: FrontendConfig,
    epoch: int,
    best_cer: float,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_cfg": asdict(model_cfg),
            "frontend_cfg": asdict(fe_cfg),
            "vocab": VOCAB,
            "epoch": epoch,
            "best_cer": best_cer,
        },
        path,
    )


def run_training(args: argparse.Namespace, logger: logging.Logger) -> None:
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"

    fe_cfg = FrontendConfig()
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

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", float("inf")))
        logger.info(f"Resumed checkpoint '{args.checkpoint}' from epoch {start_epoch - 1} (best CER: {best_cer:.2%})")

    n_params = sum(p.numel() for p in model.parameters())
    chunk_ms = model_cfg.chunk_size * 2 * fe_cfg.hop_ms
    ctx_sec = (model_cfg.chunk_size * model_cfg.left_chunks * 2 * fe_cfg.hop_ms) / 1000.0

    log_banner(logger, "STREAMING MORSE TRANSFORMER — GENERATOR TRAINING")
    log_kv_table(
        logger,
        [
            ("Device", f"{device} (AMP: {'ON' if use_amp else 'OFF'})"),
            ("Parameters", f"{n_params:,}"),
            ("Vocab Size", f"{len(VOCAB)} tokens (blank + space + {len(MORSE_CODE)} symbols)"),
            ("Audio Front-End", f"{fe_cfg.sample_rate} Hz | FFT={fe_cfg.n_fft} | Hop={fe_cfg.hop_ms:.1f} ms | {fe_cfg.n_freq} bins (250–1250 Hz)"),
            ("Streaming Window", f"Chunk={model_cfg.chunk_size} tok ({chunk_ms:.0f} ms) | Left Cache={model_cfg.left_chunks} chunks ({ctx_sec:.2f} s)"),
            ("Schedule", f"{args.epochs} epochs x {args.steps_per_epoch} steps (batch={args.batch_size}, total={total_steps:,} steps)"),
            ("Curriculum", "ON (3-phase difficulty ramp)" if args.curriculum else "OFF (Hard Mode from Epoch 1)"),
            ("DataLoader Workers", args.num_workers),
            ("Checkpoint Path", args.checkpoint),
        ],
    )

    logger.info(f"Building fixed validation suite ({args.val_samples} deterministic samples across easy/med/hard)...")
    t_val_build = time.perf_counter()
    val_items = build_fixed_validation_set(fe_cfg, n_samples=args.val_samples, seed=2026)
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
                    ("WPM Range", f"{stage.wpm_range[0]:.0f} – {stage.wpm_range[1]:.0f} WPM"),
                    ("Pitch Range", f"{stage.pitch_range[0]:.0f} – {stage.pitch_range[1]:.0f} Hz"),
                    ("SNR Range", f"{stage.snr_range[0]:+.1f} to {stage.snr_range[1]:+.1f} dB"),
                    ("Noise Types", ", ".join(stage.noise_types)),
                    ("Speed Dev / Drift", f"{stage.p_speed_dev:.0%} / {stage.p_drift:.0%}"),
                ],
            )
            prev_stage_name = stage.name

        dataset = OnlineMorseDataset(
            stage=stage,
            frontend_cfg=fe_cfg,
            samples_per_epoch=args.steps_per_epoch * args.batch_size,
            base_seed=epoch * 100_000 + args.seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=collate_morse_batch,
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        epoch_t0 = time.perf_counter()
        window_t0 = epoch_t0
        window_loss = 0.0
        window_grad = 0.0
        window_audio_sec = 0.0
        window_steps = 0

        for step_in_epoch, batch in enumerate(loader, start=1):
            if step_in_epoch > args.steps_per_epoch:
                break

            specs = batch["specs"].to(device, non_blocking=True)
            tok_lens = batch["token_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            tgt_lens = batch["target_lengths"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(specs, valid_lengths=tok_lens)
                log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
                loss = ctc_loss_fn(log_probs, targets, tok_lens, tgt_lens)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            window_loss += float(loss.item())
            window_grad += grad_norm
            window_audio_sec += float(batch["audio_sec"])
            window_steps += 1

            if step_in_epoch % args.log_every == 0 or step_in_epoch == args.steps_per_epoch:
                dt = max(1e-6, time.perf_counter() - window_t0)
                avg_loss = window_loss / window_steps
                avg_grad = window_grad / window_steps
                audio_rate = window_audio_sec / dt
                lr_now = scheduler.get_last_lr()[0]
                elapsed = time.perf_counter() - train_start_time
                eta_sec = (elapsed / max(1, global_step)) * max(0, total_steps - global_step)

                logger.info(
                    f"Epoch {epoch:02d}/{args.epochs:02d} │ "
                    f"Step {step_in_epoch:04d}/{args.steps_per_epoch:04d} │ "
                    f"Loss {avg_loss:6.3f} │ "
                    f"Grad {avg_grad:5.2f} │ "
                    f"LR {lr_now:.2e} │ "
                    f"Audio {audio_rate:6.1f} s/s │ "
                    f"ETA {eta_sec/60:4.1f}m"
                )
                window_t0 = time.perf_counter()
                window_loss = 0.0
                window_grad = 0.0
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
            f"[Easy {metrics['easy_cer']:.2%} | Med {metrics['med_cer']:.2%} | Hard {metrics['hard_cer']:.2%}]"
        )

        for bucket_key in ("easy", "med", "hard"):
            if bucket_key in metrics["examples"]:
                ref, pred, cer, m = metrics["examples"][bucket_key]
                snr_str = "clean" if m["snr_db"] is None else f"{m['snr_db']:+.1f}dB"
                logger.info(
                    f"  [{bucket_key.upper():<4}] {m['wpm_target']:4.1f} WPM | {m['pitch_hz']:6.1f} Hz | "
                    f"{m['noise_type']:<7} ({snr_str}) | CER={cer:.1%}"
                )
                logger.info(f"         TGT: {ref}")
                logger.info(f"         PRD: {pred}")

        # Always save latest, and update best checkpoint when overall CER improves
        last_path = os.path.splitext(args.checkpoint)[0] + "_last.pt"
        save_checkpoint(last_path, model, optimizer, model_cfg, fe_cfg, epoch, best_cer)

        if metrics["cer"] < best_cer:
            best_cer = metrics["cer"]
            save_checkpoint(args.checkpoint, model, optimizer, model_cfg, fe_cfg, epoch, best_cer)
            logger.info(f"  ★ New best checkpoint saved -> '{args.checkpoint}' (CER: {best_cer:.2%})")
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
        # Sign-extend 24-bit little-endian integer into int32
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
    """
    Anti-aliased FFT block resampler (pure NumPy, zero external dependencies).
    Processes in 10-second blocks so even hour-long WAV files stay lightweight in RAM.
    """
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

    # Gentle level normalization (matches generator scale)
    peak = float(np.percentile(np.abs(audio), 99.5)) if len(audio) > 0 else 0.0
    if peak > 1e-6:
        audio = np.clip(audio * (0.85 / peak), -1.0, 1.0).astype(np.float32)

    chunk_mel = model_cfg.chunk_size * 2  # 2x time downsampling in stem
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
            ("Checkpoint", f"{args.checkpoint} (epoch {ckpt.get('epoch', '?')}, val CER {ckpt.get('best_cer', float('nan')):.2%})"),
            ("Device", f"{device} | Chunk={chunk_mel} frames ({chunk_audio_ms:.0f} ms audio/step)"),
        ],
    )

    state = model.init_state()
    decoder = StreamingCTCDecoder()

    # Stream audio in constant-memory blocks with exact STFT overlap
    n_samples = len(audio)
    pos = 0
    chunk_idx = 0
    latencies_ms: List[float] = []
    decode_t0 = time.perf_counter()

    # Pad tail so final STFT frame covers the very end of the recording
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
        spec = frontend(torch.from_numpy(seg).to(device)).unsqueeze(0)  # (1, 1, 65, T_mel)

        # Ensure even frame count >= 2 for CausalCNNStem stride=(2,2)
        if spec.size(-1) < 2:
            spec = F.pad(spec, (0, 2 - spec.size(-1)))
        elif spec.size(-1) % 2 == 1:
            spec = F.pad(spec, (0, 1))

        # Trim to exact chunk_mel unless this is the final partial chunk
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
    logger.info(f"  {result_text if result_text else '<empty / no Morse detected>'}")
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
        description="Streaming Morse Code Transformer — On-the-Fly Trainer & Arbitrary-Length WAV Decoder"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Train on GPU/CPU using on-the-fly morse_gen samples.")
    mode.add_argument("--decode-wav", type=str, metavar="PATH", help="Decode any length WAV file via streaming inference.")
    mode.add_argument("--verify", action="store_true", help="Run offline-vs-online parity test and CPU latency check.")

    # Checkpoint & device
    p.add_argument("--checkpoint", type=str, default="morse_transformer_best.pt", help="Checkpoint file path.")
    p.add_argument("--resume", action="store_true", help="Resume training from --checkpoint if it exists.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    p.add_argument("--steps-per-epoch", type=int, default=300, help="Gradient steps per epoch.")
    p.add_argument("--batch-size", type=int, default=24, help="Batch size.")
    p.add_argument("--lr", type=float, default=2e-3, help="Peak OneCycle learning rate.")
    p.add_argument("--num-workers", type=int, default=4, help="CPU worker processes for on-the-fly audio generation.")
    p.add_argument("--val-samples", type=int, default=60, help="Fixed validation samples (split easy/med/hard).")
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false", help="Disable 3-phase curriculum warmup.")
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