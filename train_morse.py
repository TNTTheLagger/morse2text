from __future__ import annotations

import sys

if __name__ == "__main__" and "--live" in sys.argv[1:]:
    # Open the window before importing PyTorch, which takes over a second.
    from live_gui import main

    sys.exit(main())

import argparse
import logging
import math
import os
import queue
import threading
import time
import wave
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import contextlib
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from torch.nn.attention import SDPBackend as _SDPBackend
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel

    _CUDNN_FIRST_BACKENDS = [
        _SDPBackend.CUDNN_ATTENTION,
        _SDPBackend.EFFICIENT_ATTENTION,
        _SDPBackend.MATH,
    ]
    try:
        with _sdpa_kernel(_CUDNN_FIRST_BACKENDS, set_priority=True):
            pass
        _SDPA_SUPPORTS_PRIORITY = True
    except TypeError:
        _SDPA_SUPPORTS_PRIORITY = False
except Exception:
    _sdpa_kernel = None
    _CUDNN_FIRST_BACKENDS = None
    _SDPA_SUPPORTS_PRIORITY = False


def _sdpa_cudnn_context(is_cuda: bool):
    if is_cuda and _sdpa_kernel is not None and _SDPA_SUPPORTS_PRIORITY:
        return _sdpa_kernel(_CUDNN_FIRST_BACKENDS, set_priority=True)
    return contextlib.nullcontext()

from cw_text import tidy_spacing
from morse_gen import MORSE_CODE, generate_morse_batch
from live_dsp import (MAX_CHANNELS, PEAK_SPACING_HZ, Carrier, KeyingTracker, LiveSettings,
                      find_carriers)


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


def log_banner(logger: logging.Logger, title: str, width: int = 80) -> None:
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
# 1. Vocabulary, Text Generators, Alignment & Streaming CTC Decoding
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

# [PATCHED: REAL_WORLD_CW_PHASE8_V1]
CHAPTER_BUCKETS: Tuple[str, ...] = ("easy", "single", "med", "hard", "dead", "rand", "stream", "realcw")
ALL_VAL_BUCKETS: Tuple[str, ...] = ("easy", "single", "med", "hard", "dead", "rand", "stream", "realcw", "long", "long1k")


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
    Eliminates all English/ham-radio language bias across all 45 Morse symbols.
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
                ch = prev_ch if rng.random() < 0.25 else str(rng.choice(ALL_MORSE_CHARS))
                out.append(ch)
                prev_ch = ch
                chars_since_space += 1
        return "".join(out).strip()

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


def generate_exact_length_text(
    rng: np.random.Generator,
    exact_len: int,
    text_mode: str,
    n_pauses: int = 2,
) -> str:
    """Builds a deterministic string of exact character length `exact_len` with optional '\\n' pauses."""
    chunks: List[str] = []
    while len(" ".join(chunks)) < exact_len + 16:
        seg = generate_text_for_mode(rng, target_chars=24, text_mode=text_mode)
        seg = seg.replace("\n", " ").strip()
        if seg:
            chunks.append(seg)

    raw = " ".join(chunks)[:exact_len]
    chars = list(raw)
    while len(chars) < exact_len:
        chars.append(str(rng.choice(ALL_MORSE_CHARS)))

    # Ensure start & end are non-whitespace so strip() keeps exact length
    if chars[0] in (" ", "\n"):
        chars[0] = str(rng.choice(ALPHANUM))
    if chars[-1] in (" ", "\n"):
        chars[-1] = str(rng.choice(ALPHANUM))

    # Replace up to `n_pauses` interior spaces with '\n' long pauses
    if n_pauses > 0:
        space_idxs = [i for i in range(15, exact_len - 15) if chars[i] == " "]
        if space_idxs:
            picks = np.linspace(0, len(space_idxs) - 1, num=min(n_pauses, len(space_idxs)), dtype=int)
            for p_idx in sorted(set(picks.tolist())):
                chars[space_idxs[p_idx]] = "\n"

    return "".join(chars)


def generate_single_lead_text(rng: np.random.Generator, target_chars: int) -> str:
    """
    Chapter 2 generator: ALWAYS starts with 1 character + space + more characters,
    and packs frequent single-character words (~45%) throughout the rest of the sequence.
    """
    target_chars = max(4, int(target_chars))
    pool = ALPHANUM + PUNCT
    first_pool = ALPHANUM if rng.random() < 0.85 else pool
    parts: List[str] = [str(rng.choice(first_pool))]
    cur_len = 1

    # ~25% of sequences open with two consecutive 1-char words (e.g. "J 2 06IRV ...")
    if target_chars >= 6 and rng.random() < 0.25:
        parts.append(str(rng.choice(first_pool)))
        cur_len += 2

    first_followup = True
    while cur_len < target_chars:
        rem = target_chars - cur_len - 1  # space + token
        if rem <= 0:
            break
        if (not first_followup) and (rem == 1 or rng.random() < 0.45):
            tok_pool = ALPHANUM if rng.random() < 0.80 else pool
            token = str(rng.choice(tok_pool))
        else:
            kind = str(rng.choice(["random_group", "words", "callsigns"], p=[0.55, 0.25, 0.20]))
            if kind == "words":
                cands = [w for w in COMMON_WORDS if len(w) >= 2]
                token = str(rng.choice(cands))
            elif kind == "callsigns":
                prefix = "".join(rng.choice(LETTERS, size=int(rng.integers(1, 3))))
                digit = str(rng.integers(0, 10))
                suffix = "".join(rng.choice(LETTERS, size=int(rng.integers(1, 4))))
                token = f"{prefix}{digit}{suffix}"
            else:
                grp_len = int(rng.integers(2, 7))
                g_pool = ALPHANUM + (PUNCT if rng.random() < 0.25 else [])
                token = "".join(rng.choice(g_pool, size=grp_len))
            if len(token) > rem and rem >= 2:
                token = token[:rem]
        parts.append(token)
        cur_len += len(token) + 1
        first_followup = False

    text = " ".join(parts).strip()
    if len(text) > target_chars:
        text = text[:target_chars].rstrip()
    if len(text) < 3 or text[1] != " ":
        ch1 = str(rng.choice(ALPHANUM))
        rest = "".join(rng.choice(ALPHANUM, size=max(2, target_chars - 2)))
        text = f"{ch1} {rest}"
    return text


def _make_real_callsign(rng: np.random.Generator) -> str:
    prefixes = [
        "W", "K", "N", "AA", "AB", "VE", "VA", "G", "M", "DL", "DK", "DF", "DJ",
        "IK", "IZ", "I", "F", "ON", "PA", "SM", "OH", "LA", "SP", "OK", "OM",
        "HA", "HG", "OE", "HB", "EA", "CT", "LZ", "YO", "YU", "S5", "9A",
        "RZ", "UA", "UR", "JA", "JH", "VK", "ZL", "PY", "LU", "ZS",
    ]
    pfx = str(rng.choice(prefixes))
    if pfx in ("9A",):
        dig = str(rng.integers(0, 10))
    else:
        dig = str(rng.integers(0, 10))
    suf = "".join(rng.choice(LETTERS, size=int(rng.integers(1, 4))))
    call = f"{pfx}{dig}{suf}"
    if rng.random() < 0.14:
        call += str(rng.choice(["/P", "/M", "/QRP", "/MM"]))
    return call


def generate_real_cw_text(rng: np.random.Generator, target_chars: int) -> str:
    """
    Phase 8 Real-World CW text generator:
    45% authentic HF CW QSOs, CQ calls, contest exchanges & ragchew (with prosigns & '\\n' turns),
    25% zero-prior arbitrary random sequences, 15% single-char lead, 15% mixed ham/random.
    """
    target_chars = max(4, int(target_chars))
    r = rng.random()
    if r < 0.25:
        return generate_arbitrary_random_text(rng, target_chars)
    if r < 0.40:
        return generate_single_lead_text(rng, target_chars)
    if r < 0.55:
        return generate_mixed_text(rng, target_chars)

    names = [
        "ANDY", "TOM", "BOB", "MAX", "HANS", "PIETRO", "LUCA", "JAN", "PETR",
        "ANNA", "EVA", "MIKE", "JOHN", "ALEX", "SERGEY", "DAVE", "PAUL", "LARS",
    ]
    cities = [
        "ROMA", "BERLIN", "MUNICH", "LONDON", "PARIS", "WIEN", "PRAGUE",
        "BUDAPEST", "WARSAW", "MILANO", "OSLO", "TOKYO", "BOSTON", "DALLAS",
    ]
    rigs = ["IC7300", "FT991A", "KX3", "K3", "TS590", "FT817", "QCX", "FLEX"]
    ants = ["DIPOLE", "YAGI", "EFHW", "VERTICAL", "LOOP", "INV V", "BEAM"]
    wxs = ["SUNNY", "CLOUDY", "RAIN", "WINDY", "COLD", "CLEAR", "SNOW", "WARM"]
    rsts = ["599", "5NN", "579", "589", "559", "59N", "449", "569"]

    c1 = _make_real_callsign(rng)
    c2 = _make_real_callsign(rng)
    n1 = str(rng.choice(names))
    n2 = str(rng.choice(names))

    segments: List[str] = []
    cur_len = 0
    while cur_len < target_chars:
        kind = str(
            rng.choice(
                ["cq", "qso_report", "ragchew", "contest", "turn_reply", "signoff"],
                p=[0.18, 0.22, 0.22, 0.14, 0.14, 0.10],
            )
        )
        if kind == "cq":
            c_call = _make_real_callsign(rng)
            seg = str(
                rng.choice(
                    [
                        f"CQ CQ CQ DE {c_call} {c_call} PSE K",
                        f"CQ DX DE {c_call} {c_call} + K",
                        f"CQ TEST {c_call} {c_call}",
                        f"CQ POTA DE {c_call} {c_call} K",
                    ]
                )
            )
        elif kind == "qso_report":
            rst = str(rng.choice(rsts))
            rig = str(rng.choice(rigs))
            pwr = int(rng.choice([5, 10, 25, 50, 100, 400]))
            ant = str(rng.choice(ants))
            seg = str(
                rng.choice(
                    [
                        f"{c1} DE {c2} = GM DR {n1} TKS FER CALL = UR RST {rst} {rst} = NAME {n2} QTH {rng.choice(cities)} = HW? +",
                        f"R {c2} DE {c1} = FB SIG HR = RIG {rig} PWR {pwr}W ANT {ant} = WX {rng.choice(wxs)} TEMP {int(rng.integers(-5, 32))}C =",
                        f"UR RST {rst} ES SOLID COPY HR = QTH NR {rng.choice(cities)} = PSE KN",
                    ]
                )
            )
        elif kind == "ragchew":
            seg = str(
                rng.choice(
                    [
                        f"FB DR {n1} MNI TKS FOR KIND WISHES ES NICE QSO",
                        f"PERFETTO {n1} A PRESTO 73 CIAO",
                        f"VY NICE QSO HPE CUAGN SOON 73 ES GL",
                        f"SORRY QRM PSE QRS AGN? NR {int(rng.integers(1, 999))}",
                        f"LKG FWD TO NX ONE = ALL THE BEST TO U ES FAMILY =",
                        f"SRI QSB HR BUT SOLID COPY = TNX FER INFO =",
                    ]
                )
            )
        elif kind == "contest":
            nr = f"{int(rng.integers(1, 999)):03d}"
            c_dx = _make_real_callsign(rng)
            seg = str(
                rng.choice(
                    [
                        f"{c_dx} 5NN {nr} TU",
                        f"TU {c_dx} 599 {nr} BK",
                        f"R 5NN {nr} {nr} K",
                        f"QRZ? DE {c1} TEST",
                    ]
                )
            )
        elif kind == "turn_reply":
            rst = str(rng.choice(rsts))
            seg = f"{c1} DE {c2} KN\nR {c2} DE {c1} = TU {n2} UR {rst} ="
        else:
            seg = str(
                rng.choice(
                    [
                        f"HPE CUAGN 73 + {c1} DE {c2} SK",
                        f"MNI TKS DR {n1} 73 73 TU E E",
                        f"VY 73 ES BEST DX + {c2} DE {c1} K",
                    ]
                )
            )

        sep = "\n" if (segments and rng.random() < 0.30) else " "
        segments.append((sep if segments else "") + seg)
        cur_len += len(seg) + 1

    text = "".join(segments).strip()
    if len(text) > target_chars:
        cut = text[:target_chars].rstrip()
        text = cut if cut else text[:target_chars]
    return text if text else str(rng.choice(ALL_MORSE_CHARS))


def generate_text_for_mode(rng: np.random.Generator, target_chars: int, text_mode: str) -> str:
    if text_mode == "real_cw":
        return generate_real_cw_text(rng, target_chars)
    if text_mode == "single_lead":
        return generate_single_lead_text(rng, target_chars)
    if text_mode == "pure_random":
        return generate_arbitrary_random_text(rng, target_chars)
    if text_mode == "both":
        r = rng.random()
        if r < 0.45:
            return generate_arbitrary_random_text(rng, target_chars)
        if r < 0.65:
            return generate_single_lead_text(rng, target_chars)
        return generate_mixed_text(rng, target_chars)
    return generate_mixed_text(rng, target_chars)


def encode_text(text: str, char_to_id: Dict[str, int] = CHAR_TO_ID) -> List[int]:
    return [char_to_id[ch] for ch in text if ch in char_to_id and ch != "<blank>"]


def greedy_ctc_decode_ids(
    ids: List[int],
    valid_len: Optional[int] = None,
    id_to_char: Dict[int, str] = ID_TO_CHAR,
) -> str:
    """Greedy CTC decode from a precomputed 1D list of argmax token IDs."""
    if valid_len is not None:
        ids = ids[:valid_len]
    out: List[str] = []
    prev = BLANK_ID
    for tok in ids:
        if tok != BLANK_ID and tok != prev:
            out.append(id_to_char[tok])
        prev = tok
    return "".join(out)


def greedy_ctc_decode(
    logits_2d: torch.Tensor,
    valid_len: Optional[int] = None,
    id_to_char: Dict[int, str] = ID_TO_CHAR,
) -> str:
    """Greedy CTC decode for a single (T, V) tensor."""
    if valid_len is not None:
        logits_2d = logits_2d[:valid_len]
    return greedy_ctc_decode_ids(logits_2d.argmax(dim=-1).tolist(), id_to_char=id_to_char)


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
                    prev_row[j] + 1,
                    curr_row[j - 1] + 1,
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1] / len(ref)


def align_strings(reference: str, hypothesis: str) -> List[Tuple[str, str, str]]:
    """
    Optimal Levenshtein character alignment between reference and hypothesis.
    Returns a list of (op, ref_char, hyp_char) where op in {'eq', 'sub', 'ins', 'del'}.
    """
    ref = reference.strip()
    hyp = hypothesis.strip()
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        r_ch = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_ch == hyp[j - 1] else 1
            a = prev[j] + 1
            b = row[j - 1] + 1
            c = prev[j - 1] + cost
            row[j] = a if a <= b and a <= c else (b if b <= c else c)

    ops: List[Tuple[str, str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("eq", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
        else:
            ops.append(("del", ref[i - 1], ""))
            i -= 1

    ops.reverse()
    return ops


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
            return norm.unsqueeze(0)
        return norm.unsqueeze(1)

    @torch.no_grad()
    def forward_batch(
        self, audio_batch: torch.Tensor, lengths: torch.Tensor, align_tokens: int = 8
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        specs = self.forward(audio_batch)

        mel_lens = torch.where(
            lengths >= self.cfg.n_fft,
            (lengths - self.cfg.n_fft) // self.cfg.hop_length + 1,
            torch.ones_like(lengths),
        )

        # Pad mel width to a multiple of (2 * align_tokens) so T_tok is quantized to align_tokens.
        # In training (align_tokens=64), this collapses ~60 unseen T shapes into ~8 fixed buckets,
        # eliminating per-T cuDNN plan compilation penalties and 4GB VRAM allocator fragmentation.
        mel_align = max(2, int(align_tokens) * 2)
        t_mel = specs.size(-1)
        rem = t_mel % mel_align
        if t_mel < mel_align:
            specs = F.pad(specs, (0, mel_align - t_mel))
        elif rem != 0:
            specs = F.pad(specs, (0, mel_align - rem))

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

    def get_cos_sin(
        self, start_pos: int, seq_len: int, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        if needed > self.cos_table.size(0):
            self._build_cache(max(needed, self.cos_table.size(0) * 2))
        cos = self.cos_table[start_pos:needed].to(dtype)[None, None, :, :]
        sin = self.sin_table[start_pos:needed].to(dtype)[None, None, :, :]
        return cos, sin

    @staticmethod
    def apply_with_cos_sin(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def apply(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        cos, sin = self.get_cos_sin(start_pos, x.size(2), x.dtype)
        return self.apply_with_cos_sin(x, cos, sin)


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
            attn_mask: Optional[torch.Tensor] = None,
            rope_cos: Optional[torch.Tensor] = None,
            rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if rope_cos is not None and rope_sin is not None:
            cos = rope_cos if rope_cos.dtype == q.dtype else rope_cos.to(q.dtype)
            sin = rope_sin if rope_sin.dtype == q.dtype else rope_sin.to(q.dtype)
            q = RotaryEmbedding.apply_with_cos_sin(q, cos, sin)
            k = RotaryEmbedding.apply_with_cos_sin(k, cos, sin)
        else:
            q = rope.apply(q, start_pos=0)
            k = rope.apply(k, start_pos=0)

        C = self.chunk_size
        L = self.left_chunks
        window_thresh = max(1024, (L + 2) * C)
        if T > window_thresh:
            G = max(1, L)
            Q_blk = G * C
            pad_left = L * C
            K_blk = (L + G) * C
            pad_right = (Q_blk - (T % Q_blk)) % Q_blk
            N_blk = (T + pad_right) // Q_blk

            q_blk = F.pad(q, (0, 0, 0, pad_right)).view(B, self.n_heads, N_blk, Q_blk, self.head_dim)
            q_blk = q_blk.permute(0, 2, 1, 3, 4).reshape(B * N_blk, self.n_heads, Q_blk, self.head_dim)
            k_blk = F.pad(k, (0, 0, pad_left, pad_right)).unfold(2, K_blk, Q_blk)
            k_blk = k_blk.permute(0, 2, 1, 4, 3).reshape(B * N_blk, self.n_heads, K_blk, self.head_dim)
            v_blk = F.pad(v, (0, 0, pad_left, pad_right)).unfold(2, K_blk, Q_blk)
            v_blk = v_blk.permute(0, 2, 1, 4, 3).reshape(B * N_blk, self.n_heads, K_blk, self.head_dim)

            if attn_mask is not None:
                blk_mask = attn_mask
            else:
                r_idx = torch.arange(Q_blk, device=x.device)
                w_idx = torch.arange(K_blk, device=x.device)
                qc_local = (r_idx // C)[:, None]
                kc_local = ((w_idx // C) - L)[None, :]
                causal_local = (kc_local <= qc_local) & (kc_local >= qc_local - L)
                blk_starts = (torch.arange(N_blk, device=x.device) * Q_blk)[:, None]
                q_pos = blk_starts + r_idx[None, :]
                k_pos = blk_starts - pad_left + w_idx[None, :]
                lens = valid_lengths if valid_lengths is not None else torch.full((B,), T, device=x.device)
                q_ok = q_pos[None, :, :] < lens[:, None, None]
                k_ok = (k_pos[None, :, :] >= 0) & (k_pos[None, :, :] < lens[:, None, None])
                self_diag = w_idx[None, :] == (pad_left + r_idx[:, None])
                blk_mask = (
                    (q_ok[:, :, :, None] & k_ok[:, :, None, :] & causal_local[None, None, :, :])
                    | ((~q_ok[:, :, :, None]) & self_diag[None, None, :, :])
                ).reshape(B * N_blk, 1, Q_blk, K_blk)

            if blk_mask.is_floating_point() and blk_mask.dtype != q_blk.dtype:
                blk_mask = blk_mask.to(q_blk.dtype)
            with _sdpa_cudnn_context(x.is_cuda):
                attn_out = F.scaled_dot_product_attention(
                    q_blk,
                    k_blk,
                    v_blk,
                    attn_mask=blk_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                )
            attn_out = attn_out.view(B, N_blk, self.n_heads, Q_blk, self.head_dim).permute(0, 2, 1, 3, 4)
            attn_out = attn_out.reshape(B, self.n_heads, N_blk * Q_blk, self.head_dim)[:, :, :T, :]
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
            return self.out_proj(attn_out)

        if attn_mask is not None:
            mask = attn_mask
        else:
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

        if mask.is_floating_point() and mask.dtype != q.dtype:
            mask = mask.to(q.dtype)
        with _sdpa_cudnn_context(x.is_cuda):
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
            attn_mask: Optional[torch.Tensor] = None,
            rope_cos: Optional[torch.Tensor] = None,
            rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop1(
            self.attn.forward_offline(
                self.norm1(x),
                rope,
                valid_lengths,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
        )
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
        max_offline_tokens: int = 8192,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.left_chunks = left_chunks
        self.n_layers = n_layers
        # Pre-allocate 65,536 RoPE positions (~4 MB) so cos/sin buffers never resize and invalidate torch.compile guards
        max_pos = max(max_offline_tokens, 65536, chunk_size * (left_chunks + 1))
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

    def _build_offline_mask(
        self,
        T: int,
        valid_lengths: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        chunk_id = idx // self.chunk_size
        q_c = chunk_id[:, None]
        k_c = chunk_id[None, :]
        mask = (k_c <= q_c) & (k_c >= q_c - self.left_chunks)

        if valid_lengths is not None:
            k_valid = idx[None, :] < valid_lengths[:, None]
            q_pad = ~k_valid
            eye = torch.eye(T, dtype=torch.bool, device=device)
            mask = (mask[None, :, :] & k_valid[:, None, :]) | (q_pad[:, :, None] & eye[None, :, :])
            mask = mask[:, None, :, :]
        return mask

    def _build_window_mask(
        self,
        B: int,
        T: int,
        valid_lengths: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        C = self.chunk_size
        L = self.left_chunks
        G = max(1, L)
        Q_blk = G * C
        pad_left = L * C
        K_blk = (L + G) * C
        pad_right = (Q_blk - (T % Q_blk)) % Q_blk
        N_blk = (T + pad_right) // Q_blk

        r_idx = torch.arange(Q_blk, device=device)
        w_idx = torch.arange(K_blk, device=device)
        qc_local = (r_idx // C)[:, None]
        kc_local = ((w_idx // C) - L)[None, :]
        causal_local = (kc_local <= qc_local) & (kc_local >= qc_local - L)
        blk_starts = (torch.arange(N_blk, device=device) * Q_blk)[:, None]
        q_pos = blk_starts + r_idx[None, :]
        k_pos = blk_starts - pad_left + w_idx[None, :]
        lens = valid_lengths if valid_lengths is not None else torch.full((B,), T, device=device)
        q_ok = q_pos[None, :, :] < lens[:, None, None]
        k_ok = (k_pos[None, :, :] >= 0) & (k_pos[None, :, :] < lens[:, None, None])
        self_diag = w_idx[None, :] == (pad_left + r_idx[:, None])
        blk_mask = (
            (q_ok[:, :, :, None] & k_ok[:, :, None, :] & causal_local[None, None, :, :])
            | ((~q_ok[:, :, :, None]) & self_diag[None, None, :, :])
        )
        return blk_mask.reshape(B * N_blk, 1, Q_blk, K_blk)

    def forward(
        self,
        spec: torch.Tensor,
        valid_lengths: Optional[torch.Tensor] = None,
        force_ckpt: bool = False,
    ) -> torch.Tensor:
        x, _, _ = self.stem(spec)
        B, T, _ = x.shape
        window_thresh = max(1024, (self.left_chunks + 2) * self.chunk_size)
        if T > window_thresh:
            attn_mask = self._build_window_mask(B, T, valid_lengths, x.device)
            # Always checkpoint long streaming sequences (>1024 tok) during training:
            # prevents 4GB VRAM OOMs and eliminates symbolic B*T*n_layers Dynamo recompile guards.
            use_ckpt = self.training and torch.is_grad_enabled()
        else:
            attn_mask = self._build_offline_mask(T, valid_lengths, x.device)
            use_ckpt = self.training and torch.is_grad_enabled() and force_ckpt
        # Pre-convert bool mask to additive float mask ONCE (in-place to halve peak VRAM)
        if x.is_cuda and attn_mask.dtype == torch.bool:
            float_mask = torch.zeros(attn_mask.shape, dtype=x.dtype, device=x.device)
            float_mask.masked_fill_(~attn_mask, float("-inf"))
            attn_mask = float_mask
        rope_cos, rope_sin = self.rope.get_cos_sin(0, T, x.dtype)
        for block in self.blocks:
            if use_ckpt:
                x = grad_checkpoint(
                    block.forward_offline,
                    x,
                    self.rope,
                    None,
                    attn_mask,
                    rope_cos,
                    rope_sin,
                    use_reentrant=False,
                )
            else:
                x = block.forward_offline(
                    x, self.rope, attn_mask=attn_mask, rope_cos=rope_cos, rope_sin=rope_sin
                )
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


    @torch.no_grad()
    def forward_streaming_full(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Runs exact streaming chunked inference over an arbitrary-length (1, 1, F, T_mel)
        spectrogram with O(1) memory — ideal for super-long 100+ character validation clips.
        """
        chunk_mel = self.chunk_size * 2
        t_mel = spec.size(-1)
        state = self.init_state()
        outs: List[torch.Tensor] = []
        for start in range(0, t_mel, chunk_mel):
            chunk = spec[:, :, :, start : start + chunk_mel]
            logits_c, state = self.forward_chunk(chunk, state)
            outs.append(logits_c)
        return torch.cat(outs, dim=1)


# ===========================================================================
# 7. 6-Phase Curriculum & Direct GPU Batch Synthesis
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
    text_mode: str = "mixed"
    char_len_range: Optional[Tuple[int, int]] = None
    difficulty_mix: bool = False
    max_batch_size: Optional[int] = None
    p_real_cw: float = 0.0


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
        name="Phase 2: Leading 1-Char & Frequent Single-Char Words",
        wpm_range=(12.0, 30.0),
        pitch_range=(450.0, 950.0),
        snr_range=(10.0, 26.0),
        noise_types=("none", "white", "pink"),
        p_speed_dev=0.25,
        p_drift=0.15,
        p_farnsworth=0.0,
        long_pause_prob=0.0,
        pad_sec=(0.15, 0.40),
        p_dead_air=0.0,
        target_sec_range=(3.0, 7.5),
        text_mode="single_lead",
    ),
    CurriculumStage(
        name="Phase 3: Generalization (Speed, Pitch & Fading)",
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
        name="Phase 4: Hard Mode (Low SNR, Crackle & Full Drift)",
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
        name="Phase 5: Dead Air, Long Pauses & Real-World CW",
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
        name="Phase 6: Arbitrary Random Sequences, Spaces & Dead Air",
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
    CurriculumStage(
        name="Phase 7: Long Streaming Sequences (100–500 Chars, All Difficulties & Mixed/Random)",
        wpm_range=(6.0, 42.0),
        pitch_range=(300.0, 1200.0),
        snr_range=(-6.0, 18.0),
        noise_types=("none", "white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.75,
        p_drift=0.60,
        p_farnsworth=0.25,
        long_pause_prob=0.08,
        long_pause_sec=(1.5, 4.0),
        pad_sec=(0.15, 2.5),
        p_dead_air=0.04,
        empty_duration_sec=(2.0, 6.0),
        target_sec_range=(15.0, 120.0),
        text_mode="both",
        char_len_range=(100, 500),
        difficulty_mix=True,
        max_batch_size=4,
    ),
    CurriculumStage(
        name="Phase 8: Real-World On-Air CW (Human Fists, SDR AGC, Bandpass, QRM & QSOs)",
        wpm_range=(8.0, 38.0),
        pitch_range=(320.0, 1180.0),
        snr_range=(-6.0, 22.0),
        noise_types=("white", "pink", "brown", "crackle", "qsb", "mixed"),
        p_speed_dev=0.95,
        p_drift=0.65,
        p_farnsworth=0.18,
        long_pause_prob=0.18,
        long_pause_sec=(1.2, 4.0),
        pad_sec=(0.15, 2.5),
        p_dead_air=0.06,
        empty_duration_sec=(1.5, 5.0),
        target_sec_range=(4.0, 45.0),
        text_mode="real_cw",
        char_len_range=(20, 180),
        difficulty_mix=False,
        max_batch_size=8,
        p_real_cw=0.88,
    ),
]


def get_stage_for_epoch(epoch: int, total_epochs: int, use_curriculum: bool) -> Tuple[int, CurriculumStage]:
    if not use_curriculum:
        return len(CURRICULUM_STAGES), CURRICULUM_STAGES[-1]
    frac = (epoch - 1) / max(1, total_epochs)
    if frac < 0.08:
        return 1, CURRICULUM_STAGES[0]
    if frac < 0.18:
        return 2, CURRICULUM_STAGES[1]
    if frac < 0.30:
        return 3, CURRICULUM_STAGES[2]
    if frac < 0.44:
        return 4, CURRICULUM_STAGES[3]
    if frac < 0.58:
        return 5, CURRICULUM_STAGES[4]
    if frac < 0.72:
        return 6, CURRICULUM_STAGES[5]
    if frac < 0.86:
        return 7, CURRICULUM_STAGES[6]
    return 8, CURRICULUM_STAGES[7]


def _sample_clip_params(
    stage: CurriculumStage,
    count: int,
    rng: np.random.Generator,
) -> Tuple[List[str], List[float], List[float], List[Optional[float]], List[str], List[bool], List[bool], List[bool], List[bool]]:
    if not stage.difficulty_mix:
        wpms = rng.uniform(stage.wpm_range[0], stage.wpm_range[1], size=count).tolist()
        pitches = rng.uniform(stage.pitch_range[0], stage.pitch_range[1], size=count).tolist()
        noise_types = rng.choice(stage.noise_types, size=count).tolist()
        snrs = [None if nt == "none" else float(rng.uniform(*stage.snr_range)) for nt in noise_types]
        speed_devs = (rng.random(count) < stage.p_speed_dev).tolist()
        drifts = (rng.random(count) < stage.p_drift).tolist()
        farnsworths = (rng.random(count) < stage.p_farnsworth).tolist()
        real_cws = (rng.random(count) < stage.p_real_cw).tolist()
        min_chars = 1 if stage.text_mode == "pure_random" else 4
        texts: List[str] = []
        for i in range(count):
            if stage.p_dead_air > 0.0 and rng.random() < stage.p_dead_air:
                texts.append("")
            elif stage.char_len_range is not None:
                est_chars = int(rng.integers(stage.char_len_range[0], stage.char_len_range[1] + 1))
                max_sec = float(stage.target_sec_range[1])
                fw_mult = 2.0 if farnsworths[i] else 1.0
                est_sec_per_char = (6.5 + 3.5 * fw_mult) * (1.2 / max(wpms[i], 1.0))
                max_chars_for_dur = max(20, int(max_sec / max(est_sec_per_char, 1e-3)))
                if est_chars > max_chars_for_dur:
                    est_chars = max_chars_for_dur
                texts.append(generate_text_for_mode(rng, target_chars=est_chars, text_mode=stage.text_mode))
            else:
                target_sec = float(rng.uniform(*stage.target_sec_range))
                est_chars = int(np.clip(round((wpms[i] * 5.0 / 60.0) * target_sec), min_chars, 28))
                texts.append(generate_text_for_mode(rng, target_chars=est_chars, text_mode=stage.text_mode))
        return texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths, real_cws

    texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths = [], [], [], [], [], [], [], []
    lo_ch, hi_ch = stage.char_len_range if stage.char_len_range is not None else (100, 500)
    for _ in range(count):
        tier = int(rng.integers(0, 6))
        src = CURRICULUM_STAGES[tier]
        wpm = float(rng.uniform(*src.wpm_range))
        pitch = float(rng.uniform(*src.pitch_range))
        nt = str(rng.choice(src.noise_types))
        snr = None if nt == "none" else float(rng.uniform(*src.snr_range))
        sdev = bool(rng.random() < src.p_speed_dev)
        drift = bool(rng.random() < src.p_drift)
        fw = bool(rng.random() < src.p_farnsworth)
        if stage.p_dead_air > 0.0 and tier >= 4 and rng.random() < stage.p_dead_air:
            txt = ""
        else:
            if lo_ch < 100 < hi_ch:
                # Final Challenge: balance short/medium chapter lengths (15–100ch) with long streaming lengths (100–350ch)
                if rng.random() < 0.55:
                    n_chars = int(rng.integers(lo_ch, 101))
                else:
                    n_chars = int(rng.integers(100, hi_ch + 1))
            else:
                n_chars = int(rng.integers(lo_ch, hi_ch + 1))
            # Respect stage.target_sec_range[1] so 6 WPM + Farnsworth clips don't grow to 20+ minutes and OOM 4GB VRAM
            max_sec = float(stage.target_sec_range[1])
            fw_mult = 2.0 if fw else 1.0
            est_sec_per_char = (6.5 + 3.5 * fw_mult) * (1.2 / max(wpm, 1.0))
            max_chars_for_dur = max(25, int(max_sec / max(est_sec_per_char, 1e-3)))
            if n_chars > max_chars_for_dur:
                n_chars = max_chars_for_dur
            if tier == 1:
                clip_mode = "single_lead"
            elif tier == 5:
                clip_mode = "pure_random"
            else:
                clip_mode = stage.text_mode
            txt = generate_text_for_mode(rng, target_chars=n_chars, text_mode=clip_mode)
        texts.append(txt)
        pitches.append(pitch)
        wpms.append(wpm)
        snrs.append(snr)
        noise_types.append(nt)
        speed_devs.append(sdev)
        drifts.append(drift)
        farnsworths.append(fw)
    real_cws = (rng.random(count) < stage.p_real_cw).tolist()
    return texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths, real_cws


@torch.no_grad()
def generate_gpu_batch(
    stage: CurriculumStage,
    batch_size: int,
    frontend: CausalSpectrogramFrontend,
    rng: np.random.Generator,
    device: torch.device,
    return_meta: bool = False,
) -> Dict[str, Any]:
    texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths, real_cws = _sample_clip_params(
        stage, batch_size, rng
    )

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
        real_cw=real_cws,
    )

    specs, token_lengths = frontend.forward_batch(audio_b, lengths)
    audio_samples = int(lengths.sum(dtype=torch.int64).item())
    audio_sec = audio_samples / float(frontend.cfg.sample_rate)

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
        "audio_samples": audio_samples,
    }

_CHAR_DIT_LEN: Dict[str, int] = {
    ch: sum(3 if sym == "-" else 1 for sym in pat) + max(0, len(pat) - 1)
    for ch, pat in MORSE_CODE.items()
}


def _estimate_clip_sec(
    text: str, wpm: float, farnsworth: bool, stage: CurriculumStage
) -> float:
    if not text:
        return 0.5 * (stage.empty_duration_sec[0] + stage.empty_duration_sec[1])
    dits = 0.0
    n_spaces = 0
    prev_was_char = False
    for ch in text:
        if ch == " ":
            dits += 7.0 * (2.0 if farnsworth else 1.0)
            n_spaces += 1
            prev_was_char = False
        elif ch == "\n":
            n_spaces += 1
            prev_was_char = False
        elif ch in _CHAR_DIT_LEN:
            if prev_was_char:
                dits += 3.0 * (2.0 if farnsworth else 1.0)
            dits += _CHAR_DIT_LEN[ch]
            prev_was_char = True
    avg_pad = stage.pad_sec[0] + stage.pad_sec[1]  # lead + trail mean
    avg_lp = 0.5 * (stage.long_pause_sec[0] + stage.long_pause_sec[1])
    return dits * (1.2 / max(wpm, 1.0)) + avg_pad + n_spaces * stage.long_pause_prob * avg_lp


import queue as _queue
import threading as _threading


class PrefetchBatchLoader:
    """Overlaps CPU/GPU batch synthesis one batch ahead of training on a dedicated CUDA stream."""

    def __init__(
        self,
        batch_gen: "BucketedBatchGenerator",
        stage: "CurriculumStage",
        batch_size: int,
        frontend: "CausalSpectrogramFrontend",
        rng: np.random.Generator,
        device: torch.device,
        num_steps: int,
    ) -> None:
        self._batch_gen = batch_gen
        self._stage = stage
        self._batch_size = batch_size
        self._frontend = frontend
        self._rng = rng
        self._device = device
        self._num_steps = int(num_steps)
        self._is_cuda = device.type == "cuda"
        self._stream = torch.cuda.Stream(device=device) if self._is_cuda else None
        self._q: _queue.Queue = _queue.Queue(maxsize=1)
        self._stop = _threading.Event()
        self._thread = _threading.Thread(target=self._worker, name="morse-prefetch", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        prev_evt = None
        try:
            for _ in range(self._num_steps):
                if self._stop.is_set():
                    break
                # Wait for previous batch's async H2D copy & synth to complete before reusing pinned buffers
                if prev_evt is not None:
                    prev_evt.synchronize()
                    prev_evt = None
                if self._stop.is_set():
                    break

                if self._stream is not None:
                    with torch.cuda.stream(self._stream):
                        batch = self._batch_gen.next_batch(
                            stage=self._stage,
                            batch_size=self._batch_size,
                            frontend=self._frontend,
                            rng=self._rng,
                            device=self._device,
                        )
                        evt = torch.cuda.Event()
                        evt.record(self._stream)
                    prev_evt = evt
                else:
                    batch = self._batch_gen.next_batch(
                        stage=self._stage,
                        batch_size=self._batch_size,
                        frontend=self._frontend,
                        rng=self._rng,
                        device=self._device,
                    )
                    evt = None

                while not self._stop.is_set():
                    try:
                        self._q.put((batch, evt, None), timeout=0.1)
                        break
                    except _queue.Full:
                        continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put((None, None, exc), timeout=0.1)
                    break
                except _queue.Full:
                    continue

    def next_batch(self) -> Dict[str, Any]:
        batch, evt, exc = self._q.get()
        if exc is not None:
            raise exc
        if evt is not None:
            cur = torch.cuda.current_stream(self._device)
            cur.wait_event(evt)
            for val in batch.values():
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    val.record_stream(cur)
        return batch

    def iter_steps(self):
        try:
            for step in range(1, self._num_steps + 1):
                yield step
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except _queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


class BucketedBatchGenerator:
    """Pools `pool_batches * batch_size` specs, sorts by duration, and yields shuffled buckets."""

    def __init__(self, pool_batches: int = 8) -> None:
        self.pool_batches = max(1, int(pool_batches))
        self._pending: List[List[Tuple[Any, ...]]] = []

    def reset(self) -> None:
        self._pending.clear()

    def _refill(
        self, stage: CurriculumStage, batch_size: int, rng: np.random.Generator
    ) -> None:
        n = batch_size * self.pool_batches
        texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths, real_cws = _sample_clip_params(
            stage, n, rng
        )
        items: List[Tuple[float, Any, ...]] = []
        for i in range(n):
            est_sec = _estimate_clip_sec(texts[i], wpms[i], farnsworths[i], stage)
            items.append((est_sec, texts[i], pitches[i], wpms[i], snrs[i], noise_types[i], speed_devs[i], drifts[i], farnsworths[i], real_cws[i]))

        items.sort(key=lambda row: row[0])
        if stage.char_len_range is not None:
            # Budget total audio seconds per batch (<=180s ≈ 7,500 tokens) to prevent 4GB OOM & WDDM thrashing
            max_batch_sec = 180.0
            buckets = []
            pos = 0
            while pos < n:
                end = pos + 1
                while end < n and (end - pos) < batch_size:
                    cand_max_dur = items[end][0]
                    if (end - pos + 1) * cand_max_dur > max_batch_sec:
                        break
                    end += 1
                buckets.append(items[pos:end])
                pos = end
        else:
            buckets = [items[k : k + batch_size] for k in range(0, n, batch_size)]
        order = rng.permutation(len(buckets)).tolist()
        self._pending = [buckets[idx] for idx in order]

    @torch.no_grad()
    def next_batch(
        self,
        stage: CurriculumStage,
        batch_size: int,
        frontend: CausalSpectrogramFrontend,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Dict[str, Any]:
        if not self._pending:
            self._refill(stage, batch_size, rng)
        chunk = self._pending.pop()
        _, texts, pitches, wpms, snrs, noise_types, speed_devs, drifts, farnsworths, real_cws = zip(*chunk)

        audio_b, lengths, clean_texts, _ = generate_morse_batch(
            texts=list(texts),
            pitches=list(pitches),
            speeds=list(wpms),
            noise_intensities=list(snrs),
            noise_types=list(noise_types),
            speed_deviations=list(speed_devs),
            drifts=list(drifts),
            farnsworth=list(farnsworths),
            long_pause_prob=stage.long_pause_prob,
            long_pause_sec=stage.long_pause_sec,
            long_pause_token="\n",
            sample_rate=frontend.cfg.sample_rate,
            pad_sec=stage.pad_sec,
            empty_duration_sec=stage.empty_duration_sec,
            seed=int(rng.integers(0, 2**31 - 1)),
            device=device,
            return_meta=False,
            real_cw=list(real_cws),
        )
        align_tok = 32 if device.type == "cuda" else 8
        specs, token_lengths = frontend.forward_batch(audio_b, lengths, align_tokens=align_tok)
        audio_samples_t = lengths.sum(dtype=torch.int64)

        encoded = [encode_text(txt) for txt in clean_texts]
        tgt_len_list = [len(seq) for seq in encoded]
        n_empty = sum(1 for x in tgt_len_list if x == 0)
        flat_targets = [tok for seq in encoded for tok in seq]
        nb = device.type == "cuda"
        return {
            "specs": specs,
            "token_lengths": token_lengths,
            "targets": torch.tensor(flat_targets, dtype=torch.long).to(device, non_blocking=nb),
            "target_lengths": torch.tensor(tgt_len_list, dtype=torch.long).to(device, non_blocking=nb),
            "n_empty": n_empty,
            "texts": clean_texts,
            "metas": None,
            "audio_samples_t": audio_samples_t,
        }


def compute_per_sample_losses(
    logits: torch.Tensor,
    tok_lens: torch.Tensor,
    targets: torch.Tensor,
    tgt_lens: torch.Tensor,
) -> torch.Tensor:
    """
    Computes length-normalized CTC loss per active clip and masked <blank> NLL
    per dead-air clip (target_length == 0). Matches nn.CTCLoss(reduction='mean') scaling.
    """
    B = logits.size(0)
    device = logits.device
    log_probs = logits.float().log_softmax(dim=-1)
    per_sample = torch.zeros(B, dtype=torch.float32, device=device)

    non_empty = tgt_lens > 0
    if bool(non_empty.any()):
        raw_ctc = F.ctc_loss(
            log_probs[non_empty].transpose(0, 1),
            targets,
            tok_lens[non_empty],
            tgt_lens[non_empty],
            blank=BLANK_ID,
            reduction="none",
            zero_infinity=True,
        )
        norm_ctc = raw_ctc / tgt_lens[non_empty].clamp(min=1).float()
        norm_ctc = torch.where(torch.isfinite(norm_ctc), norm_ctc, torch.zeros_like(norm_ctc))
        per_sample[non_empty] = norm_ctc

    empty = ~non_empty
    if bool(empty.any()):
        blank_lp = log_probs[empty, :, BLANK_ID]
        t_idx = torch.arange(log_probs.size(1), device=device).unsqueeze(0)
        valid_mask = (t_idx < tok_lens[empty].unsqueeze(1)).float()
        dead_loss = -(blank_lp * valid_mask).sum(dim=1) / tok_lens[empty].clamp(min=1).float()
        per_sample[empty] = dead_loss

    return per_sample


def compute_ctc_and_dead_air_loss(
    logits: torch.Tensor,
    tok_lens: torch.Tensor,
    targets: torch.Tensor,
    tgt_lens: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss,
    n_empty: Optional[int] = None,
) -> torch.Tensor:
    B = logits.size(0)
    log_probs = logits.float().log_softmax(dim=-1)

    if n_empty == 0:
        return ctc_loss_fn(log_probs.transpose(0, 1), targets, tok_lens, tgt_lens)

    non_empty = tgt_lens > 0
    if n_empty is None:
        n_non_empty = int(non_empty.sum().item())
        n_empty = B - n_non_empty
    else:
        n_non_empty = B - n_empty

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
        blank_lp = log_probs[empty, :, BLANK_ID]
        t_idx = torch.arange(log_probs.size(1), device=logits.device).unsqueeze(0)
        valid_mask = (t_idx < tok_lens[empty].unsqueeze(1)).float()
        dead_loss = (-(blank_lp * valid_mask).sum(dim=1) / tok_lens[empty].clamp(min=1).float()).mean()
        loss_parts.append(dead_loss * (n_empty / B))

    return loss_parts[0] if len(loss_parts) == 1 else (loss_parts[0] + loss_parts[1])


def build_fixed_validation_set(
    frontend: CausalSpectrogramFrontend,
    samples_per_bucket: int = 100,
    long_samples_per_bucket: int = 25,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
    gen_batch_size: int = 32,
    char_len_range: Tuple[int, int] = (50, 100),
) -> List[Dict[str, Any]]:
    """
    Builds deterministic validation suite:
      - `samples_per_bucket` clips (50–100 chars by default) for EACH of the 5 curriculum chapters
        (easy/med/hard/dead/rand -> 5 * samples_per_bucket clips)
      - PLUS 2 super-long 100-character stress tests (`long` bucket)
    Synthesizes in small mini-batches to avoid GPU VRAM spikes on 4GB GPUs.
    """
    rng = np.random.default_rng(seed)
    buckets = [
        ("easy", CURRICULUM_STAGES[0]),
        ("single", CURRICULUM_STAGES[1]),
        ("med", CURRICULUM_STAGES[2]),
        ("hard", CURRICULUM_STAGES[3]),
        ("dead", CURRICULUM_STAGES[4]),
        ("rand", CURRICULUM_STAGES[5]),
    ]
    count_per_bucket = max(1, int(samples_per_bucket))
    chunk_bs = max(1, int(gen_batch_size))
    lo_ch = max(1, int(char_len_range[0]))
    hi_ch = max(lo_ch, int(char_len_range[1]))

    val_items: List[Dict[str, Any]] = []
    for bucket_name, stage in buckets:
        stage_kwargs = {**asdict(stage), "char_len_range": (lo_ch, hi_ch)}
        if bucket_name == "dead":
            stage_kwargs.update({"p_dead_air": 0.25, "long_pause_prob": 0.20})
        elif bucket_name == "rand":
            stage_kwargs.update({"p_dead_air": 0.15, "long_pause_prob": 0.18})
        val_stage = CurriculumStage(**stage_kwargs)

        # Keep synthesis batches small for 50–100ch clips (especially 6 WPM buckets) to fit 4GB VRAM
        bucket_bs = min(chunk_bs, 4 if val_stage.wpm_range[0] < 10.0 else 8)
        remaining = count_per_bucket
        while remaining > 0:
            cur_bs = min(bucket_bs, remaining)
            batch = generate_gpu_batch(
                stage=val_stage,
                batch_size=cur_bs,
                frontend=frontend,
                rng=rng,
                device=device,
                return_meta=True,
            )
            specs_cpu = batch["specs"].cpu()
            tok_lens_cpu = batch["token_lengths"].cpu()
            assert batch["metas"] is not None

            for i in range(cur_bs):
                t_mel = int(tok_lens_cpu[i].item()) * 2
                spec_i = specs_cpu[i, :, :, :t_mel].clone()
                text_i = batch["texts"][i]
                meta_i = dict(batch["metas"][i])
                meta_i["char_len"] = len(text_i)
                val_items.append(
                    {
                        "spec": spec_i,
                        "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                        "text": text_i,
                        "meta": meta_i,
                        "bucket": bucket_name,
                        "streaming_eval": False,
                    }
                )
            remaining -= cur_bs
            del batch, specs_cpu, tok_lens_cpu
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # --- Add 2 super-long 100-character stress tests ("long" bucket) ---
    long_specs = [
        {
            "text": generate_exact_length_text(rng, exact_len=100, text_mode="mixed", n_pauses=2),
            "pitch": 700.0,
            "wpm": 20.0,
            "snr": 12.0,
            "noise_type": "white",
            "speed_dev": True,
            "drift": False,
            "farnsworth": False,
            "seed": seed + 9001,
        },
        {
            "text": generate_exact_length_text(rng, exact_len=100, text_mode="pure_random", n_pauses=2),
            "pitch": 580.0,
            "wpm": 22.0,
            "snr": 3.0,
            "noise_type": "mixed",
            "speed_dev": True,
            "drift": True,
            "farnsworth": True,
            "seed": seed + 9002,
        },
    ]

    for cfg in long_specs:
        audio_b, lengths, clean_texts, metas = generate_morse_batch(
            texts=[cfg["text"]],
            pitches=[cfg["pitch"]],
            speeds=[cfg["wpm"]],
            noise_intensities=[cfg["snr"]],
            noise_types=[cfg["noise_type"]],
            speed_deviations=[cfg["speed_dev"]],
            drifts=[cfg["drift"]],
            farnsworth=[cfg["farnsworth"]],
            long_pause_prob=0.0,
            long_pause_sec=(1.8, 3.2),
            long_pause_token="\n",
            sample_rate=frontend.cfg.sample_rate,
            pad_sec=(0.4, 0.8),
            seed=cfg["seed"],
            device=device,
            return_meta=True,
        )
        specs_g, tok_lens_g = frontend.forward_batch(audio_b, lengths)
        t_mel = int(tok_lens_g[0].item()) * 2
        spec_i = specs_g[0, :, :, :t_mel].cpu().clone()
        text_i = clean_texts[0]
        assert metas is not None
        meta_i = dict(metas[0])
        meta_i["char_len"] = len(text_i)
        val_items.append(
            {
                "spec": spec_i,
                "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                "text": text_i,
                "meta": meta_i,
                "bucket": "long",
                "streaming_eval": True,
            }
        )

    # --- Chapter 7 ("stream" bucket): 100–500 char clips across all difficulties & text modes ---
    stream_count = max(5, int(long_samples_per_bucket))
    stream_stage = CURRICULUM_STAGES[6]
    stream_lengths = np.linspace(100, 500, num=stream_count, dtype=int).tolist()
    rng.shuffle(stream_lengths)
    stream_bs = 1

    for s_start in range(0, stream_count, stream_bs):
        sub_lens = stream_lengths[s_start : s_start + stream_bs]
        s_texts, s_pitches, s_wpms, s_snrs, s_nts, s_sdevs, s_drifts, s_fws = [], [], [], [], [], [], [], []
        for j, ch_len in enumerate(sub_lens):
            tier = (s_start + j) % 6
            src = CURRICULUM_STAGES[tier]
            s_wpms.append(float(rng.uniform(*src.wpm_range)))
            s_pitches.append(float(rng.uniform(*src.pitch_range)))
            nt = str(rng.choice(src.noise_types))
            s_nts.append(nt)
            s_snrs.append(None if nt == "none" else float(rng.uniform(*src.snr_range)))
            s_sdevs.append(bool(rng.random() < src.p_speed_dev))
            s_drifts.append(bool(rng.random() < src.p_drift))
            s_fws.append(bool(rng.random() < src.p_farnsworth))
            if tier == 1:
                t_mode = "single_lead"
            elif tier == 5 or ((s_start + j) % 2 == 1):
                t_mode = "pure_random"
            else:
                t_mode = "mixed"
            n_pauses = max(2, ch_len // 100) if tier >= 4 else max(1, ch_len // 180)
            s_texts.append(generate_exact_length_text(rng, exact_len=int(ch_len), text_mode=t_mode, n_pauses=n_pauses))

        audio_b, lengths, clean_texts, metas = generate_morse_batch(
            texts=s_texts,
            pitches=s_pitches,
            speeds=s_wpms,
            noise_intensities=s_snrs,
            noise_types=s_nts,
            speed_deviations=s_sdevs,
            drifts=s_drifts,
            farnsworth=s_fws,
            long_pause_prob=0.0,
            long_pause_sec=stream_stage.long_pause_sec,
            long_pause_token="\n",
            sample_rate=frontend.cfg.sample_rate,
            pad_sec=(0.3, 1.2),
            seed=int(rng.integers(0, 2**31 - 1)),
            device=device,
            return_meta=True,
        )
        specs_g, tok_lens_g = frontend.forward_batch(audio_b, lengths)
        specs_cpu = specs_g.cpu()
        tok_lens_cpu = tok_lens_g.cpu()
        assert metas is not None
        for i in range(len(sub_lens)):
            t_mel = int(tok_lens_cpu[i].item()) * 2
            spec_i = specs_cpu[i, :, :, :t_mel].clone()
            text_i = clean_texts[i]
            meta_i = dict(metas[i])
            meta_i["char_len"] = len(text_i)
            val_items.append(
                {
                    "spec": spec_i,
                    "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                    "text": text_i,
                    "meta": meta_i,
                    "bucket": "stream",
                    "streaming_eval": False,
                }
            )
        del audio_b, lengths, specs_g, tok_lens_g, specs_cpu, tok_lens_cpu

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return val_items


def build_long1k_validation_set(
    frontend: CausalSpectrogramFrontend,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Builds 10 deterministic 1000-character streaming evaluation clips (`long1k` bucket)
    covering all difficulty tiers and both ham/mixed & arbitrary random text.
    Evaluated ONLY during Phase 6 (the final streaming test).
    """
    rng = np.random.default_rng(seed + 10000)
    specs_1k = [
        {"mode": "mixed",       "wpm": 20.0, "pitch": 700.0,  "snr": None, "nt": "none",    "sd": False, "dr": False, "fw": False, "pauses": 4},
        {"mode": "pure_random", "wpm": 22.0, "pitch": 620.0,  "snr": 18.0, "nt": "white",   "sd": False, "dr": False, "fw": False, "pauses": 4},
        {"mode": "mixed",       "wpm": 18.0, "pitch": 880.0,  "snr": 10.0, "nt": "pink",    "sd": True,  "dr": False, "fw": False, "pauses": 5},
        {"mode": "pure_random", "wpm": 26.0, "pitch": 510.0,  "snr": 8.0,  "nt": "qsb",     "sd": True,  "dr": True,  "fw": False, "pauses": 5},
        {"mode": "mixed",       "wpm": 15.0, "pitch": 980.0,  "snr": 2.0,  "nt": "brown",   "sd": True,  "dr": True,  "fw": True,  "pauses": 5},
        {"mode": "pure_random", "wpm": 28.0, "pitch": 440.0,  "snr": -2.0, "nt": "crackle", "sd": True,  "dr": True,  "fw": False, "pauses": 6},
        {"mode": "mixed",       "wpm": 21.0, "pitch": 760.0,  "snr": 4.0,  "nt": "mixed",   "sd": True,  "dr": True,  "fw": True,  "pauses": 8},
        {"mode": "pure_random", "wpm": 32.0, "pitch": 1080.0, "snr": -4.0, "nt": "mixed",   "sd": True,  "dr": True,  "fw": False, "pauses": 8},
        {"mode": "mixed",       "wpm": 12.0, "pitch": 360.0,  "snr": -5.0, "nt": "crackle", "sd": True,  "dr": True,  "fw": True,  "pauses": 6},
        {"mode": "pure_random", "wpm": 36.0, "pitch": 1150.0, "snr": -5.0, "nt": "mixed",   "sd": True,  "dr": True,  "fw": False, "pauses": 6},
    ]

    items_1k: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(specs_1k):
        txt = generate_exact_length_text(
            rng, exact_len=1000, text_mode=cfg["mode"], n_pauses=cfg["pauses"]
        )
        audio_b, lengths, clean_texts, metas = generate_morse_batch(
            texts=[txt],
            pitches=[cfg["pitch"]],
            speeds=[cfg["wpm"]],
            noise_intensities=[cfg["snr"]],
            noise_types=[cfg["nt"]],
            speed_deviations=[cfg["sd"]],
            drifts=[cfg["dr"]],
            farnsworth=[cfg["fw"]],
            long_pause_prob=0.0,
            long_pause_sec=(1.8, 3.5),
            long_pause_token="\n",
            sample_rate=frontend.cfg.sample_rate,
            pad_sec=(0.4, 1.0),
            seed=seed + 11000 + idx,
            device=device,
            return_meta=True,
        )
        specs_g, tok_lens_g = frontend.forward_batch(audio_b, lengths)
        t_mel = int(tok_lens_g[0].item()) * 2
        spec_i = specs_g[0, :, :, :t_mel].cpu().clone()
        text_i = clean_texts[0]
        assert metas is not None
        meta_i = dict(metas[0])
        meta_i["char_len"] = len(text_i)
        items_1k.append(
            {
                "spec": spec_i,
                "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                "text": text_i,
                "meta": meta_i,
                "bucket": "long1k",
                "streaming_eval": True,
            }
        )
        del audio_b, lengths, specs_g, tok_lens_g

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return items_1k


def build_realcw_validation_set(
    frontend: CausalSpectrogramFrontend,
    samples: int = 60,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Builds a deterministic Real-World On-Air CW validation suite (`realcw` bucket)
    evaluated in Phase 8: human fists (paddle/weighted/straight/bug), SDR bandpass
    filters, AGC pumping, QRM interferers, birdies, QSB/flutter, 2-station QSOs,
    pure random anti-hallucination clips, and real-noise dead air.
    """
    rng = np.random.default_rng(seed + 20000)
    count = max(10, int(samples))
    stage = CURRICULUM_STAGES[7]
    items: List[Dict[str, Any]] = []

    gen_bs = 4
    for start in range(0, count, gen_bs):
        cur_bs = min(gen_bs, count - start)
        texts, pitches, wpms, snrs, nts, sdevs, drifts, fws = [], [], [], [], [], [], [], []
        for j in range(cur_bs):
            idx = start + j
            wpm = float(rng.uniform(*stage.wpm_range))
            pitch = float(rng.uniform(*stage.pitch_range))
            nt = str(rng.choice(stage.noise_types))
            snr = float(rng.uniform(*stage.snr_range))
            fw = bool(rng.random() < stage.p_farnsworth)
            if idx % 15 == 14:
                # ~6.7% real-SDR dead air (band noise + optional birdie/filter/AGC)
                txt = ""
            else:
                ch_len = int(rng.integers(35, 165))
                max_sec = float(stage.target_sec_range[1])
                fw_mult = 2.0 if fw else 1.0
                est_sec_per_char = (6.5 + 3.5 * fw_mult) * (1.2 / max(wpm, 1.0))
                ch_len = min(ch_len, max(25, int(max_sec / max(est_sec_per_char, 1e-3))))
                if idx % 5 == 4:
                    txt = generate_arbitrary_random_text(rng, target_chars=ch_len)
                elif idx % 5 == 3:
                    txt = generate_single_lead_text(rng, target_chars=ch_len)
                else:
                    txt = generate_real_cw_text(rng, target_chars=ch_len)
            texts.append(txt)
            pitches.append(pitch)
            wpms.append(wpm)
            snrs.append(snr)
            nts.append(nt)
            sdevs.append(True)
            drifts.append(bool(rng.random() < stage.p_drift))
            fws.append(fw)

        audio_b, lengths, clean_texts, metas = generate_morse_batch(
            texts=texts,
            pitches=pitches,
            speeds=wpms,
            noise_intensities=snrs,
            noise_types=nts,
            speed_deviations=sdevs,
            drifts=drifts,
            farnsworth=fws,
            long_pause_prob=stage.long_pause_prob,
            long_pause_sec=stage.long_pause_sec,
            long_pause_token="\n",
            sample_rate=frontend.cfg.sample_rate,
            pad_sec=stage.pad_sec,
            empty_duration_sec=stage.empty_duration_sec,
            seed=int(rng.integers(0, 2**31 - 1)),
            device=device,
            return_meta=True,
            real_cw=[True] * cur_bs,
        )
        specs_g, tok_lens_g = frontend.forward_batch(audio_b, lengths)
        specs_cpu = specs_g.cpu()
        tok_lens_cpu = tok_lens_g.cpu()
        assert metas is not None
        for i in range(cur_bs):
            t_mel = int(tok_lens_cpu[i].item()) * 2
            spec_i = specs_cpu[i, :, :, :t_mel].clone()
            text_i = clean_texts[i]
            meta_i = dict(metas[i])
            meta_i["char_len"] = len(text_i)
            items.append(
                {
                    "spec": spec_i,
                    "targets": torch.tensor(encode_text(text_i), dtype=torch.long),
                    "text": text_i,
                    "meta": meta_i,
                    "bucket": "realcw",
                    "streaming_eval": False,
                }
            )
        del audio_b, lengths, specs_g, tok_lens_g, specs_cpu, tok_lens_cpu

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return items


def _format_realcw_meta_tags(m: Dict[str, Any]) -> str:
    if not m.get("real_cw"):
        return ""
    tags: List[str] = []
    fist = m.get("fist")
    if fist and fist != "dead_air":
        tags.append(fist.replace("_key", "").replace("paddle_", "pad-"))
    if m.get("two_station"):
        tags.append("2-TX")
    if m.get("qrm"):
        tags.append("QRM")
    if m.get("birdie"):
        tags.append("birdie")
    if m.get("agc"):
        tags.append("AGC")
    bw = m.get("bw_hz", 0)
    if bw:
        tags.append(f"BW{bw}")
    return (" | " + ",".join(tags)) if tags else ""


def collate_val_items(items: List[Dict[str, Any]]) -> Dict[str, Any]:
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
# 8. Live Training Dashboard GUI (Built-in Tkinter — Zero Extra Dependencies)
# ===========================================================================
class LineChartCanvas:
    """Lightweight, high-FPS dark-mode line chart rendered directly on a Tk Canvas."""

    def __init__(
        self,
        parent: Any,
        title: str,
        y_label: str,
        y_fmt: str = "{:.2f}",
        y_bounds: Optional[Tuple[float, float]] = None,
        x_window: Optional[float] = None,
    ) -> None:
        import tkinter as tk

        self.tk = tk
        self.title = title
        self.y_label = y_label
        self.y_fmt = y_fmt
        self.y_bounds = y_bounds
        self.x_window = x_window
        self.series: Dict[str, Dict[str, Any]] = {}
        self.vlines: List[Tuple[float, str]] = []
        self.hlines: List[Tuple[float, str, str]] = []

        self.canvas = tk.Canvas(
            parent,
            bg="#111622",
            highlightthickness=1,
            highlightbackground="#242e42",
            bd=0,
        )
        self.canvas.bind("<Configure>", lambda _e: self.redraw())

    def add_series(
        self,
        key: str,
        label: str,
        color: str,
        width: float = 2.0,
        dots: bool = False,
    ) -> None:
        self.series[key] = {
            "label": label,
            "color": color,
            "width": width,
            "dots": dots,
            "x": [],
            "y": [],
        }

    def append(self, key: str, x: float, y: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        s = self.series[key]
        s["x"].append(float(x))
        s["y"].append(float(y))

    def add_vline(self, x: float, label: str) -> None:
        if not any(abs(vx - x) < 1e-6 for vx, _ in self.vlines):
            self.vlines.append((float(x), label))

    def add_hline(self, y: float, label: str, color: str = "#4ade80") -> None:
        if not any(abs(hy - y) < 1e-9 for hy, _, _ in self.hlines):
            self.hlines.append((float(y), label, color))

    def redraw(self) -> None:
        from bisect import bisect_left

        c = self.canvas
        c.delete("all")
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        if w < 80 or h < 80:
            return

        pad_l, pad_r, pad_t, pad_b = 64, 18, 36, 30
        pw = max(10, w - pad_l - pad_r)
        ph = max(10, h - pad_t - pad_b)

        c.create_text(
            pad_l, 14, text=self.title, fill="#e2e8f0",
            font=("Segoe UI", 10, "bold"), anchor="w",
        )

        # Legend
        lx = w - pad_r
        for s in reversed(list(self.series.values())):
            lbl = s["label"]
            tid = c.create_text(lx, 14, text=lbl, fill="#cbd5e1", font=("Segoe UI", 8), anchor="e")
            bbox = c.bbox(tid)
            if bbox:
                lx = bbox[0] - 5
            c.create_line(lx - 12, 14, lx, 14, fill=s["color"], width=max(2.0, s["width"]))
            lx -= 20

        c.create_rectangle(pad_l, pad_t, pad_l + pw, pad_t + ph, outline="#242e42", fill="#0d111b")

        non_empty_series = [s for s in self.series.values() if s["x"]]
        if not non_empty_series:
            c.create_text(
                pad_l + pw / 2, pad_t + ph / 2,
                text="Waiting for training metrics...",
                fill="#64748b", font=("Segoe UI", 9, "italic"),
            )
            return

        x_max = max(s["x"][-1] for s in non_empty_series)
        x_first = min(s["x"][0] for s in non_empty_series)
        x_min = max(x_first, x_max - self.x_window) if self.x_window is not None else x_first

        if x_max <= x_min:
            x_min = max(0.0, x_min - 1.0)
            x_max = x_min + 2.0

        # Slice series to the visible X window so Y autoscales only on recent values
        visible_series: List[Tuple[Dict[str, Any], List[float], List[float]]] = []
        visible_y: List[float] = []
        for s in self.series.values():
            xs, ys = s["x"], s["y"]
            if not xs:
                continue
            if self.x_window is not None:
                start_i = bisect_left(xs, x_min)
                vxs, vys = xs[start_i:], ys[start_i:]
            else:
                vxs, vys = xs, ys
            if vxs:
                visible_series.append((s, vxs, vys))
                visible_y.extend(vys)

        if not visible_y:
            return

        if self.y_bounds is not None:
            y_min, y_max = self.y_bounds
            data_hi = max(visible_y)
            if data_hi > y_max:
                y_max = data_hi * 1.05
        else:
            y_lo = min(visible_y)
            y_hi = max(visible_y)
            y_min = min(0.0, y_lo)
            y_max = y_hi
            # Keep target threshold line (e.g. 0.01) visible once loss gets close to or below it
            for hy, _, _ in self.hlines:
                if hy > 0.0 and y_hi <= hy * 2.5:
                    y_max = max(y_max, hy * 1.2)
            span = max(1e-4, y_max - y_min)
            y_max += span * 0.10
            if y_min < 0.0:
                y_min -= span * 0.05

        def to_px(xv: float, yv: float) -> Tuple[float, float]:
            px = pad_l + ((xv - x_min) / (x_max - x_min)) * pw
            py = pad_t + ph - ((yv - y_min) / max(1e-9, y_max - y_min)) * ph
            return px, max(pad_t, min(pad_t + ph, py))

        # Horizontal grid & Y ticks with adaptive decimal precision
        if self.y_bounds is None:
            if y_max < 0.05:
                y_fmt = "{:.4f}"
            elif y_max < 0.5:
                y_fmt = "{:.3f}"
            else:
                y_fmt = self.y_fmt
        else:
            y_fmt = self.y_fmt

        n_yticks = 4
        for i in range(n_yticks + 1):
            frac = i / n_yticks
            yv = y_min + frac * (y_max - y_min)
            py = pad_t + ph - frac * ph
            c.create_line(pad_l, py, pad_l + pw, py, fill="#1b2333", dash=(2, 4))
            c.create_text(
                pad_l - 8, py, text=y_fmt.format(yv),
                fill="#94a3b8", font=("Consolas", 8), anchor="e",
            )

        # Vertical grid & X ticks
        n_xticks = 5
        for i in range(n_xticks + 1):
            frac = i / n_xticks
            xv = x_min + frac * (x_max - x_min)
            px = pad_l + frac * pw
            c.create_line(px, pad_t, px, pad_t + ph, fill="#1b2333", dash=(2, 4))
            c.create_text(px, pad_t + ph + 14, text=f"{int(round(xv))}", fill="#94a3b8", font=("Consolas", 8))

        # Horizontal target lines
        for hy, hlabel, hcolor in self.hlines:
            if y_min <= hy <= y_max:
                _, py = to_px(x_min, hy)
                c.create_line(pad_l, py, pad_l + pw, py, fill=hcolor, dash=(5, 4), width=1.2)
                label_y = py + 8 if py < pad_t + 16 else py - 8
                c.create_text(
                    pad_l + pw - 4, label_y, text=hlabel, fill=hcolor,
                    font=("Consolas", 7, "bold"), anchor="e",
                )

        # Curriculum phase markers
        for vx, vlabel in self.vlines:
            if x_min <= vx <= x_max:
                px, _ = to_px(vx, y_min)
                c.create_line(px, pad_t, px, pad_t + ph, fill="#475569", dash=(4, 4))
                c.create_text(
                    px + 3, pad_t + 8, text=vlabel, fill="#94a3b8",
                    font=("Segoe UI", 7, "bold"), anchor="w",
                )

        # Data series
        for s, xs, ys in visible_series:
            step = max(1, len(xs) // 450)
            pts: List[float] = []
            for idx in range(0, len(xs), step):
                px, py = to_px(xs[idx], ys[idx])
                pts.extend((px, py))
            if (len(xs) - 1) % step != 0:
                px, py = to_px(xs[-1], ys[-1])
                pts.extend((px, py))

            if len(pts) >= 4:
                c.create_line(*pts, fill=s["color"], width=s["width"], smooth=False)

            if s["dots"] or len(pts) == 2:
                r = 3.0
                for idx in range(0, len(pts), 2):
                    px, py = pts[idx], pts[idx + 1]
                    c.create_oval(
                        px - r, py - r, px + r, py + r,
                        fill=s["color"], outline="#0d111b", width=1,
                    )

class MorseTrainingGUI:
    """Live dark-mode training monitor with charts and colorized validation diff list."""

    BG = "#0b0f19"
    PANEL = "#111622"
    CARD = "#161d2d"
    BORDER = "#242e42"
    TEXT = "#e2e8f0"
    MUTED = "#94a3b8"
    GREEN = "#4ade80"
    RED = "#f87171"
    AMBER = "#fbbf24"
    CYAN = "#38bdf8"
    PURPLE = "#c084fc"
    PINK = "#f472b6"
    ORANGE = "#fb923c"
    TEAL = "#2dd4bf"
    ROSE = "#fb7185"
    LIME = "#a3e635"
    GOLD = "#fde047"

    # [PATCHED: CHAPTER_NAV_BUTTONS_V1]
    def __init__(
        self,
        event_queue: "queue.Queue[Dict[str, Any]]",
        stop_event: threading.Event,
        command_queue: Optional["queue.Queue[Dict[str, Any]]"] = None,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.command_queue = command_queue

        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass

        self.root = tk.Tk()
        self.root.title("Morse2Text — Live Training & Validation Monitor")
        self.root.geometry("1460x900")
        self.root.minsize(1100, 700)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._style = ttk.Style()
        try:
            self._style.theme_use("clam")
        except Exception:
            pass
        self._style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor="#1e293b",
            background=self.CYAN,
            bordercolor=self.BORDER,
            lightcolor=self.CYAN,
            darkcolor=self.CYAN,
            thickness=8,
        )
        self._style.configure(
            "Dark.Vertical.TScrollbar",
            background="#243047",
            troughcolor="#0d111b",
            bordercolor="#0d111b",
            arrowcolor="#94a3b8",
        )

        self.unlimited_mode = False
        self.total_epochs: Optional[int] = None
        self.total_steps: Optional[int] = None
        self.mastery_loss = 0.01
        self.mastery_epochs = 2
        self.current_phase = 1
        self.total_phases = len(CURRICULUM_STAGES)
        self.latest_val_results: List[Dict[str, Any]] = []
        self.active_bucket = tk.StringVar(value="all")
        self.errors_only = tk.BooleanVar(value=False)
        self.bucket_buttons: Dict[str, tk.Button] = {}
        self.kpi_vars: Dict[str, tk.StringVar] = {}
        self._training_finished = False
        self._phase_switch_pending = True

        self._build_layout()
        self.root.after(50, self._poll_events)

    def _build_layout(self) -> None:
        tk = self.tk
        ttk = self.ttk

        # --- Top Header ---
        header = tk.Frame(self.root, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER)
        header.pack(fill="x", padx=12, pady=(10, 6))

        left_h = tk.Frame(header, bg=self.PANEL)
        left_h.pack(side="left", padx=14, pady=10)

        tk.Label(
            left_h, text="MORSE2TEXT LIVE TRAINER",
            bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")

        self.subtitle_var = tk.StringVar(value="Initializing GPU pipeline...")
        tk.Label(
            left_h, textvariable=self.subtitle_var,
            bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        right_h = tk.Frame(header, bg=self.PANEL)
        right_h.pack(side="right", padx=14, pady=10)

        self.prev_phase_btn = tk.Button(
            right_h, text="◀ Prev", command=lambda: self._request_phase_shift(-1),
            bg="#1e293b", fg=self.TEXT, activebackground="#334155", activeforeground="#ffffff",
            disabledforeground="#475569", relief="flat", font=("Segoe UI", 9, "bold"),
            padx=9, pady=4, cursor="arrow", state="disabled",
        )
        self.prev_phase_btn.pack(side="left", padx=(0, 4))

        self.phase_badge = tk.Label(
            right_h, text="PHASE —", bg="#1e293b", fg=self.CYAN,
            font=("Segoe UI", 9, "bold"), padx=10, pady=4,
        )
        self.phase_badge.pack(side="left", padx=(0, 4))

        self.next_phase_btn = tk.Button(
            right_h, text="Next ▶", command=lambda: self._request_phase_shift(+1),
            bg="#1e293b", fg=self.TEXT, activebackground="#334155", activeforeground="#ffffff",
            disabledforeground="#475569", relief="flat", font=("Segoe UI", 9, "bold"),
            padx=9, pady=4, cursor="arrow", state="disabled",
        )
        self.next_phase_btn.pack(side="left", padx=(0, 8))

        self.status_badge = tk.Label(
            right_h, text="STARTING", bg="#1e293b", fg=self.AMBER,
            font=("Segoe UI", 9, "bold"), padx=10, pady=4,
        )
        self.status_badge.pack(side="left", padx=(0, 10))

        self.stop_btn = tk.Button(
            right_h, text="Stop Training", command=self._request_stop,
            bg="#7f1d1d", fg="#fecaca", activebackground="#991b1b", activeforeground="#ffffff",
            relief="flat", font=("Segoe UI", 9, "bold"), padx=12, pady=4, cursor="hand2",
        )
        self.stop_btn.pack(side="left")

        # --- KPI Row ---
        kpi_row = tk.Frame(self.root, bg=self.BG)
        kpi_row.pack(fill="x", padx=12, pady=(0, 6))

        kpi_specs = [
            ("epoch", "EPOCH", "—", self.TEXT),
            ("train_loss", "TRAIN LOSS", "—", self.CYAN),
            ("val_loss", "VAL / ACTIVE MAX", "—", self.AMBER),
            ("best_cer", "BEST VAL CER", "—", self.GREEN),
            ("audio_rate", "THROUGHPUT", "— audio s/s", self.PURPLE),
            ("audio_total", "AUDIO LISTENED", "0.0 s", self.ORANGE),
            ("eta", "SCHEDULE / LR", "—", self.TEXT),
        ]
        for col, (key, title, default, color) in enumerate(kpi_specs):
            kpi_row.columnconfigure(col, weight=1)
            card = tk.Frame(kpi_row, bg=self.CARD, highlightthickness=1, highlightbackground=self.BORDER)
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
            tk.Label(card, text=title, bg=self.CARD, fg=self.MUTED, font=("Segoe UI", 8, "bold")).pack(
                anchor="w", padx=10, pady=(7, 0)
            )
            var = tk.StringVar(value=default)
            self.kpi_vars[key] = var
            tk.Label(card, textvariable=var, bg=self.CARD, fg=color, font=("Consolas", 12, "bold")).pack(
                anchor="w", padx=10, pady=(2, 7)
            )

        # Global progress bar
        prog_wrap = tk.Frame(self.root, bg=self.BG)
        prog_wrap.pack(fill="x", padx=12, pady=(0, 6))
        self.progress = ttk.Progressbar(
            prog_wrap, style="Dark.Horizontal.TProgressbar", mode="determinate", maximum=100.0
        )
        self.progress.pack(fill="x")

        # --- Main Content Split ---
        main = tk.Frame(self.root, bg=self.BG)
        main.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        main.columnconfigure(0, weight=52)
        main.columnconfigure(1, weight=48)
        main.rowconfigure(0, weight=1)

        charts_col = tk.Frame(main, bg=self.BG)
        charts_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        charts_col.rowconfigure(0, weight=1)
        charts_col.rowconfigure(1, weight=1)
        charts_col.columnconfigure(0, weight=1)

        self.loss_chart = LineChartCanvas(
            charts_col,
            title="Loss Curve (Last 1000 Steps)",
            y_label="Loss",
            y_fmt="{:.2f}",
            x_window=1000,
        )

        self.loss_chart.add_series("train", "Train", self.CYAN, width=1.8)
        #self.loss_chart.add_series("val", "Val", self.AMBER, width=2.0, dots=True)
        self.loss_chart.add_series("active_max", "Active Max", self.RED, width=2.0, dots=True)
        self.loss_chart.canvas.grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.cer_chart = LineChartCanvas(
            charts_col, title="Validation CER % (Epochs)", y_label="CER %",
            y_fmt="{:.0f}%", y_bounds=(0.0, 100.0),
        )
        self.cer_chart.add_series("overall", "All", "#f8fafc", width=2.5, dots=True)
        self.cer_chart.add_series("easy", "Easy", self.GREEN, width=1.4)
        self.cer_chart.add_series("single", "1-Ch", self.LIME, width=1.4)
        self.cer_chart.add_series("med", "Med", self.CYAN, width=1.4)
        self.cer_chart.add_series("hard", "Hard", self.AMBER, width=1.4)
        self.cer_chart.add_series("dead", "Dead", self.PURPLE, width=1.4)
        self.cer_chart.add_series("rand", "Rand", self.PINK, width=1.4)
        self.cer_chart.add_series("stream", "Stream", self.TEAL, width=1.6)
        self.cer_chart.add_series("realcw", "RealCW", self.GOLD, width=2.2)
        self.cer_chart.add_series("long", "Long100", self.ORANGE, width=1.8)
        self.cer_chart.add_series("long1k", "Long1k", self.ROSE, width=1.8)
        self.cer_chart.canvas.grid(row=1, column=0, sticky="nsew")

        # Right column: Live Validation Inspector
        val_panel = tk.Frame(main, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER)
        val_panel.grid(row=0, column=1, sticky="nsew")
        val_panel.rowconfigure(2, weight=1)
        val_panel.columnconfigure(0, weight=1)

        vh = tk.Frame(val_panel, bg=self.PANEL)
        vh.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 6))
        self.val_title_var = tk.StringVar(value="LIVE VALIDATION — Waiting for Epoch 1")
        tk.Label(
            vh, textvariable=self.val_title_var,
            bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        self.val_exact_var = tk.StringVar(value="")
        tk.Label(
            vh, textvariable=self.val_exact_var,
            bg=self.PANEL, fg=self.GREEN, font=("Consolas", 9, "bold"),
        ).pack(side="right")

        fbar = tk.Frame(val_panel, bg=self.PANEL)
        fbar.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))

        for b_key, b_lbl in [
            ("all", "All"), ("easy", "Easy"), ("single", "1-Ch"), ("med", "Med"),
            ("hard", "Hard"), ("dead", "Dead"), ("rand", "Rand"),
            ("stream", "Stream"), ("realcw", "RealCW"), ("long", "Long 100"), ("long1k", "Long 1k"),
        ]:
            btn = tk.Button(
                fbar, text=b_lbl, command=lambda k=b_key: self._set_bucket_filter(k),
                bg="#1e293b", fg=self.MUTED, activebackground="#334155", activeforeground=self.TEXT,
                relief="flat", font=("Segoe UI", 8, "bold"), padx=7, pady=3, cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 4))
            self.bucket_buttons[b_key] = btn

        tk.Checkbutton(
            fbar, text="Errors Only", variable=self.errors_only, command=self._render_validation_list,
            bg=self.PANEL, fg=self.TEXT, selectcolor="#1e293b",
            activebackground=self.PANEL, activeforeground=self.TEXT,
            font=("Segoe UI", 8), cursor="hand2",
        ).pack(side="right")

        tk.Label(fbar, text="● Right", bg=self.PANEL, fg=self.GREEN, font=("Segoe UI", 8, "bold")).pack(
            side="right", padx=(0, 6)
        )
        tk.Label(fbar, text="● Wrong", bg=self.PANEL, fg=self.RED, font=("Segoe UI", 8, "bold")).pack(
            side="right", padx=(0, 6)
        )

        self._refresh_filter_buttons()

        text_wrap = tk.Frame(val_panel, bg="#0d111b")
        text_wrap.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        text_wrap.rowconfigure(0, weight=1)
        text_wrap.columnconfigure(0, weight=1)

        self.val_text = tk.Text(
            text_wrap,
            bg="#0d111b",
            fg=self.TEXT,
            insertbackground=self.TEXT,
            relief="flat",
            wrap="word",
            font=("Consolas", 10),
            padx=10,
            pady=8,
            state="disabled",
            cursor="arrow",
        )
        vscroll = ttk.Scrollbar(
            text_wrap, orient="vertical", command=self.val_text.yview, style="Dark.Vertical.TScrollbar"
        )
        self.val_text.configure(yscrollcommand=vscroll.set)
        self.val_text.grid(row=0, column=0, sticky="nsew")
        vscroll.grid(row=0, column=1, sticky="ns")

        # Color tags
        self.val_text.tag_config("meta", foreground="#64748b", font=("Consolas", 8))
        self.val_text.tag_config("label", foreground="#94a3b8", font=("Consolas", 9, "bold"))
        self.val_text.tag_config("sep", foreground="#1e293b")
        self.val_text.tag_config("b_easy", foreground="#4ade80", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_single", foreground="#a3e635", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_med", foreground="#38bdf8", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_hard", foreground="#fbbf24", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_dead", foreground="#c084fc", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_rand", foreground="#f472b6", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_stream", foreground="#2dd4bf", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_realcw", foreground="#fde047", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_long", foreground="#fb923c", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("b_long1k", foreground="#fb7185", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("cer_good", foreground="#4ade80", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("cer_mid", foreground="#fbbf24", font=("Consolas", 8, "bold"))
        self.val_text.tag_config("cer_bad", foreground="#f87171", font=("Consolas", 8, "bold"))

        self.val_text.tag_config("ref_ok", foreground="#cbd5e1", font=("Consolas", 10))
        self.val_text.tag_config("ref_sub", foreground="#fcd34d", font=("Consolas", 10))
        self.val_text.tag_config("ref_del", foreground="#fca5a5", background="#3b1822", font=("Consolas", 10))
        self.val_text.tag_config("dead_tag", foreground="#94a3b8", font=("Consolas", 9, "italic"))

        self.val_text.tag_config("out_ok", foreground="#4ade80", font=("Consolas", 10, "bold"))
        self.val_text.tag_config(
            "out_err", foreground="#ff6b6b", background="#45141c", font=("Consolas", 10, "bold")
        )

        footer = tk.Frame(self.root, bg=self.PANEL, highlightthickness=1, highlightbackground=self.BORDER)
        footer.pack(fill="x", padx=12, pady=(0, 10))
        self.footer_var = tk.StringVar(value="Ready.")
        tk.Label(
            footer, textvariable=self.footer_var, bg=self.PANEL, fg=self.MUTED,
            font=("Consolas", 8), anchor="w",
        ).pack(fill="x", padx=10, pady=5)

    def _set_bucket_filter(self, bucket: str) -> None:
        self.active_bucket.set(bucket)
        self._refresh_filter_buttons()
        self._render_validation_list()

    def _refresh_filter_buttons(self) -> None:
        cur = self.active_bucket.get()
        for k, btn in self.bucket_buttons.items():
            if k == cur:
                btn.configure(bg=self.CYAN, fg="#0b0f19")
            else:
                btn.configure(bg="#1e293b", fg=self.MUTED)

    def _refresh_phase_buttons(self) -> None:
        can_control = (
            self.command_queue is not None
            and not self._training_finished
            and not self._phase_switch_pending
        )
        prev_ok = can_control and self.current_phase > 1
        next_ok = can_control and self.current_phase < self.total_phases
        self.prev_phase_btn.configure(
            state="normal" if prev_ok else "disabled",
            cursor="hand2" if prev_ok else "arrow",
        )
        self.next_phase_btn.configure(
            state="normal" if next_ok else "disabled",
            cursor="hand2" if next_ok else "arrow",
        )

    def _request_phase_shift(self, delta: int) -> None:
        if self.command_queue is None or self._training_finished or self._phase_switch_pending:
            return
        target = max(1, min(self.total_phases, self.current_phase + delta))
        if target == self.current_phase:
            self._refresh_phase_buttons()
            return
        self._phase_switch_pending = True
        self._refresh_phase_buttons()
        self.status_badge.configure(text="SWITCHING...", fg=self.AMBER)
        self.footer_var.set(
            f"Switching to Phase {target}/{self.total_phases} — finishing current step..."
        )
        self.command_queue.put({"type": "set_phase", "phase": target})

    def _request_stop(self) -> None:
        if self._training_finished:
            self.root.destroy()
            return
        self.stop_event.set()
        self._phase_switch_pending = True
        self._refresh_phase_buttons()
        self.status_badge.configure(text="STOPPING...", fg=self.RED)
        self.stop_btn.configure(state="disabled", text="Stopping...")
        self.footer_var.set("Stop requested — finishing current step and saving checkpoint...")

    def _on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()

    @staticmethod
    def _vis_char(ch: str) -> str:
        return "↵" if ch == "\n" else ch

    @staticmethod
    def _format_audio_total(total_sec: float) -> str:
        if total_sec < 3600.0:
            return f"{total_sec:,.1f} s"
        return f"{total_sec:,.0f} s ({total_sec / 3600.0:,.1f}h)"

    def _insert_tagged_runs(self, runs: List[Tuple[str, str]]) -> None:
        if not runs:
            return
        w = self.val_text
        cur_tag = runs[0][0]
        buf: List[str] = [runs[0][1]]
        for tag, txt in runs[1:]:
            if tag == cur_tag:
                buf.append(txt)
            else:
                w.insert("end", "".join(buf), cur_tag)
                cur_tag = tag
                buf = [txt]
        w.insert("end", "".join(buf), cur_tag)

    def _render_validation_list(self) -> None:
        w = self.val_text
        w.configure(state="normal")
        w.delete("1.0", "end")

        if not self.latest_val_results:
            w.insert("end", "Validation results will appear here after Epoch 1 completes...\n", "meta")
            w.configure(state="disabled")
            return

        filt = self.active_bucket.get()
        err_only = self.errors_only.get()
        filtered_items = [
            (idx, item)
            for idx, item in enumerate(self.latest_val_results, start=1)
            if filt == "all" or item["bucket"] == filt
        ]
        exact_count = sum(1 for _, item in filtered_items if item["cer"] == 0.0)
        self.val_exact_var.set(f"{exact_count}/{len(filtered_items)} exact")

        shown = 0
        for idx, item in filtered_items:
            bucket = item["bucket"]
            cer = item["cer"]
            loss_i = item["loss"]
            if err_only and cer == 0.0:
                continue

            shown += 1
            m = item["meta"]
            snr_str = "clean" if m["snr_db"] is None else f"{m['snr_db']:+.1f}dB"
            lp_str = f" | {m['num_long_pauses']}p" if m.get("num_long_pauses", 0) > 0 else ""
            len_str = f" | {len(item['ref'])}ch" if bucket in ("stream", "realcw", "long", "long1k") else ""
            rcw_str = _format_realcw_meta_tags(m)
            cer_tag = "cer_good" if cer == 0.0 else ("cer_mid" if cer <= 0.15 else "cer_bad")

            w.insert("end", f"#{idx:03d} ", "meta")
            w.insert("end", f"[{bucket.upper():<6}] ", f"b_{bucket}")
            w.insert(
                "end",
                f"{m['wpm_target']:4.1f} WPM │ {m['pitch_hz']:6.1f} Hz │ "
                f"{m['noise_type']:<7} ({snr_str}{lp_str}{len_str}{rcw_str}) │ Loss {loss_i:.4f} │ ",
                "meta",
            )
            w.insert("end", f"CER {cer:5.1%}\n", cer_tag)

            ref = item["ref"].strip()
            pred = item["pred"].strip()

            w.insert("end", " INP: ", "label")
            if not ref:
                w.insert("end", "<dead air / silence>", "dead_tag")
                ops: List[Tuple[str, str, str]] = [("ins", "", ch) for ch in pred]
            else:
                ops = align_strings(ref, pred)
                ref_runs: List[Tuple[str, str]] = []
                for op, r_ch, _ in ops:
                    if op == "eq":
                        ref_runs.append(("ref_ok", self._vis_char(r_ch)))
                    elif op == "sub":
                        ref_runs.append(("ref_sub", self._vis_char(r_ch)))
                    elif op == "del":
                        ref_runs.append(("ref_del", self._vis_char(r_ch)))
                self._insert_tagged_runs(ref_runs)
            w.insert("end", "\n")

            w.insert("end", " OUT: ", "label")
            if not ref and not pred:
                w.insert("end", "<silence ✓>", "out_ok")
            elif not pred:
                w.insert("end", "<empty / missed>", "out_err")
            else:
                out_runs: List[Tuple[str, str]] = []
                for op, _, h_ch in ops:
                    if op == "eq":
                        out_runs.append(("out_ok", self._vis_char(h_ch)))
                    elif op in ("sub", "ins"):
                        vis = "␣" if h_ch == " " else self._vis_char(h_ch)
                        out_runs.append(("out_err", vis))
                self._insert_tagged_runs(out_runs)
            w.insert("end", "\n")
            w.insert("end", "─" * 64 + "\n", "sep")

        if shown == 0:
            w.insert("end", "No validation samples match the current filter (all exact!).\n", "cer_good")

        w.configure(state="disabled")

    def _poll_events(self) -> None:
        needs_chart_redraw = False
        try:
            while True:
                ev = self.event_queue.get_nowait()
                etype = ev.get("type")

                if etype == "init":
                    self.unlimited_mode = bool(ev["unlimited"])
                    self.total_epochs = ev["epochs"]
                    self.total_steps = ev["total_steps"]
                    self.mastery_loss = ev["mastery_loss"]
                    self.mastery_epochs = ev["mastery_epochs"]
                    self.total_phases = int(ev.get("total_phases", len(CURRICULUM_STAGES)))
                    mode_txt = (
                        f"Unlimited (≤{self.mastery_loss:.3g} × {self.mastery_epochs} ep)"
                        if self.unlimited_mode
                        else f"Fixed {self.total_epochs} ep"
                    )
                    self.subtitle_var.set(
                        f"{ev['device']}  │  {ev['params']:,} params  │  "
                        f"{mode_txt}  │  Batch {ev['batch_size']}  │  Ckpt: {ev['checkpoint']}"
                    )
                    self.kpi_vars["epoch"].set("0 / ∞" if self.unlimited_mode else f"0 / {self.total_epochs}")
                    self.kpi_vars["audio_total"].set(self._format_audio_total(ev.get("total_audio_sec", 0.0)))
                    self.status_badge.configure(text="TRAINING", fg=self.GREEN)
                    if self.unlimited_mode:
                        self.loss_chart.add_hline(self.mastery_loss, f"target ≤ {self.mastery_loss:g}", self.GREEN)
                    self.footer_var.set("Validation suite ready (incl. 100–500ch stream & 100ch long tests) — starting training...")

                elif etype == "stage":
                    p_idx = ev["phase_idx"]
                    self.current_phase = p_idx
                    self._phase_switch_pending = False
                    self.status_badge.configure(text="TRAINING", fg=self.GREEN)
                    if self.unlimited_mode:
                        self.phase_badge.configure(
                            text=f"PHASE {p_idx}/{self.total_phases} • 0/{self.mastery_epochs} ✓",
                            fg=self.CYAN,
                        )
                    else:
                        self.phase_badge.configure(
                            text=f"PHASE {p_idx}/{self.total_phases}",
                            fg=self.CYAN,
                        )
                    self._refresh_phase_buttons()
                    self.footer_var.set(f"Curriculum -> {ev['name']}")
                    if ev["epoch"] > 1:
                        self.cer_chart.add_vline(ev["epoch"], f"P{p_idx}")
                        self.loss_chart.add_vline(ev["global_step"], f"P{p_idx}")
                        needs_chart_redraw = True

                elif etype == "phase_sync":
                    self.current_phase = int(ev["phase_idx"])
                    self._phase_switch_pending = False
                    self.status_badge.configure(text="TRAINING", fg=self.GREEN)
                    self._refresh_phase_buttons()

                elif etype == "step":
                    ep = ev["epoch"]
                    gstep = ev["global_step"]
                    self.kpi_vars["epoch"].set(f"{ep} / ∞" if self.unlimited_mode else f"{ep} / {self.total_epochs}")
                    self.kpi_vars["train_loss"].set(f"{ev['loss']:.4f}" if ev["loss"] < 0.1 else f"{ev['loss']:.3f}")
                    self.kpi_vars["audio_rate"].set(f"{ev['audio_rate']:,.0f} s/s")
                    self.kpi_vars["audio_total"].set(self._format_audio_total(ev["total_audio_sec"]))
                    if self.unlimited_mode:
                        self.kpi_vars["eta"].set(f"P{self.current_phase}/{self.total_phases} │ {ev['lr']:.1e}")
                    else:
                        self.kpi_vars["eta"].set(f"{ev['eta_min']:.1f}m │ {ev['lr']:.1e}")
                        self.progress["value"] = min(100.0, 100.0 * gstep / max(1, self.total_steps or 1))
                    self.loss_chart.append("train", gstep, ev["loss"])
                    needs_chart_redraw = True

                elif etype == "validating":
                    self.status_badge.configure(text="VALIDATING", fg=self.CYAN)

                elif etype == "val":
                    ep = ev["epoch"]
                    self.status_badge.configure(text="TRAINING", fg=self.GREEN)
                    act_max = ev["active_max_loss"]
                    self.kpi_vars["val_loss"].set(f"{ev['loss']:.3f} / {act_max:.4f}")
                    self.kpi_vars["best_cer"].set(f"{ev['best_cer']:.2%}")

                    if self.unlimited_mode:
                        streak = ev["mastery_streak"]
                        p_idx = ev["phase_idx"]
                        self.phase_badge.configure(
                            text=f"PHASE {p_idx}/{self.total_phases} • {streak}/{self.mastery_epochs} ✓",
                            fg=self.GREEN if streak > 0 else self.CYAN,
                        )
                        prog_pct = ((p_idx - 1) + (streak / max(1, self.mastery_epochs))) / float(self.total_phases) * 100.0
                        self.progress["value"] = min(100.0, prog_pct)

                    #self.loss_chart.append("val", ev["global_step"], ev["loss"])
                    self.loss_chart.append("active_max", ev["global_step"], act_max)

                    self.cer_chart.append("overall", ep, ev["cer"] * 100.0)
                    for bk in ALL_VAL_BUCKETS:
                        v_cer = ev["bucket_cer"][bk]
                        if math.isfinite(v_cer):
                            self.cer_chart.append(bk, ep, v_cer * 100.0)
                    needs_chart_redraw = True

                    self.latest_val_results = ev["results"]
                    b_cer = ev["bucket_cer"]
                    b_loss = ev["bucket_loss"]
                    active_bks = ev.get("active_buckets", ())
                    is_final = bool(ev.get("is_final_challenge", False))
                    if is_final:
                        rcw_str = f", RealCW {b_cer['realcw']:.1%}" if math.isfinite(b_cer["realcw"]) else ""
                        l1k_str = f", Long1k {b_cer['long1k']:.1%}" if math.isfinite(b_cer["long1k"]) else ""
                        st_str = f", Stream {b_cer['stream']:.1%}" if math.isfinite(b_cer["stream"]) else ""
                        l100_str = f", Long100 {b_cer['long']:.1%}" if math.isfinite(b_cer["long"]) else ""
                        self.val_title_var.set(
                            f"LIVE VALIDATION — Epoch {ep:02d} [REAL-WORLD CW] (CER {ev['cer']:.2%}{rcw_str}{st_str}{l100_str}{l1k_str})"
                        )
                    else:
                        act_tag = ", ".join(b.upper() for b in active_bks) if active_bks else "ACTIVE"
                        self.val_title_var.set(
                            f"LIVE VALIDATION — Epoch {ep:02d} [Chapter: {act_tag}] (CER {ev['cer']:.2%}, Loss {ev['loss']:.4f})"
                        )
                    self._render_validation_list()

                    star = " ★ Best" if ev["improved"] else ""
                    short_labels = [
                        ("easy", "E"), ("single", "1C"), ("med", "M"), ("hard", "H"),
                        ("dead", "D"), ("rand", "R"), ("stream", "S"), ("realcw", "RCW"), ("long", "L100"), ("long1k", "L1k"),
                    ]
                    loss_parts = [
                        f"{lbl} {b_loss[k]:.4f}"
                        for k, lbl in short_labels
                        if math.isfinite(b_loss.get(k, float("nan")))
                    ]
                    loss_str = " | ".join(loss_parts) if loss_parts else f"{ev['loss']:.4f}"
                    self.footer_var.set(
                        f"Ep {ep:02d} ({ev['ep_dt']:.1f}s) │ Loss [{loss_str}] │ ActiveMax {act_max:.4f}{star}"
                    )

                elif etype == "done":
                    self._training_finished = True
                    self._refresh_phase_buttons()
                    stopped = ev.get("stopped", False)
                    mastered = ev.get("mastered", False)
                    if "total_audio_sec" in ev:
                        self.kpi_vars["audio_total"].set(self._format_audio_total(ev["total_audio_sec"]))
                    if mastered:
                        self.progress["value"] = 100.0
                        self.status_badge.configure(text="MASTERED ✓", fg=self.GREEN)
                    else:
                        self.status_badge.configure(
                            text="STOPPED" if stopped else "COMPLETE",
                            fg=self.AMBER if stopped else self.GREEN,
                        )
                    self.stop_btn.configure(
                        state="normal", text="Close Window", bg="#1e293b", fg=self.TEXT
                    )
                    reason = f"mastered all {self.total_phases} phases" if mastered else ("stopped" if stopped else "complete")
                    self.footer_var.set(
                        f"Training {reason} in {ev['total_min']:.2f} min — Best Val CER: {ev['best_cer']:.2%}"
                    )

                elif etype == "error":
                    self._training_finished = True
                    self._refresh_phase_buttons()
                    self.status_badge.configure(text="ERROR", fg=self.RED)
                    self.stop_btn.configure(state="normal", text="Close Window")
                    self.footer_var.set(f"Error: {ev['message']}")
        except queue.Empty:
            pass

        if needs_chart_redraw:
            self.loss_chart.redraw()
            self.cer_chart.redraw()

        self.root.after(50, self._poll_events)

    def run(self) -> None:
        self.root.mainloop()


# ===========================================================================
# 9. Training & Validation Loop
# ===========================================================================
@torch.no_grad()
def evaluate_validation(
    model: StreamingMorseTransformer,
    val_items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Evaluates all validation samples, computing exact per-sample and per-bucket
    loss + CER. Length-sorts regular clips before batching to minimize padding
    overhead, and uses streaming O(1)-memory chunked inference for super-long clips.
    """
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    regular_items = [it for it in val_items if (not it.get("streaming_eval", False)) and it["bucket"] != "stream"]
    stream_items = [it for it in val_items if (not it.get("streaming_eval", False)) and it["bucket"] == "stream"]
    long_items = [it for it in val_items if it.get("streaming_eval", False)]

    bucket_cers: Dict[str, List[float]] = {b: [] for b in ALL_VAL_BUCKETS}
    bucket_losses: Dict[str, List[float]] = {b: [] for b in ALL_VAL_BUCKETS}
    all_cers: List[float] = []
    all_losses: List[float] = []
    examples: Dict[str, Tuple[str, str, float, float, Dict[str, Any]]] = {}
    results: List[Dict[str, Any]] = []

    def record_sample(item: Dict[str, Any], pred: str, loss_val: float) -> None:
        ref = item["text"]
        cer = compute_cer(ref, pred)
        bucket = item["bucket"]
        all_cers.append(cer)
        all_losses.append(loss_val)
        bucket_cers[bucket].append(cer)
        bucket_losses[bucket].append(loss_val)
        results.append(
            {
                "bucket": bucket,
                "ref": ref,
                "pred": pred,
                "cer": cer,
                "loss": loss_val,
                "meta": item["meta"],
            }
        )
        if bucket not in examples:
            examples[bucket] = (ref, pred, cer, loss_val, item["meta"])
        elif bucket in ("dead", "rand") and ("\n" not in examples[bucket][0]) and ("\n" in ref):
            examples[bucket] = (ref, pred, cer, loss_val, item["meta"])

    def eval_batched_group(
        group_items: List[Dict[str, Any]], max_bs: int, max_tokens: int = 8192
    ) -> None:
        if not group_items:
            return
        indexed = sorted(
            enumerate(group_items),
            key=lambda pair: pair[1]["spec"].size(-1),
        )
        decoded: List[Optional[Tuple[Dict[str, Any], str, float]]] = [None] * len(group_items)
        pos = 0
        n_items = len(indexed)
        while pos < n_items:
            end = pos + 1
            while end < n_items and (end - pos) < max_bs:
                cand_max_tok = max(1, indexed[end][1]["spec"].size(-1) // 2)
                if (end - pos + 1) * cand_max_tok > max_tokens:
                    break
                end += 1
            chunk_pairs = indexed[pos:end]
            pos = end
            slice_items = [it for _, it in chunk_pairs]
            batch = collate_val_items(slice_items)
            specs = batch["specs"].to(device, non_blocking=use_amp)
            tok_lens = batch["token_lengths"].to(device, non_blocking=use_amp)
            targets = batch["targets"].to(device, non_blocking=use_amp)
            tgt_lens = batch["target_lengths"].to(device, non_blocking=use_amp)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(specs, valid_lengths=tok_lens)
            sample_losses = compute_per_sample_losses(logits, tok_lens, targets, tgt_lens).cpu().tolist()
            pred_ids_batch = logits.argmax(dim=-1).to(torch.uint8).cpu().tolist()

            for i, (orig_idx, item) in enumerate(chunk_pairs):
                pred = greedy_ctc_decode_ids(pred_ids_batch[i], valid_len=int(batch["token_lengths"][i]))
                decoded[orig_idx] = (item, pred, float(sample_losses[i]))

        for entry in decoded:
            assert entry is not None
            record_sample(*entry)

    # Length-sorted token-budgeted evaluation for 50–100ch regular clips and 100–500ch stream clips
    eval_batched_group(regular_items, max_bs=max(1, min(batch_size, 32)), max_tokens=8192)
    eval_batched_group(stream_items, max_bs=max(1, min(batch_size, 4)), max_tokens=8192)

    # Vectorized O(T) sliding-window evaluation for super-long 100/1000-char clips
    for item in long_items:
        spec = item["spec"].unsqueeze(0).to(device, non_blocking=use_amp)  # (1, 1, F, T_mel)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(spec)  # uses exact left_chunks=16 window mask in 1 GPU pass
        tok_len = torch.tensor([logits.size(1)], dtype=torch.long, device=device)
        targets = item["targets"].to(device, non_blocking=use_amp)
        tgt_len = torch.tensor([targets.numel()], dtype=torch.long, device=device)
        loss_val = float(compute_per_sample_losses(logits, tok_len, targets, tgt_len)[0].item())
        pred_ids = logits[0].argmax(dim=-1).to(torch.uint8).cpu().tolist()
        pred = greedy_ctc_decode_ids(pred_ids, valid_len=int(logits.size(1)))
        record_sample(item, pred, loss_val)

    bucket_cer_mean = {
        b: (float(np.mean(bucket_cers[b])) if bucket_cers[b] else float("nan"))
        for b in ALL_VAL_BUCKETS
    }
    bucket_loss_mean = {
        b: (float(np.mean(bucket_losses[b])) if bucket_losses[b] else float("nan"))
        for b in ALL_VAL_BUCKETS
    }

    return {
        "loss": float(np.mean(all_losses)) if all_losses else float("inf"),
        "cer": float(np.mean(all_cers)) if all_cers else 1.0,
        "bucket_cer": bucket_cer_mean,
        "bucket_loss": bucket_loss_mean,
        "examples": examples,
        "results": results,
    }


def save_checkpoint(
    path: str,
    model: StreamingMorseTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: torch.amp.GradScaler,
    model_cfg: ModelConfig,
    fe_cfg: FrontendConfig,
    epoch: int,
    best_cer: float,
    best_val_loss: float,
    sched_steps: int,
    current_phase: int,
    mastery_streak: int,
    unlimited: bool,
    total_audio_samples: int = 0,
) -> None:
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(),
            "model_cfg": asdict(model_cfg),
            "frontend_cfg": asdict(fe_cfg),
            "vocab": VOCAB,
            "epoch": epoch,
            "best_cer": best_cer,
            "best_val_loss": best_val_loss,
            "sched_steps": sched_steps,
            "current_phase": current_phase,
            "num_phases": len(CURRICULUM_STAGES),
            "mastery_streak": mastery_streak,
            "unlimited": unlimited,
            "total_audio_samples": int(total_audio_samples),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def run_training(
    args: argparse.Namespace,
    logger: logging.Logger,
    event_queue: Optional["queue.Queue[Dict[str, Any]]"] = None,
    stop_event: Optional[threading.Event] = None,
    command_queue: Optional["queue.Queue[Dict[str, Any]]"] = None,
) -> None:
    def emit(payload: Dict[str, Any]) -> None:
        if event_queue is not None:
            event_queue.put(payload)

    def should_stop() -> bool:
        return stop_event is not None and stop_event.is_set()

    def poll_phase_command() -> Optional[int]:
        if command_queue is None:
            return None
        requested: Optional[int] = None
        while True:
            try:
                cmd = command_queue.get_nowait()
            except queue.Empty:
                break
            if cmd.get("type") == "set_phase":
                requested = int(cmd["phase"])
        return requested

    try:
        device = resolve_device(args.device)
        use_amp = device.type == "cuda"
        if use_amp:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        use_bf16 = use_amp and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_scaler = use_amp and not use_bf16
        unlimited_mode = args.epochs is None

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
        try:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=1e-2, fused=(device.type == "cuda")
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

        total_steps: Optional[int] = None if unlimited_mode else (args.epochs * args.steps_per_epoch)
        warmup_steps = min(300, max(50, args.steps_per_epoch // 2))

        onecycle_sched: Optional[torch.optim.lr_scheduler.OneCycleLR] = None
        plateau_sched: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None

        if unlimited_mode:
            plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=4,
                threshold=1e-3,
                min_lr=1e-5,
            )
            # Start warmup at 5% of peak LR
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * 0.05
        else:
            assert total_steps is not None
            onecycle_sched = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=args.lr,
                total_steps=total_steps,
                pct_start=0.08,
                anneal_strategy="cos",
            )

        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

        total_phases = len(CURRICULUM_STAGES)
        start_epoch = 1
        best_cer = float("inf")
        best_val_loss = float("inf")
        sched_steps = 0
        current_phase = 1 if args.curriculum else total_phases
        mastery_streak = 0
        total_audio_samples = 0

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
            if ckpt.get("scheduler_state") is not None and bool(ckpt.get("unlimited", False)) == unlimited_mode:
                if unlimited_mode and plateau_sched is not None:
                    plateau_sched.load_state_dict(ckpt["scheduler_state"])
                elif not unlimited_mode and onecycle_sched is not None:
                    onecycle_sched.load_state_dict(ckpt["scheduler_state"])
            if "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_cer = float(ckpt.get("best_cer", float("inf")))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            sched_steps = int(ckpt.get("sched_steps", (start_epoch - 1) * args.steps_per_epoch))
            total_audio_samples = int(ckpt.get("total_audio_samples", 0))
            if unlimited_mode:
                current_phase = int(ckpt.get("current_phase", 1 if args.curriculum else total_phases))
                mastery_streak = int(ckpt.get("mastery_streak", 0))
                ckpt_num_phases = int(ckpt.get("num_phases", 6))
                if args.start_phase is not None:
                    new_phase = max(1, min(total_phases, int(args.start_phase)))
                    best_cer = float("inf")
                    best_val_loss = float("inf")
                    current_phase = new_phase
                    mastery_streak = 0
                    if plateau_sched is not None:
                        plateau_sched.num_bad_epochs = 0
                        plateau_sched.best = float("inf")
                    rebound_lr = max(optimizer.param_groups[0]["lr"], args.lr * 0.5)
                    for pg in optimizer.param_groups:
                        pg["lr"] = rebound_lr
                    logger.info(
                        f"Overriding resumed curriculum phase -> Phase {current_phase}/{total_phases} "
                        f"(streak reset to 0, LR={rebound_lr:.2e})."
                    )
                elif ckpt_num_phases == 6 and current_phase >= 2:
                    old_p = current_phase
                    current_phase = min(total_phases, current_phase + 1)
                    mastery_streak = 0
                    best_cer = float("inf")
                    best_val_loss = float("inf")
                    logger.info(
                        f"Migrated legacy 6-phase checkpoint: shifted Phase {old_p} -> "
                        f"Phase {current_phase}/{total_phases} (pass --start-phase 2 to drill Phase 2 directly)."
                    )
                elif ckpt_num_phases == 7:
                    logger.info(
                        f"Loaded 7-phase checkpoint at Phase {current_phase}/{total_phases} "
                        f"(Phase {total_phases} Final Challenge appended at end)."
                    )
            logger.info(
                f"Resumed checkpoint '{args.checkpoint}' from epoch {start_epoch - 1} "
                f"(phase {current_phase}/{total_phases}, streak {mastery_streak}/{args.mastery_epochs}, "
                f"best CER: {best_cer:.2%}, best val loss: {best_val_loss:.4f}, "
                f"audio listened: {total_audio_samples / fe_cfg.sample_rate:,.1f}s)"
            )
        elif args.start_phase is not None and unlimited_mode:
            current_phase = max(1, min(total_phases, int(args.start_phase)))

        n_params = sum(p.numel() for p in model.parameters())
        chunk_ms = model_cfg.chunk_size * 2 * fe_cfg.hop_ms
        ctx_sec = (model_cfg.chunk_size * model_cfg.left_chunks * 2 * fe_cfg.hop_ms) / 1000.0

        schedule_desc = (
            f"UNLIMITED epochs x {args.steps_per_epoch} steps (batch={args.batch_size}) — "
            f"advance/stop when active chapters val loss <= {args.mastery_loss:g} for {args.mastery_epochs} consecutive epochs"
            if unlimited_mode
            else f"{args.epochs} epochs x {args.steps_per_epoch} steps (batch={args.batch_size}, total={total_steps:,} steps)"
        )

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
                ("Schedule", schedule_desc),
                ("Curriculum", f"ON ({total_phases}-phase mastery ramp)" if (args.curriculum and unlimited_mode) else (f"ON ({total_phases}-phase fixed ramp)" if args.curriculum else f"OFF (Phase {total_phases} from Epoch 1)")),
                ("Checkpoint Path", args.checkpoint),
            ],
        )

        n_reg_chapters = sum(1 for b in CHAPTER_BUCKETS if b not in ("stream", "realcw"))
        total_val_regular = args.val_samples * n_reg_chapters
        logger.info(
            f"Building fixed validation suite ({args.val_samples} samples/bucket × {n_reg_chapters} chapters "
            f"[{args.val_min_chars}–{args.val_max_chars}ch] = {total_val_regular} clips + "
            f"{args.val_long_samples} stream 100–500ch clips + 2× 100ch clips; "
            f"{args.val_realcw_samples}× RealCW + 10× 1000ch evals enabled in Phase {total_phases})..."
        )
        t_val_build = time.perf_counter()
        val_items = build_fixed_validation_set(
            frontend,
            samples_per_bucket=args.val_samples,
            long_samples_per_bucket=args.val_long_samples,
            device=device,
            seed=2026,
            gen_batch_size=min(args.batch_size, 32),
            char_len_range=(args.val_min_chars, args.val_max_chars),
        )
        long1k_val_items: Optional[List[Dict[str, Any]]] = None
        realcw_val_items: Optional[List[Dict[str, Any]]] = None
        logger.info(f"Validation suite ready ({len(val_items)} clips) in {time.perf_counter() - t_val_build:.2f}s.")

        emit(
            {
                "type": "init",
                "device": f"{str(device).upper()} (AMP {'ON' if use_amp else 'OFF'})",
                "params": n_params,
                "vocab_size": len(VOCAB),
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "total_steps": total_steps,
                "unlimited": unlimited_mode,
                "total_phases": total_phases,
                "mastery_loss": args.mastery_loss,
                "mastery_epochs": args.mastery_epochs,
                "checkpoint": args.checkpoint,
                "total_audio_sec": total_audio_samples / float(fe_cfg.sample_rate),
            }
        )

        prev_stage_name: Optional[str] = None
        global_step = (start_epoch - 1) * args.steps_per_epoch
        train_start_time = time.perf_counter()
        stopped_early = False
        mastered_all = False
        epoch = start_epoch - 1
        train_model = model
        if getattr(args, "compile", False) and device.type == "cuda":
            try:
                torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
                torch._dynamo.config.recompile_limit = max(64, getattr(torch._dynamo.config, "recompile_limit", 16))
                # Keep the CNN stem eager. Applying this here instead of as a decorator
                # avoids importing torch._dynamo (~0.9 s) just to decode.
                CausalCNNStem.forward = torch.compiler.disable(CausalCNNStem.forward)
                train_model = torch.compile(model, dynamic=True)
                logger.info("torch.compile(dynamic=True, recompile_limit=64) enabled for training forward/backward (CNN stem eager).")
            except Exception as exc:
                logger.warning(f"torch.compile unavailable ({exc}); continuing in eager mode.")
                train_model = model

        batch_gen = BucketedBatchGenerator(pool_batches=16)
        manual_phase_override: Optional[int] = None

        def apply_manual_phase_switch(target_phase: int) -> bool:
            nonlocal current_phase, mastery_streak, best_cer, best_val_loss, manual_phase_override
            new_phase = max(1, min(total_phases, int(target_phase)))
            if new_phase == current_phase:
                return False
            old_phase = current_phase
            current_phase = new_phase
            if not unlimited_mode:
                manual_phase_override = new_phase
            mastery_streak = 0
            best_cer = float("inf")
            best_val_loss = float("inf")
            if plateau_sched is not None:
                plateau_sched.num_bad_epochs = 0
                plateau_sched.best = float("inf")
            rebound_lr = max(optimizer.param_groups[0]["lr"], args.lr * 0.5)
            for pg in optimizer.param_groups:
                pg["lr"] = rebound_lr
            direction = "NEXT" if new_phase > old_phase else "PREV"
            logger.info(
                f"  >> MANUAL CHAPTER SWITCH ({direction}): Phase {old_phase}/{total_phases} -> "
                f"Phase {current_phase}/{total_phases} (streak reset to 0, LR={rebound_lr:.2e})"
            )
            return True

        while True:
            epoch += 1
            if not unlimited_mode and epoch > args.epochs:
                epoch -= 1
                break
            if should_stop():
                stopped_early = True
                epoch -= 1
                break

            req_phase = poll_phase_command()
            if req_phase is not None:
                if not apply_manual_phase_switch(req_phase):
                    emit({"type": "phase_sync", "phase_idx": current_phase})

            if unlimited_mode:
                phase_idx = current_phase
                stage = CURRICULUM_STAGES[phase_idx - 1]
            elif manual_phase_override is not None:
                phase_idx = manual_phase_override
                stage = CURRICULUM_STAGES[phase_idx - 1]
                current_phase = phase_idx
            else:
                assert args.epochs is not None
                phase_idx, stage = get_stage_for_epoch(epoch, args.epochs, use_curriculum=args.curriculum)
                current_phase = phase_idx

            if stage.max_batch_size is not None:
                phase_cap = args.phase6_batch_size if phase_idx == 7 else stage.max_batch_size
                eff_batch_size = min(args.batch_size, phase_cap)
            else:
                eff_batch_size = args.batch_size

            if phase_idx == total_phases and realcw_val_items is None:
                logger.info(
                    f"Building {args.val_realcw_samples}× Real-World On-Air CW validation clips "
                    f"for Phase {total_phases}/{total_phases}..."
                )
                t_rcw = time.perf_counter()
                realcw_val_items = build_realcw_validation_set(
                    frontend, samples=args.val_realcw_samples, device=device, seed=2026
                )
                logger.info(f"Real-World CW validation suite ready ({len(realcw_val_items)} clips) in {time.perf_counter() - t_rcw:.2f}s.")

            if phase_idx == total_phases and long1k_val_items is None:
                logger.info(f"Building 10× 1000-character streaming evaluation suite for Phase {total_phases}/{total_phases}...")
                t_1k = time.perf_counter()
                long1k_val_items = build_long1k_validation_set(frontend, device=device, seed=2026)
                logger.info(f"10× 1000-char streaming eval suite ready in {time.perf_counter() - t_1k:.2f}s.")

            if stage.name != prev_stage_name:
                log_banner(logger, f"CURRICULUM -> {stage.name}")
                active_list = list(ALL_VAL_BUCKETS) if phase_idx == total_phases else [CHAPTER_BUCKETS[phase_idx - 1]]
                active_names = ", ".join(active_list)
                text_mode_desc = (
                    "Real-World CW QSOs / Contests / Ragchew + Random + Single-Lead"
                    if stage.text_mode == "real_cw"
                    else (
                        "Leading 1-char + space with frequent single-char words"
                        if stage.text_mode == "single_lead"
                        else (
                            "100% Arbitrary Random (0% ham bias)"
                            if stage.text_mode == "pure_random"
                            else (
                                "Mixed Ham + Single-Lead + Arbitrary Random across all 6 difficulty tiers"
                                if stage.text_mode == "both"
                                else "Mixed (random groups + callsigns + ham words)"
                            )
                        )
                    )
                )
                seq_len_desc = (
                    f"{stage.char_len_range[0]}–{stage.char_len_range[1]} chars/clip (batch={eff_batch_size})"
                    if stage.char_len_range is not None
                    else f"{stage.target_sec_range[0]:.1f}–{stage.target_sec_range[1]:.1f} s/clip (batch={eff_batch_size})"
                )
                log_kv_table(
                    logger,
                    [
                        ("Text Mode", text_mode_desc),
                        ("Sequence Length", seq_len_desc),
                        ("WPM Range", f"{stage.wpm_range[0]:.0f} – {stage.wpm_range[1]:.0f} WPM"),
                        ("Pitch Range", f"{stage.pitch_range[0]:.0f} – {stage.pitch_range[1]:.0f} Hz"),
                        ("SNR Range", f"{stage.snr_range[0]:+.1f} to {stage.snr_range[1]:+.1f} dB"),
                        ("Noise Types", ", ".join(stage.noise_types)),
                        ("Speed Dev / Drift / FW", f"{stage.p_speed_dev:.0%} / {stage.p_drift:.0%} / {stage.p_farnsworth:.0%}"),
                        ("Real-World CW Sim", f"{stage.p_real_cw:.0%} (human fists, SDR bandpass, AGC, QRM, birdies, 2-TX QSOs)"),
                        (
                            "Long Pauses / Dead Air",
                            f"Pause prob {stage.long_pause_prob:.0%} ({stage.long_pause_sec[0]:.1f}–{stage.long_pause_sec[1]:.1f}s -> '\\n') | "
                            f"Pad {stage.pad_sec[0]:.2f}–{stage.pad_sec[1]:.2f}s | Pure dead air {stage.p_dead_air:.0%}",
                        ),
                        (
                            "Mastery Gate",
                            f"Val loss <= {args.mastery_loss:g} for {args.mastery_epochs} consecutive epochs on [{active_names}]"
                            if unlimited_mode
                            else f"Fixed epoch schedule ({args.epochs} epochs)",
                        ),
                    ],
                )
                prev_stage_name = stage.name
                emit(
                    {
                        "type": "stage",
                        "phase_idx": phase_idx,
                        "name": stage.name,
                        "epoch": epoch,
                        "global_step": global_step,
                    }
                )

            epoch_rng = np.random.default_rng(epoch * 100_000 + args.seed)
            model.train()
            epoch_t0 = time.perf_counter()
            window_t0 = epoch_t0
            window_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            window_grad_t = torch.zeros((), dtype=torch.float32, device=device)
            window_finite_t = torch.zeros((), dtype=torch.int64, device=device)
            window_audio_samples_t = torch.zeros((), dtype=torch.int64, device=device)
            zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
            window_skipped = 0
            window_steps = 0

            batch_gen.reset()
            prefetcher = PrefetchBatchLoader(
                batch_gen=batch_gen,
                stage=stage,
                batch_size=eff_batch_size,
                frontend=frontend,
                rng=epoch_rng,
                device=device,
                num_steps=args.steps_per_epoch,
            )

            phase_switched_mid_epoch = False
            for step_in_epoch in prefetcher.iter_steps():
                if should_stop():
                    stopped_early = True
                    prefetcher.close()
                    break

                req_phase = poll_phase_command()
                if req_phase is not None:
                    if apply_manual_phase_switch(req_phase):
                        phase_switched_mid_epoch = True
                        prefetcher.close()
                        break
                    else:
                        emit({"type": "phase_sync", "phase_idx": current_phase})

                batch = prefetcher.next_batch()

                specs = batch["specs"]
                tok_lens = batch["token_lengths"]
                targets = batch["targets"]
                tgt_lens = batch["target_lengths"]
                n_empty = batch["n_empty"]

                optimizer.zero_grad(set_to_none=True)
                logits = loss = None
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = train_model(specs, valid_lengths=tok_lens)
                        loss = compute_ctc_and_dead_air_loss(
                            logits, tok_lens, targets, tgt_lens, ctc_loss_fn, n_empty=n_empty
                        )
                    scaler.scale(loss).backward()
                except torch.cuda.OutOfMemoryError:
                    logits = loss = None
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = train_model(specs, valid_lengths=tok_lens, force_ckpt=True)
                        loss = compute_ctc_and_dead_air_loss(
                            logits, tok_lens, targets, tgt_lens, ctc_loss_fn, n_empty=n_empty
                        )
                    scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm_t = torch.as_tensor(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0),
                    device=device,
                    dtype=torch.float32,
                )

                scale_before = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()

                step_skipped = use_scaler and (scaler.get_scale() < scale_before)
                if not step_skipped:
                    sched_steps += 1
                    if unlimited_mode:
                        # Smooth linear warmup on initial steps; ReduceLROnPlateau runs per epoch
                        if sched_steps <= warmup_steps:
                            warm_lr = args.lr * (0.05 + 0.95 * (sched_steps / warmup_steps))
                            for pg in optimizer.param_groups:
                                pg["lr"] = warm_lr
                    elif onecycle_sched is not None and total_steps is not None and sched_steps <= total_steps:
                        onecycle_sched.step()
                else:
                    window_skipped += 1

                global_step += 1
                window_loss_t.add_(loss.detach().float())
                is_fin = torch.isfinite(grad_norm_t)
                window_grad_t.add_(torch.where(is_fin, grad_norm_t, zero_f32))
                window_finite_t.add_(is_fin.to(torch.int64))
                window_audio_samples_t.add_(batch["audio_samples_t"])
                window_steps += 1

                if step_in_epoch % args.log_every == 0 or step_in_epoch == args.steps_per_epoch:
                    dt = max(1e-6, time.perf_counter() - window_t0)
                    avg_loss = float(window_loss_t.item()) / window_steps
                    n_fin = int(window_finite_t.item())
                    avg_grad = (float(window_grad_t.item()) / n_fin) if n_fin > 0 else float("nan")
                    win_samples = int(window_audio_samples_t.item())
                    total_audio_samples += win_samples
                    audio_rate = (win_samples / float(fe_cfg.sample_rate)) / dt
                    lr_now = optimizer.param_groups[0]["lr"]
                    elapsed = time.perf_counter() - train_start_time
                    skip_note = f" │ Skipped {window_skipped}" if window_skipped > 0 else ""

                    if unlimited_mode:
                        ep_str = f"Epoch {epoch:03d}/∞ (P{phase_idx}/{total_phases})"
                        eta_str = f"Elap {elapsed/60:4.1f}m"
                        eta_min = elapsed / 60.0
                    else:
                        assert args.epochs is not None and total_steps is not None
                        eta_sec = (elapsed / max(1, global_step)) * max(0, total_steps - global_step)
                        ep_str = f"Epoch {epoch:02d}/{args.epochs:02d}"
                        eta_str = f"ETA {eta_sec/60:4.1f}m"
                        eta_min = eta_sec / 60.0

                    logger.info(
                        f"{ep_str} │ "
                        f"Step {step_in_epoch:04d}/{args.steps_per_epoch:04d} │ "
                        f"Loss {avg_loss:6.4f} │ "
                        f"Grad {avg_grad:5.2f} │ "
                        f"LR {lr_now:.2e} │ "
                        f"Audio {audio_rate:7.1f} s/s │ "
                        f"{eta_str}{skip_note}"
                    )
                    emit(
                        {
                            "type": "step",
                            "epoch": epoch,
                            "step": step_in_epoch,
                            "global_step": global_step,
                            "loss": avg_loss,
                            "grad": avg_grad,
                            "lr": lr_now,
                            "audio_rate": audio_rate,
                            "total_audio_sec": total_audio_samples / float(fe_cfg.sample_rate),
                            "eta_min": eta_min,
                        }
                    )
                    window_t0 = time.perf_counter()
                    window_loss_t.zero_()
                    window_grad_t.zero_()
                    window_finite_t.zero_()
                    window_audio_samples_t.zero_()
                    window_skipped = 0
                    window_steps = 0

            if stopped_early:
                total_audio_samples += int(window_audio_samples_t.item())
                save_checkpoint(
                    args.checkpoint, model, optimizer, plateau_sched if unlimited_mode else onecycle_sched, scaler,
                    model_cfg, fe_cfg, epoch, best_cer, best_val_loss, sched_steps,
                    current_phase, mastery_streak, unlimited_mode, total_audio_samples,
                )
                logger.info(f"Training stopped early — saved checkpoint -> '{args.checkpoint}'")
                break

            if phase_switched_mid_epoch:
                total_audio_samples += int(window_audio_samples_t.item())
                epoch -= 1
                save_checkpoint(
                    args.checkpoint, model, optimizer, plateau_sched if unlimited_mode else onecycle_sched, scaler,
                    model_cfg, fe_cfg, epoch, best_cer, best_val_loss, sched_steps,
                    current_phase, mastery_streak, unlimited_mode, total_audio_samples,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            # --- End-of-epoch validation ---
            # Chapters 1–7 evaluate ONLY the active chapter; Final Challenge (Phase 8) runs the full validation suite.
            emit({"type": "validating", "epoch": epoch})
            val_t0 = time.perf_counter()
            is_final_challenge = (phase_idx == total_phases)
            if is_final_challenge:
                active_buckets: Tuple[str, ...] = ALL_VAL_BUCKETS
                eval_items = list(val_items)
                if realcw_val_items is not None:
                    eval_items.extend(realcw_val_items)
                if long1k_val_items is not None:
                    eval_items.extend(long1k_val_items)
            else:
                active_buckets = (CHAPTER_BUCKETS[phase_idx - 1],)
                eval_items = [it for it in val_items if it["bucket"] in active_buckets]

            metrics = evaluate_validation(model, eval_items, device, batch_size=args.batch_size)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_dt = time.perf_counter() - val_t0
            ep_dt = time.perf_counter() - epoch_t0

            b_cer = metrics["bucket_cer"]
            b_loss = metrics["bucket_loss"]

            active_losses = {b: b_loss[b] for b in active_buckets}
            active_max_loss = max(active_losses.values())
            chapter_gate_passed = all(math.isfinite(v) and v <= args.mastery_loss for v in active_losses.values())

            if unlimited_mode:
                if chapter_gate_passed:
                    mastery_streak += 1
                else:
                    mastery_streak = 0

                if plateau_sched is not None and sched_steps >= warmup_steps:
                    plateau_sched.step(active_max_loss)

            val_scope_lbl = "REAL-CW + FULL VAL" if is_final_challenge else f"Active Val [{active_buckets[0]}]"
            logger.info("─" * 80)
            logger.info(
                f"EPOCH {epoch:03d} SUMMARY ({ep_dt:.1f}s train, {val_dt:.1f}s val) │ "
                f"{val_scope_lbl} │ Val Loss: {metrics['loss']:.4f} │ CER: {metrics['cer']:.2%}"
            )
            display_buckets = [
                ("easy", "Easy"), ("single", "Single"), ("med", "Med"), ("hard", "Hard"),
                ("dead", "Dead"), ("rand", "Rand"), ("stream", "Stream"), ("realcw", "RealCW"), ("long", "Long100"), ("long1k", "Long1k"),
            ]
            cer_parts = [f"{lbl} {b_cer[k]:.2%}" for k, lbl in display_buckets if math.isfinite(b_cer[k])]
            loss_parts = [f"{lbl} {b_loss[k]:.4f}" for k, lbl in display_buckets if math.isfinite(b_loss[k])]
            logger.info(f"  CER  [{' | '.join(cer_parts)}]")
            logger.info(f"  LOSS [{' | '.join(loss_parts)}]")

            if unlimited_mode:
                gate_state = "PASS ✓" if chapter_gate_passed else "WAIT"
                logger.info(
                    f"  MASTERY P{phase_idx}/{total_phases} [{', '.join(active_buckets)}] │ "
                    f"Max Active Loss: {active_max_loss:.4f} (target <= {args.mastery_loss:g}) │ "
                    f"Streak: {mastery_streak}/{args.mastery_epochs} ({gate_state})"
                )

            for bucket_key in ALL_VAL_BUCKETS:
                if bucket_key in metrics["examples"]:
                    ref, pred, cer, loss_i, m = metrics["examples"][bucket_key]
                    snr_str = "clean" if m["snr_db"] is None else f"{m['snr_db']:+.1f}dB"
                    lp_str = f" | {m['num_long_pauses']}p" if m.get("num_long_pauses", 0) > 0 else ""
                    len_str = f" | {len(ref)}ch" if bucket_key in ("stream", "realcw", "long", "long1k") else ""
                    rcw_str = _format_realcw_meta_tags(m)
                    logger.info(
                        f"  [{bucket_key.upper():<6}] {m['wpm_target']:4.1f} WPM | {m['pitch_hz']:6.1f} Hz | "
                        f"{m['noise_type']:<7} ({snr_str}{lp_str}{len_str}{rcw_str}) | Loss={loss_i:.4f} | CER={cer:.1%}"
                    )
                    ref_inline = format_inline_text(ref)
                    pred_inline = format_inline_text(pred)
                    if len(ref_inline) > 160:
                        ref_inline = ref_inline[:160] + f" ... ({len(ref)}ch)"
                    if len(pred_inline) > 160:
                        pred_inline = pred_inline[:160] + f" ... ({len(pred)}ch)"
                    logger.info(f"           TGT: {ref_inline}")
                    logger.info(f"           PRD: {pred_inline}")

            improved = (metrics["cer"] < best_cer - 1e-6) or (
                abs(metrics["cer"] - best_cer) <= 1e-6 and metrics["loss"] < best_val_loss
            )
            if improved:
                best_cer = metrics["cer"]
                best_val_loss = metrics["loss"]
                logger.info(
                    f"  ★ New best validation metrics "
                    f"(CER: {best_cer:.2%}, Val Loss: {best_val_loss:.4f})"
                )

            emit(
                {
                    "type": "val",
                    "epoch": epoch,
                    "global_step": global_step,
                    "ep_dt": ep_dt,
                    "loss": metrics["loss"],
                    "active_max_loss": active_max_loss,
                    "cer": metrics["cer"],
                    "best_cer": best_cer,
                    "bucket_cer": b_cer,
                    "bucket_loss": b_loss,
                    "active_buckets": active_buckets,
                    "is_final_challenge": is_final_challenge,
                    "phase_idx": phase_idx,
                    "mastery_streak": mastery_streak,
                    "improved": improved,
                    "results": metrics["results"],
                }
            )

            # Check curriculum advancement / final mastery completion in unlimited mode
            if unlimited_mode and mastery_streak >= args.mastery_epochs:
                if current_phase < len(CURRICULUM_STAGES):
                    next_phase = current_phase + 1
                    extra_msg = (
                        " Entering Phase 8: REAL-WORLD ON-AIR CW (RealCW + full validation suite)!"
                        if next_phase == total_phases
                        else f" Advancing to Phase {next_phase}/{total_phases}..."
                    )
                    logger.info(
                        f"  ★★ PHASE {current_phase}/{total_phases} MASTERED "
                        f"(active chapter <= {args.mastery_loss:g} for {args.mastery_epochs} epochs)!{extra_msg}"
                    )
                    current_phase = next_phase
                    mastery_streak = 0
                    # Reset best-checkpoint trackers for the new phase's validation scope
                    best_cer = float("inf")
                    best_val_loss = float("inf")
                    # Reset plateau patience & gently rebound LR if decayed low so new phase learns fast
                    if plateau_sched is not None:
                        plateau_sched.num_bad_epochs = 0
                        plateau_sched.best = float("inf")
                    rebound_lr = max(optimizer.param_groups[0]["lr"], args.lr * 0.5)
                    for pg in optimizer.param_groups:
                        pg["lr"] = rebound_lr
                else:
                    mastered_all = True
                    logger.info(
                        f"  ★★★ FINAL CHALLENGE PASSED — ALL {total_phases} PHASES MASTERED "
                        f"(every validation test <= {args.mastery_loss:g} for {args.mastery_epochs} consecutive epochs)!"
                    )

            req_phase = poll_phase_command()
            if req_phase is not None:
                if apply_manual_phase_switch(req_phase):
                    mastered_all = False
                else:
                    emit({"type": "phase_sync", "phase_idx": current_phase})

            save_checkpoint(
                args.checkpoint, model, optimizer, plateau_sched if unlimited_mode else onecycle_sched, scaler,
                model_cfg, fe_cfg, epoch, best_cer, best_val_loss, sched_steps,
                current_phase, mastery_streak, unlimited_mode, total_audio_samples,
            )
            logger.info("─" * 80)

            if mastered_all:
                break

        total_min = (time.perf_counter() - train_start_time) / 60.0
        status_word = "MASTERED" if mastered_all else ("STOPPED" if stopped_early else "COMPLETE")
        log_banner(
            logger,
            f"TRAINING {status_word} at Epoch {epoch} ({total_min:.2f} min) — Best Val CER: {best_cer:.2%}",
        )
        emit(
            {
                "type": "done",
                "stopped": stopped_early,
                "mastered": mastered_all,
                "total_min": total_min,
                "best_cer": best_cer,
                "total_audio_sec": total_audio_samples / float(fe_cfg.sample_rate),
            }
        )
    except Exception as exc:
        logger.exception("Training failed with an exception:")
        emit({"type": "error", "message": str(exc)})
        if event_queue is None:
            raise


def run_training_with_gui(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Launches Tkinter dashboard on main thread and runs GPU training on a worker thread."""
    ev_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    cmd_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    stop_event = threading.Event()

    gui = MorseTrainingGUI(ev_queue, stop_event, command_queue=cmd_queue)
    worker = threading.Thread(
        target=run_training,
        args=(args, logger, ev_queue, stop_event, cmd_queue),
        daemon=True,
    )
    worker.start()
    gui.run()
    stop_event.set()
    worker.join(timeout=5.0)


# ===========================================================================
# 10. Arbitrary-Length WAV Reader, Resampler & Streaming Decoder
# ===========================================================================
def load_wav_mono_float32(wav_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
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


def detect_cw_stations(
    audio: np.ndarray,
    sr: int,
    f_min: float = 150.0,
    f_max: float = 3600.0,
    min_sep_hz: float = 80.0,
    max_peaks: int = 8,
) -> List[Tuple[float, float]]:
    """Scans a WAV recording for strong CW carrier peaks (returns [(freq_hz, db_above_floor), ...])."""
    n_fft = 1024 if sr >= 12000 else 512
    hop = n_fft // 4
    if len(audio) < n_fft:
        return []
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    valid_f = (freqs >= f_min) & (freqs <= min(f_max, sr * 0.48))
    f_sub = freqs[valid_f]
    if len(f_sub) == 0:
        return []

    n_frames = (len(audio) - n_fft) // hop + 1
    step_frames = max(1, int(10.0 * sr / hop))
    peak_spec = np.zeros(len(f_sub), dtype=np.float32)
    for s0 in range(0, n_frames, step_frames):
        s1 = min(n_frames, s0 + step_frames)
        idx = np.arange(s0, s1) * hop
        frames = np.stack([audio[i : i + n_fft] * win for i in idx], axis=0)
        mag = np.abs(np.fft.rfft(frames, axis=1))[:, valid_f]
        peak_spec = np.maximum(peak_spec, np.percentile(mag, 98, axis=0))

    floor = float(np.median(peak_spec)) + 1e-8
    order = np.argsort(peak_spec)[::-1]
    peaks: List[Tuple[float, float]] = []
    for i in order:
        f_hz = float(f_sub[i])
        db = float(20.0 * np.log10(float(peak_spec[i]) / floor))
        if all(abs(f_hz - pf) >= min_sep_hz for pf, _ in peaks):
            peaks.append((f_hz, db))
        if len(peaks) >= max_peaks:
            break
    return peaks


def tune_and_shift_audio(
    audio: np.ndarray,
    sr: int,
    tune_hz: float,
    target_pitch: float = 700.0,
    bw_hz: float = 250.0,
) -> np.ndarray:
    """
    SSB-shifts a CW station at `tune_hz` cleanly to `target_pitch` (default 700 Hz,
    dead-center of the model's 250–1250 Hz window) using 50%-overlapped analytic FFT.
    When `bw_hz > 0`, isolates the station with a smooth raised-cosine CW filter and
    backfills the stopband inside [240, 1260] Hz with matched-level white noise so
    the frontend's median/std normalization sees a uniform noise floor matching training.
    """
    n = len(audio)
    if n == 0:
        return audio

    block = 1 << 17  # 131,072 samples (~10.9s at 12 kHz)
    if n <= block:
        block = 1 << max(10, (n - 1).bit_length())
    hop = block // 2
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(block, dtype=np.float64) / block)
    freqs = np.fft.rfftfreq(block, d=1.0 / sr)
    n_rfft = len(freqs)
    delta_f = float(target_pitch) - float(tune_hz)

    def smooth_bandpass(f: np.ndarray, lo: float, hi: float, trans: float = 40.0) -> np.ndarray:
        m = np.zeros_like(f)
        m[(f >= lo) & (f <= hi)] = 1.0
        if trans > 0.0:
            up = (f >= lo - trans) & (f < lo)
            m[up] = 0.5 * (1.0 - np.cos(np.pi * (f[up] - (lo - trans)) / trans))
            dn = (f > hi) & (f <= hi + trans)
            m[dn] = 0.5 * (1.0 + np.cos(np.pi * (f[dn] - hi) / trans))
        return m

    if bw_hz > 0.0:
        half_bw = max(40.0, float(bw_hz) * 0.5)
        trans = min(40.0, half_bw * 0.4)
        mask_in = smooth_bandpass(
            freqs,
            max(20.0, float(tune_hz) - half_bw),
            min(sr * 0.49, float(tune_hz) + half_bw),
            trans=trans,
        )
    else:
        f_lo_in = max(20.0, float(tune_hz) - (float(target_pitch) - 240.0))
        f_hi_in = min(sr * 0.49, float(tune_hz) + (1260.0 - float(target_pitch)))
        mask_in = smooth_bandpass(freqs, f_lo_in, f_hi_in, trans=30.0)

    pad_left = hop
    padded = np.pad(audio.astype(np.float64), (pad_left, block), mode="constant")
    out = np.zeros_like(padded)
    t_blk = np.arange(block, dtype=np.float64) / float(sr)
    noise_densities: List[float] = []

    for start in range(0, n + pad_left, hop):
        seg = padded[start : start + block]
        if len(seg) < block:
            seg = np.pad(seg, (0, block - len(seg)))
        rspec = np.fft.rfft(seg * win)
        if bw_hz > 0.0:
            in_pb = mask_in > 0.5
            if np.any(in_pb):
                noise_densities.append(float(np.percentile(np.abs(rspec[in_pb]), 35)))
        rspec_filt = rspec * mask_in

        full_spec = np.zeros(block, dtype=np.complex128)
        full_spec[1 : n_rfft - 1] = 2.0 * rspec_filt[1 : n_rfft - 1]
        full_spec[0] = rspec_filt[0]
        if block % 2 == 0:
            full_spec[n_rfft - 1] = rspec_filt[n_rfft - 1]

        analytic = np.fft.ifft(full_spec)
        t_abs = (start / float(sr)) + t_blk
        shifted = np.real(analytic * np.exp(1j * 2.0 * np.pi * delta_f * t_abs))
        out[start : start + block] += shifted

    result = out[pad_left : pad_left + n]

    if bw_hz > 0.0 and noise_densities:
        # 35th percentile of Rayleigh(s) is s * sqrt(-2*ln(0.65)) = 0.9282 * s
        med_p35 = float(np.median(noise_densities))
        w_energy = float(np.sum(win ** 2))
        sigma_noise = med_p35 / max(1e-8, 0.9282 * np.sqrt(w_energy / 2.0))
        if sigma_noise > 1e-7:
            rng = np.random.default_rng(12345)
            half_bw = max(40.0, float(bw_hz) * 0.5)
            trans = min(40.0, half_bw * 0.4)
            wide_m = smooth_bandpass(freqs, 240.0, 1260.0, trans=30.0)
            narrow_m = smooth_bandpass(freqs, float(target_pitch) - half_bw, float(target_pitch) + half_bw, trans=trans)
            fill_m = np.clip(wide_m - narrow_m, 0.0, 1.0)
            noise_out = np.zeros_like(padded)
            for start in range(0, n + pad_left, hop):
                w_noise = rng.standard_normal(block) * sigma_noise * win
                nspec = np.fft.rfft(w_noise) * fill_m
                noise_out[start : start + block] += np.fft.irfft(nspec, n=block)
            result = result + noise_out[pad_left : pad_left + n]

    return result.astype(np.float32)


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
    detected_peaks: List[Tuple[float, float]] = []
    tune_hz = args.tune_hz
    if args.auto_tune and tune_hz is None:
        detected_peaks = detect_cw_stations(audio, wav_info["orig_sr"])
        if detected_peaks:
            tune_hz = detected_peaks[0][0]

    tune_note = "off (raw passband 250–1250 Hz)"
    if tune_hz is not None:
        bw_desc = f"CW filter {args.bw_hz:.0f} Hz" if args.bw_hz > 0 else "wide 1000 Hz shift"
        audio = tune_and_shift_audio(
            audio,
            sr=wav_info["orig_sr"],
            tune_hz=float(tune_hz),
            target_pitch=float(args.target_pitch),
            bw_hz=float(args.bw_hz),
        )
        tune_note = f"{tune_hz:.1f} Hz -> {args.target_pitch:.1f} Hz ({bw_desc})"

    resampled_note = "no"
    if wav_info["orig_sr"] != fe_cfg.sample_rate:
        audio = resample_audio_fft(audio, wav_info["orig_sr"], fe_cfg.sample_rate)
        resampled_note = f"yes ({wav_info['orig_sr']} Hz -> {fe_cfg.sample_rate} Hz)"
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    peak = float(np.percentile(np.abs(audio), 99.5)) if len(audio) > 0 else 0.0
    if peak > 1e-6:
        audio = np.clip(audio * (0.85 / peak), -1.0, 1.0).astype(np.float32)

    if args.save_tuned:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(args.save_tuned, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fe_cfg.sample_rate)
            wf.writeframes(pcm.tobytes())

    chunk_mel = model_cfg.chunk_size * 2
    chunk_samples = chunk_mel * fe_cfg.hop_length
    overlap_samples = fe_cfg.n_fft - fe_cfg.hop_length
    chunk_audio_ms = chunk_mel * fe_cfg.hop_ms

    log_banner(logger, "STREAMING MORSE WAV DECODER")
    kv_rows: List[Tuple[str, Any]] = [
        ("Input WAV", args.decode_wav),
        ("WAV Format", f"{wav_info['channels']}ch | {wav_info['bit_depth']}-bit PCM | {wav_info['orig_sr']} Hz | {wav_info['duration_sec']:.2f}s"),
        ("CW Tuner", tune_note),
        ("Resampled", f"{resampled_note} (loaded in {load_ms:.1f} ms)"),
        ("Checkpoint", f"{args.checkpoint} (epoch {ckpt.get('epoch', '?')}, vocab {len(ckpt_vocab)}, val CER {ckpt.get('best_cer', float('nan')):.2%})"),
        ("Device", f"{device} | Chunk={chunk_mel} frames ({chunk_audio_ms:.0f} ms audio/step)"),
    ]
    if detected_peaks:
        top_str = ", ".join(f"{f:.0f}Hz ({db:+.0f}dB)" for f, db in detected_peaks[:5])
        kv_rows.append(("Detected Peaks", top_str))
    if args.save_tuned:
        kv_rows.append(("Saved Tuned WAV", args.save_tuned))
    log_kv_table(logger, kv_rows)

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
    logger.info("─" * 80)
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
# 11. Live multichannel decoder
# ===========================================================================
@dataclass
class LiveChannel:
    carrier: Carrier
    tracker: KeyingTracker
    state: StreamingState
    decoder: StreamingCTCDecoder
    pending: np.ndarray
    idle: float = 0.0
    drift_hz: float = 2.5
    observations: int = 0
    confirmed: bool = False
    held: Optional[str] = ""  # Text not shown yet. None once the row is released.

    def matches(self, carrier, carriers):
        # A stable station suddenly changing pitch or level is more likely
        # to be a different sender taking a turn on a nearby frequency.
        jump = abs(self.carrier.contrast_db - carrier.contrast_db) > 10
        tolerance = 9 if jump else min(22, max(9, 8 + 5 * self.drift_hz))
        # Don't merge a pair resolved within the usual drift tolerance.
        spacing = min((abs(c.hz - carrier.hz) for c in carriers if c is not carrier),
                      default=math.inf)
        return abs(self.carrier.hz - carrier.hz) <= min(spacing / 2, tolerance)

    def retune(self, carrier):
        self.drift_hz = max(self.drift_hz * 0.65, abs(self.carrier.hz - carrier.hz))
        self.carrier = carrier
        self.idle = 0

    def release(self, text):
        """Hold back a new row until it has more than the letters E, I and T.

        Static and key clicks look like single dots and dashes. Real text soon
        contains another letter, and then everything held so far is shown.
        """
        if self.held is None:
            return text
        self.held += text
        if not self.held.strip("EIT \n"):
            return ""
        text, self.held = self.held, None
        return text

    def confirm(self):
        # A single weak burst appears twice in overlapping windows. Keep
        # its initial audio but wait for a third sighting and a Morse clock
        # before creating a visible row. Strong stations open immediately.
        self.observations += 1
        self.confirmed = self.carrier.contrast_db >= 14 or (
            self.observations >= 3 and self.tracker.wpm is not None
        )


@dataclass
class LiveTranscript:
    hz: int
    wpm: Optional[int]
    contrast_db: int
    text: str


class LiveDecoder:
    """Share model weights, but keep timing, audio, attention and CTC state per station."""

    def __init__(self, checkpoint, device, settings=None):
        self.settings = settings or LiveSettings()
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.cfg = FrontendConfig(**ckpt["frontend_cfg"])
        model_cfg = ModelConfig(**ckpt["model_cfg"])
        self.model = StreamingMorseTransformer(**asdict(model_cfg))
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(device).eval()
        self.device = device
        self.frontend = CausalSpectrogramFrontend(self.cfg).to(device)
        self.vocabulary = dict(enumerate(ckpt.get("vocab", VOCAB)))
        self.stride = 2 * model_cfg.chunk_size * self.cfg.hop_length
        self.window = self.stride + self.cfg.n_fft - self.cfg.hop_length

    def transcribe(self, audio: np.ndarray) -> List[LiveTranscript]:
        """Replay mono audio at the receiver sample rate and summarize each station."""
        def blocks(rate):
            size = rate // 10
            for i in range(0, len(audio), size):
                yield audio[i:i + size]

        events = queue.SimpleQueue()
        self.decode(blocks, events)
        frequencies, speeds, contrasts, transcripts = {}, {}, {}, {}
        while not events.empty():
            kind, value = events.get()
            if kind == "frequency":
                key, hz = value
                frequencies.setdefault(key, []).append(hz)
            elif kind == "signal":
                key, wpm, db = value
                contrasts.setdefault(key, []).append(db)
                if wpm:
                    speeds.setdefault(key, []).append(wpm)
            elif kind == "text":
                key, delta = value
                transcripts.setdefault(key, []).append(delta)
        results = []
        for key, parts in transcripts.items():
            text = "".join(parts).strip()
            if text:
                results.append(LiveTranscript(
                    round(np.median(frequencies[key])),
                    round(np.median(speeds[key])) if key in speeds else None,
                    round(np.median(contrasts[key])), text,
                ))
        return results

    def _infer(self, channel, audio, flush=False):
        channel.pending = np.concatenate((channel.pending, audio))
        if flush:
            # Give CTC time to finish the last character, including a slow dash.
            channel.pending = np.pad(channel.pending, (0, self.window + self.stride))
        text = []
        while len(channel.pending) >= self.window:
            chunk = torch.from_numpy(channel.pending[:self.window]).to(self.device)
            spec = self.frontend(chunk).unsqueeze(0)
            logits, channel.state = self.model.forward_chunk(spec, channel.state)
            text.append(channel.decoder.decode_chunk(logits.cpu()))
            channel.decoder.emitted.clear()
            channel.pending = channel.pending[self.stride:]
        return "".join(text)

    @torch.inference_mode()
    def decode(self, blocks, events):
        """Read arbitrary-sized audio blocks and emit live updates keyed by station ID."""
        rate = self.cfg.sample_rate
        pitch = round((self.cfg.bin_low + self.cfg.bin_high - 1) * rate / (2 * self.cfg.n_fft))
        # One block of lookahead to estimate speed before emitting the first
        # character. Model chunks are independent of these receiver blocks.
        tick = round(rate * 0.002)
        count = 192 * tick
        margin = 32 * tick
        channels = {}
        next_id = 0

        def process(samples, allow_new=True):
            nonlocal next_id
            carriers = find_carriers(samples, rate)
            squelch = self.settings.squelch_db
            seen = set()
            arrivals = []
            for carrier in carriers:
                # Leave a little hysteresis once a channel is established.
                if carrier.contrast_db < squelch - 2:
                    continue
                key = min(channels, key=lambda k: abs(channels[k].carrier.hz - carrier.hz), default=None)
                if key is not None and channels[key].matches(carrier, carriers):
                    if key in seen:
                        continue
                    channels[key].retune(carrier)
                    seen.add(key)
                elif allow_new and carrier.can_open(carriers, squelch):
                    arrivals.append(carrier)

            # Keep active channels. When all slots are occupied, finish the
            # oldest silent channels early so a new caller doesn't lose its start.
            arrivals = arrivals[:MAX_CHANNELS - len(seen)]
            idle = sorted((k for k in channels if k not in seen), key=lambda k: -channels[k].idle)
            retire = idle[:max(0, len(channels) + len(arrivals) - MAX_CHANNELS)]
            for carrier in arrivals:
                next_id += 1
                key = next_id
                channels[key] = LiveChannel(
                    carrier, KeyingTracker(rate, pitch), self.model.init_state(),
                    StreamingCTCDecoder(self.vocabulary), np.zeros(rate // 6, dtype=np.float32),
                )
                seen.add(key)

            pair_masks = {}
            for key, channel in list(channels.items()):
                if key not in seen:
                    channel.idle += count / rate
                expired = channel.idle >= 3 or key in retire
                neighbors = [other.carrier for k, other in channels.items() if k != key and k in seen]
                if channel.idle > 0.5 or (key not in seen and not channel.tracker.paired and any(
                        abs(c.hz - channel.carrier.hz) < PEAK_SPACING_HZ for c in neighbors)):
                    audio = np.zeros(count, dtype=np.float32)
                else:
                    audio = channel.tracker.process(samples, margin, count, channel.carrier,
                                                    neighbors, key in seen, pair_masks)
                if not channel.confirmed:
                    if key in seen:
                        channel.confirm()
                    if not channel.confirmed:
                        # Bound the pre-roll even for persistent weak tones.
                        if expired or channel.idle > 0.5 or channel.observations >= 6:
                            del channels[key]
                        else:
                            channel.pending = np.concatenate((channel.pending, audio))
                        continue
                if key in seen:
                    events.put(("frequency", (key, round(channel.carrier.hz))))
                    events.put(("signal", (key, channel.tracker.wpm, channel.carrier.contrast_db)))
                delta = channel.release(self._infer(channel, audio, flush=expired))
                if delta:
                    events.put(("text", (key, delta)))
                if expired:
                    del channels[key]
                    events.put(("inactive", key))

        pending = np.zeros(margin, dtype=np.float32)
        processed = False
        for block in blocks(rate):
            if not len(block):
                continue
            events.put(("level", float(np.max(np.abs(block)))))
            pending = np.concatenate((pending, block))
            while len(pending) >= margin + 2 * count:
                process(pending[:margin + 2 * count])
                processed = True
                pending = pending[count:]
        while len(pending) > margin:
            # A final partial block was already analyzed as lookahead.
            # Zero padding it again can create spurious peaks in short noise bursts.
            allow_new = len(pending) > margin + count or not processed
            process(np.pad(pending, (0, margin + 2 * count - len(pending))), allow_new)
            processed = True
            pending = pending[count:]
        for key, channel in channels.items():
            if not channel.confirmed:
                continue
            delta = channel.release(self._infer(channel, np.empty(0, dtype=np.float32), flush=True))
            if delta:
                events.put(("text", (key, delta)))


def decode_multichannel_wav(args, logger):
    """Replay a receiver recording through precisely the microphone decoder."""
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    decoder = LiveDecoder(args.checkpoint, device, LiveSettings(args.squelch_db))
    audio, info = load_wav_mono_float32(args.decode_wav)
    audio = resample_audio_fft(audio, info["orig_sr"], decoder.cfg.sample_rate)

    results = decoder.transcribe(audio)
    if not results:
        logger.info("No Morse text decoded.")
    for row in results:
        logger.info("%4d Hz  %3s WPM  %2d dB   %s", row.hz, row.wpm or "–", row.contrast_db,
                    tidy_spacing(row.text))


# ===========================================================================
# 12. Equivalence Verification & CPU Latency Self-Test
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
# 13. CLI Entrypoint
# ===========================================================================
def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Streaming Morse Code Transformer — GPU On-the-Fly Trainer, Live GUI & Streaming WAV Decoder"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Train on GPU/CPU using batched GPU morse_gen synthesis.")
    mode.add_argument("--decode-wav", type=str, metavar="PATH", help="Decode any length WAV file via streaming inference.")
    mode.add_argument("--live", action="store_true", help="Open the live microphone decoder GUI.")
    p.add_argument("--multichannel", action="store_true",
                   help="Use the live frequency and speed tracker with --decode-wav.")
    p.add_argument("--squelch-db", type=int, default=9, metavar="DB",
                   help="Minimum spectral contrast to open a live or multichannel row (8–40 dB, default 9).")
    mode.add_argument("--verify", action="store_true", help="Run offline-vs-online parity test and CPU latency check.")
    p.add_argument("--val-samples", type=int, default=100, help="Fixed validation samples PER difficulty chapter (5 chapters × N; default: 100).")
    p.add_argument("--val-min-chars", type=int, default=50, help="Minimum characters per validation clip for Easy/Med/Hard/Dead/Rand buckets (default: 50).")
    p.add_argument("--val-max-chars", type=int, default=100, help="Maximum characters per validation clip for Easy/Med/Hard/Dead/Rand buckets (default: 100).")
    p.add_argument("--val-long-samples", type=int, default=25, help="Fixed 100–500 char validation samples for Chapter 7 'stream' bucket (default: 25).")
    p.add_argument("--val-realcw-samples", type=int, default=60, help="Fixed Real-World On-Air CW validation samples for Phase 8 'realcw' bucket (default: 60).")
    p.add_argument("--phase6-batch-size", type=int, default=4, help="Max batch size during final streaming phase / Phase 7 (100–500 char clips; default: 4).")

    p.add_argument(
        "--gui",
        action="store_true",
        help="Launch live dark-mode training GUI with loss/CER graphs and colorized validation output list.",
    )

    # Checkpoint & device
    p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file path.")
    p.add_argument("--resume", action="store_true", help="Resume training from --checkpoint if it exists.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")

    # Training hyperparameters
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Fixed number of epochs. Omit for unlimited mastery mode (advance/stop when active curriculum val loss <= --mastery-loss for --mastery-epochs epochs).",
    )
    p.add_argument("--mastery-loss", type=float, default=0.01, help="Val loss threshold per active curriculum chapter in unlimited mode (default: 0.01).")
    p.add_argument("--mastery-epochs", type=int, default=2, help="Consecutive epochs <= --mastery-loss required to advance/finish (default: 2).")
    p.add_argument("--steps-per-epoch", type=int, default=400, help="Gradient steps per epoch.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    p.add_argument("--lr", type=float, default=2e-3, help="Peak learning rate.")
    p.add_argument("--num-workers", type=int, default=0, help="Unused (synthesis runs directly on GPU); kept for CLI compatibility.")
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false", help="Disable 8-phase curriculum (start directly on Phase 8 Real-World On-Air CW).")
    p.set_defaults(curriculum=True)
    p.add_argument("--start-phase", type=int, default=None, help="Override starting/resumed curriculum phase (1–8; 8 = Real-World On-Air CW + full validation).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")

    # Architecture options
    p.add_argument("--d-model", type=int, default=128, help="Transformer hidden size.")
    p.add_argument("--n-heads", type=int, default=4, help="Attention heads.")
    p.add_argument("--n-layers", type=int, default=4, help="Transformer layers.")
    p.add_argument("--chunk-size", type=int, default=16, help="Tokens per streaming chunk (16 = 384 ms).")
    p.add_argument("--left-chunks", type=int, default=16, help="Past chunks retained in KV cache.")
    p.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) for training steps.")

    # Real-world SDR CW tuner options (used with --decode-wav)
    p.add_argument("--tune-hz", type=float, default=None, help="Shift a CW station at this frequency (Hz) to --target-pitch before decoding.")
    p.add_argument("--auto-tune", action="store_true", help="Auto-detect the strongest CW carrier peak in the WAV and shift it to --target-pitch.")
    p.add_argument("--target-pitch", type=float, default=700.0, help="Target pitch (Hz) after CW tuning (default: 700 Hz, center of 250–1250 Hz window).")
    p.add_argument("--bw-hz", type=float, default=250.0, help="CW filter bandwidth (Hz) around --tune-hz (0 = wide 1000 Hz shift; default: 250 Hz).")
    p.add_argument("--save-tuned", type=str, default=None, help="Optional path to save the tuned/filtered 8 kHz WAV for listening.")

    # Logging options
    p.add_argument("--log-every", type=int, default=25, help="Log training metrics every N steps.")
    p.add_argument("--stream-log-every", type=int, default=10, help="Log silent WAV chunks every N chunks.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--no-color", action="store_true", help="Disable ANSI color codes in logs.")
    args = p.parse_args()
    if args.multichannel and not args.decode_wav:
        p.error("--multichannel requires --decode-wav (the microphone already tracks multiple channels)")
    if not 8 <= args.squelch_db <= 40:
        p.error("--squelch-db must be between 8 and 40")
    if args.checkpoint is None:
        args.checkpoint = (os.path.join(os.path.dirname(__file__), "morse_128x16V2.pt")
                           if args.multichannel else "morse_transformer_best.pt")
    return args


if __name__ == "__main__":
    args = parse_args()
    logger = setup_logger(level=args.log_level, use_color=not args.no_color)

    if args.verify:
        run_verify(args, logger)
    elif args.train:
        if args.gui:
            run_training_with_gui(args, logger)
        else:
            run_training(args, logger)
    elif args.multichannel:
        decode_multichannel_wav(args, logger)
    elif args.decode_wav:
        decode_wav_file(args, logger)
