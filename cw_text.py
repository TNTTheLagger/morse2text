"""Repair word spacing in decoded Morse using what operators usually send.

Many operators leave gaps inside words as long as those between them, so
timing alone gives "D M3 SWD" or "CQDE". This step only adds or removes
spaces. It never changes, adds or drops a decoded character.
"""

from __future__ import annotations

import re
from functools import lru_cache

# Exchanges on the air. Two of these run together are split apart again.
CORE = set("""
CQ DE TU UR RST TEST TNX TKS THX PSE QSL QSO QRZ QRZ? QRM QRN QRP QRO QRS QRQ QRT QRV QRX QRL QRL? QSB QSY
QTH QTH? QSP BK KN SK AR HNY HW? HW CPY GM GA GE GN GD GL DX FB AGN RPT FER INFO NAME OP
ANT RIG PWR WX TEMP VY ES HPE CUL CUAGN SRI RR 73 72 88 44 POTA SOTA WWFF
""".split())
# Known words that help rejoin fragments but never cause a split.
WORDS = CORE | set("""
A I K R AM AN AS AT BE BY DO GO HE IF IN IS IT ME MY NO OF OK ON OR SO TO UP US WE
ABT ALL AND ANY ARE BEAM BEST BUT CALL CAN CFM CLUB COPY CONDX DAY DIPOLE DR EL FINE FOR FREQ FROM GOOD
GOT GUD HAD HAM HAPPY HAS HAVE HELLO HERE HI HIS HOPE HOW JUST KEY LOG LOOP LUCK LW MANY MORE
NEAR NEW NICE NIL NOT NOW NR NW OLD OM ONE ONLY OUR OUT PEP PLEASE RAIN RCVR RIG SEE SIG SIGS SOLID
STN SUN SUNNY THANK THANKS THAT THE THIS TIME TIMES TODAY TRX UFB VERT VERTICAL VIA WARM WATT WATTS WAS
WELL WERE WILL WITH WKD WKG WORD WORLD XYL YAGI YEAR YEARS YES YL YOU YOUR DB CW SSB EU NA SA AF OC
AHOJ AUF BITTE BONJOUR BUON BUONA CIAO DANKE GIORNO GRAZIE GRUSS GUTEN HOLA MERCI PER PRESTO SALUT
SALUTI SALUTO SERA TAG WIEDER
""".split())
CALLSIGN = re.compile(r"(?:[A-Z0-9]{1,3}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,2}[A-Z]{1,4}"
                      r"(?:/[A-Z0-9]{1,4})?\??")
PREFIX = re.compile(r"(?:[A-Z]{1,2}|[0-9][A-Z])[0-9]\?")
REPORT = re.compile(r"[1-5][1-9N][1-9N]")
NUMBER = re.compile(r"[0-9]{2,5}")
LONGEST = 16
# Cost of overruling the decoder. Isolated characters often mean the
# operator stretched every gap, so those spaces are easier to remove.
REMOVE, REMOVE_BY_SINGLE, INSERT = 5.0, 2.3, 1.5


def _is_core(word):
    return word in CORE or bool(REPORT.fullmatch(word) or CALLSIGN.fullmatch(word))


def _can_split(left, right):
    """Allow a missing space only between two terms that rarely form a word."""
    if not (_is_core(left) and _is_core(right)):
        return False
    # "DEAR" or "GEAR" could be two abbreviations, but probably aren't.
    return any(len(w) > 2 or w in ("CQ", "TU") or not w.isalpha() for w in (left, right))


@lru_cache(maxsize=8192)
def _word_cost(word):
    if word in ("K", "R", "A", "I"):
        return 1.5
    if word in WORDS or REPORT.fullmatch(word) or (len(word) == 1 and not word.isalnum()):
        return 1.0
    if CALLSIGN.fullmatch(word):
        return 1.5
    if PREFIX.fullmatch(word) or NUMBER.fullmatch(word):
        return 3.0
    if len(word) == 1:
        return 5.0
    if any(not c.isalnum() and c not in "/?'" for c in word):
        return 6.0 + 0.6 * len(word)  # Punctuation stands on its own.
    return 3.0 + 0.6 * len(word)


def tidy_spacing(text: str) -> str:
    """Return the text with the same characters and the likeliest spacing."""
    fragments = text.split()
    if not fragments:
        return ""
    chars = "".join(fragments)
    # Cost of joining across each decoded space, by position in chars.
    spaces, position = {}, 0
    for left, right in zip(fragments, fragments[1:]):
        position += len(left)
        spaces[position] = REMOVE_BY_SINGLE if min(len(left), len(right)) == 1 else REMOVE
    # Fragments can be longer than any usual word. Keep those whole.
    starts, position = {}, 0
    for fragment in fragments:
        starts[position + len(fragment)] = position
        position += len(fragment)

    best = [(0.0, 0, "")] + [None] * len(chars)
    for end in range(1, len(chars) + 1):
        candidates = set(range(max(0, end - LONGEST), end))
        if end in starts:
            candidates.add(starts[end])
        for start in candidates:
            if best[start] is None:
                continue
            word = chars[start:end]
            cost, _, previous = best[start]
            if start and start not in spaces:
                if not _can_split(previous, word):
                    continue
                cost += INSERT
            cost += _word_cost(word) + sum(spaces.get(i, 0.0) for i in range(start + 1, end))
            if best[end] is None or cost < best[end][0]:
                best[end] = cost, start, word
    words, end = [], len(chars)
    while end:
        start = best[end][1]
        words.append(chars[start:end])
        end = start
    return " ".join(reversed(words))
