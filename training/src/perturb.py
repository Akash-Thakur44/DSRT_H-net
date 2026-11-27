"""Deterministic seeded perturbation engine matching web/src/lib/perturb.ts byte-for-byte."""

from __future__ import annotations

from typing import Callable, Literal

PerturbationKind = Literal[
    "none",
    "remove_spaces",
    "random_case",
    "uppercase",
    "drop_chars",
    "repeat_chars",
]

PerturbationIntensity = Literal["default", "high"]

PERTURBATION_KINDS: tuple[PerturbationKind, ...] = (
    "none",
    "remove_spaces",
    "random_case",
    "uppercase",
    "drop_chars",
    "repeat_chars",
)


def _imul(a: int, b: int) -> int:
    """Exact 32-bit signed multiplication matching JavaScript Math.imul."""
    res = ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF
    return res - 0x100000000 if res >= 0x80000000 else res


def mulberry32(seed: int = 42) -> Callable[[], float]:
    """Seeded Mulberry32 PRNG returning floats in [0, 1)."""
    a = seed & 0xFFFFFFFF

    def next_float() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = _imul(a ^ (a >> 15), 1 | a) & 0xFFFFFFFF
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) ^ t) & 0xFFFFFFFF
        t = (t ^ (t >> 14)) & 0xFFFFFFFF
        return t / 4294967296.0

    return next_float


def _is_ascii_alpha(ch: str) -> bool:
    code = ord(ch)
    return (65 <= code <= 90) or (97 <= code <= 122)


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_word_char(ch: str) -> bool:
    return _is_ascii_alnum(ch) or ch == "_"


def _is_ascii_non_space(ch: str) -> bool:
    code = ord(ch)
    return 0x21 <= code <= 0x7E


def apply_perturbation(
    text: str,
    perturbation: PerturbationKind,
    seed: int = 42,
    intensity: PerturbationIntensity = "default",
) -> str:
    """Apply a deterministic perturbation identical to web/src/lib/perturb.ts."""
    if perturbation == "none" or not text:
        return text

    if perturbation == "uppercase":
        out_chars: list[str] = []
        for ch in text:
            code = ord(ch)
            if 97 <= code <= 122:
                out_chars.append(chr(code - 32))
            else:
                out_chars.append(ch)
        return "".join(out_chars)

    rand = mulberry32(seed)
    chars = list(text)

    if perturbation == "remove_spaces":
        prob = 1.0 if intensity == "high" else 0.65
        out: list[str] = []
        n = len(chars)
        for i, ch in enumerate(chars):
            if (
                ch == " "
                and 0 < i < n - 1
                and _is_word_char(chars[i - 1])
                and _is_word_char(chars[i + 1])
            ):
                if rand() < prob:
                    continue
            out.append(ch)
        return "".join(out)

    if perturbation == "random_case":
        out = []
        for ch in chars:
            if _is_ascii_alpha(ch) and rand() < 0.5:
                code = ord(ch)
                out.append(chr(code + 32 if code <= 90 else code - 32))
            else:
                out.append(ch)
        return "".join(out)

    if perturbation == "drop_chars":
        n = len(chars)
        internal_word_pos = [False] * n
        i = 0
        while i < n:
            if _is_ascii_alnum(chars[i]):
                start = i
                while i < n and _is_ascii_alnum(chars[i]):
                    i += 1
                end = i
                if end - start >= 4:
                    for j in range(start + 1, end - 1):
                        internal_word_pos[j] = True
            else:
                i += 1
        out = []
        for idx, ch in enumerate(chars):
            if internal_word_pos[idx] and _is_ascii_non_space(ch) and rand() < 0.15:
                continue
            out.append(ch)
        return "".join(out)

    if perturbation == "repeat_chars":
        out = []
        for ch in chars:
            out.append(ch)
            if _is_ascii_non_space(ch) and rand() < 0.15:
                out.append(ch)
        return "".join(out)

    raise ValueError(f"Unknown perturbation kind: {perturbation}")
