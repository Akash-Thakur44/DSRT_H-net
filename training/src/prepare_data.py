"""Build clean diverse UTF-8 train.bin (95%) and val.bin (5%) streams from Wikipedia, TinyStories, Code, and Multilingual text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Iterator


def _iter_english_hf(max_bytes: int) -> Iterator[bytes]:
    """Stream real diverse English prose from WikiText-103 + TinyStories."""
    total = 0
    # 70% WikiText-103 (encyclopedic/technical/formal English), 30% TinyStories (narrative English)
    wiki_target = int(max_bytes * 0.70)
    try:
        from datasets import load_dataset  # type: ignore

        print("[prepare_data] Streaming Salesforce/wikitext (wikitext-103-raw-v1)...", flush=True)
        ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        for row in ds_wiki:
            text = (row.get("text") or "").strip()
            if len(text) < 40 or text.startswith("="):
                continue
            chunk = (text + "\n\n").encode("utf-8", errors="ignore")
            yield chunk
            total += len(chunk)
            if total >= wiki_target:
                break
    except Exception as exc:
        print(f"[prepare_data] WikiText-103 unavailable ({exc}); falling back.", file=sys.stderr, flush=True)

    if total < max_bytes:
        try:
            from datasets import load_dataset  # type: ignore

            print("[prepare_data] Streaming roneneldan/TinyStories...", flush=True)
            ds_ts = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
            for row in ds_ts:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                chunk = (text + "\n\n").encode("utf-8", errors="ignore")
                yield chunk
                total += len(chunk)
                if total >= max_bytes:
                    break
        except Exception as exc:
            print(f"[prepare_data] TinyStories unavailable ({exc}); using built-in prose.", file=sys.stderr, flush=True)


def _iter_english_lexical(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    """Mix clean English sentences using cl100k_base multi-character word tokens for lexical breadth."""
    words: list[str] = []
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        for tid in range(256, 40000):
            try:
                tok = enc.decode([tid])
            except Exception:
                continue
            stripped = tok.strip()
            if len(stripped) >= 4 and stripped.isalpha() and stripped.isascii():
                words.append(stripped)
        print(f"[prepare_data] Extracted {len(words)} English lexical tokens from cl100k_base.", flush=True)
    except Exception:
        words = ["dynamic", "chunking", "properties", "suitable", "backbone", "foundation", "sequences", "enterprise"]

    templates = [
        "In modern enterprise architectures, {0} and {1} work together so {2} remains {3} across {4}.",
        "Researchers evaluated {0} under {1} conditions and observed that {2} improved {3} without {4}.",
        "Dynamic routing groups {0} into compact {1} units while skipping redundant {2} across {3} and {4}.",
    ]
    total = 0
    while total < max_bytes and len(words) >= 5:
        sample = [rng.choice(words) for _ in range(5)]
        line = rng.choice(templates).format(*sample) + "\n"
        chunk = line.encode("utf-8")
        yield chunk
        total += len(chunk)


def _iter_english_builtin(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    stories = [
        "In a quiet laboratory near the river, an engineer tested a byte-level neural compressor. Every morning she watched how it grouped characters into meaningful words without consulting a static dictionary.",
        "Modern software systems process millions of requests per second across distributed edge nodes. By running quantized weights directly inside a browser Web Worker, latency stays predictable even without remote GPU servers.",
        "Dynamic chunking preserves semantic structure across diverse sequences, allowing foundation models to allocate heavy transformer compute only at genuine information boundaries.",
        "The astronomer adjusted the brass telescope and recorded three observations in her notebook. Clear autumn skies revealed faint clusters along the horizon while the city lights dimmed below the hill.",
    ]
    total = 0
    while total < max_bytes:
        p1 = rng.choice(stories)
        p2 = rng.choice(stories)
        chunk = f"{p1} {p2}\n\n".encode("utf-8")
        yield chunk
        total += len(chunk)


def _iter_code_hf_and_local(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    """Stream Python code instructions from HF + clean Python stdlib + structured JSON."""
    total = 0
    hf_target = int(max_bytes * 0.55)
    try:
        from datasets import load_dataset  # type: ignore

        print("[prepare_data] Streaming iamtarun/python_code_instructions_18k_alpaca...", flush=True)
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds:
            code = (row.get("output") or "").strip()
            instr = (row.get("instruction") or "").strip()
            if not code:
                continue
            chunk = f"# {instr}\n{code}\n\n".encode("utf-8", errors="ignore")
            yield chunk
            total += len(chunk)
            if total >= hf_target:
                break
    except Exception as exc:
        print(f"[prepare_data] HF Python code unavailable ({exc}); using stdlib + JSON.", file=sys.stderr, flush=True)

    stdlib_dir = Path(sys.prefix) / "Lib"
    py_files: list[Path] = []
    if stdlib_dir.exists():
        for p in stdlib_dir.glob("*.py"):
            if p.is_file() and 512 <= p.stat().st_size <= 65536:
                py_files.append(p)
    rng.shuffle(py_files)

    for idx, py_path in enumerate(py_files):
        if total >= max_bytes:
            return
        try:
            text = py_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if text.strip():
            chunk = (text.strip() + "\n\n").encode("utf-8", errors="ignore")
            yield chunk
            total += len(chunk)
            if idx % 3 == 0:
                payload = {
                    "model": "dsrt-hnet-v5",
                    "module": py_path.stem,
                    "bytes": len(chunk),
                    "routing": {"targetCompression": 6.5, "alpha": 0.08, "fp32Guard": True},
                    "metrics": [round(rng.uniform(0.4, 1.8), 4) for _ in range(4)],
                }
                j_chunk = (json.dumps(payload, indent=2) + "\n\n").encode("utf-8")
                yield j_chunk
                total += len(j_chunk)

    templates = [
        'def compute_chunk_boundaries(probs: list[float], threshold: float = 0.5) -> list[int]:\n    return [1 if p >= threshold else 0 for p in probs]\n\n',
        '{\n  "service": "noitra-v5",\n  "quantization": "INT8-dynamic",\n  "runtime": "onnxruntime-web",\n  "zeroEgress": true\n}\n\n',
    ]
    while total < max_bytes:
        chunk = rng.choice(templates).encode("utf-8")
        yield chunk
        total += len(chunk)


def _iter_multilingual_hf(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    """Stream real diverse Hindi, Bengali, and Chinese Wikipedia articles."""
    langs = ["20231101.hi", "20231101.bn", "20231101.zh"]
    per_lang_target = max_bytes // len(langs)
    total = 0

    try:
        from datasets import load_dataset  # type: ignore

        for cfg in langs:
            lang_bytes = 0
            print(f"[prepare_data] Streaming wikimedia/wikipedia ({cfg})...", flush=True)
            ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
            for row in ds:
                text = (row.get("text") or "").strip()
                if len(text) < 80:
                    continue
                # Take first ~1500 chars per article for broad topic diversity
                snippet = text[:1500].strip() + "\n\n"
                chunk = snippet.encode("utf-8", errors="ignore")
                yield chunk
                lang_bytes += len(chunk)
                total += len(chunk)
                if lang_bytes >= per_lang_target:
                    break
    except Exception as exc:
        print(f"[prepare_data] Multilingual Wikipedia unavailable ({exc}); using built-in fallback.", file=sys.stderr, flush=True)

    fallback_samples = [
        "भारत में कृत्रिम बुद्धिमत्ता और भाषा मॉडल का विकास तेजी से हो रहा है। बिना टोकनाइज़र के बाइट-स्तरीय मॉडल विभिन्न लिपियों को समान रूप से समझ सकते हैं।\n",
        "বাংলা ভাষায় প্রযুক্তি এবং কৃত্রিম বুদ্ধিমত্তার ব্যবহার দিন দিন বৃদ্ধি পাচ্ছে। ডায়নামিক চাংকিং পদ্ধতি শব্দের সীমানা নিজেই নির্ণয় করে।\n",
        "动态分块架构可以直接处理原始字节流，不需要预先构建固定词表，从而显著降低多语言文本的计算开销。\n",
    ]
    while total < max_bytes:
        chunk = (rng.choice(fallback_samples) + "\n").encode("utf-8")
        yield chunk
        total += len(chunk)


def _collect_bytes(iterator: Iterator[bytes], target_bytes: int) -> bytearray:
    buf = bytearray()
    for chunk in iterator:
        buf.extend(chunk)
        if len(buf) >= target_bytes:
            break
    return buf[:target_bytes]


def build_corpus(
    out_dir: Path,
    target_mb: float = 100.0,
    seed: int = 42,
    use_hf: bool = True,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    total_bytes = int(target_mb * 1024 * 1024)
    eng_target = int(total_bytes * 0.55)
    code_target = int(total_bytes * 0.25)
    multi_target = total_bytes - eng_target - code_target

    eng_buf = bytearray()
    if use_hf:
        hf_eng_target = int(eng_target * 0.90)
        eng_buf.extend(_collect_bytes(_iter_english_hf(hf_eng_target), hf_eng_target))
        lexical_target = eng_target - len(eng_buf)
        if lexical_target > 0:
            eng_buf.extend(_collect_bytes(_iter_english_lexical(rng, lexical_target), lexical_target))
    if len(eng_buf) < eng_target:
        eng_buf.extend(_collect_bytes(_iter_english_builtin(rng, eng_target - len(eng_buf)), eng_target - len(eng_buf)))

    if use_hf:
        code_buf = _collect_bytes(_iter_code_hf_and_local(rng, code_target), code_target)
        multi_buf = _collect_bytes(_iter_multilingual_hf(rng, multi_target), multi_target)
    else:
        # Fast offline path for unit tests
        code_buf = _collect_bytes(_iter_english_builtin(rng, code_target), code_target)
        multi_buf = _collect_bytes(_iter_english_builtin(rng, multi_target), multi_target)

    # Interleave 4 KB blocks so train and val splits preserve the 55/25/20 mix
    block_size = 4096
    blocks: list[bytes] = []
    for buf in (eng_buf, code_buf, multi_buf):
        for offset in range(0, len(buf), block_size):
            blocks.append(bytes(buf[offset : offset + block_size]))
    rng.shuffle(blocks)

    split_idx = max(1, int(len(blocks) * 0.95))
    train_blocks = blocks[:split_idx]
    val_blocks = blocks[split_idx:] or blocks[-1:]

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    train_bytes = b"".join(train_blocks)
    val_bytes = b"".join(val_blocks)
    train_path.write_bytes(train_bytes)
    val_path.write_bytes(val_bytes)

    stats = {
        "trainBytes": len(train_bytes),
        "valBytes": len(val_bytes),
        "totalBytes": len(train_bytes) + len(val_bytes),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train.bin and val.bin UTF-8 byte streams.")
    parser.add_argument("--target-mb", type=float, default=100.0, help="Total corpus size in MB (default: 100)")
    parser.add_argument("--out-dir", type=Path, default=Path("data_v2"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-hf", action="store_true", help="Skip HuggingFace download and use local/builtin mix")
    args = parser.parse_args()

    stats = build_corpus(
        out_dir=args.out_dir,
        target_mb=args.target_mb,
        seed=args.seed,
        use_hf=not args.no_hf,
    )
    print(f"Prepared corpus in {args.out_dir}: {stats}", flush=True)


if __name__ == "__main__":
    main()
