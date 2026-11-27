"""Build clean UTF-8 train.bin (95%) and val.bin (5%) streams mixing English, Code, and Multilingual text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Iterator


def _iter_english_hf(max_bytes: int) -> Iterator[bytes]:
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        total = 0
        for row in ds:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            chunk = (text + "\n\n").encode("utf-8", errors="ignore")
            yield chunk
            total += len(chunk)
            if total >= max_bytes:
                break
    except Exception as exc:
        print(f"[prepare_data] English HF stream unavailable ({exc}); using built-in prose corpus.", file=sys.stderr)
        return


def _iter_english_builtin(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    stories = [
        "In a quiet laboratory near the river, an engineer tested a tiny byte-level neural model. Every morning she watched how it grouped characters into meaningful words without ever consulting a fixed dictionary.",
        "Once upon a time, a curious little fox found a brass compass hidden under an oak tree. When the needle pointed north, the forest path shimmered with golden light and led straight toward the old observatory.",
        "Modern software systems process millions of requests per second across distributed edge nodes. By running quantized weights directly inside a browser Web Worker, latency stays predictable even without remote GPU servers.",
        "The astronomer adjusted the brass telescope and recorded three observations in her notebook. Clear autumn skies revealed faint clusters along the horizon while the city lights dimmed below the hill.",
        "A baker mixed flour, warm water, sea salt, and wild yeast before dawn. By sunrise, crisp loaves cooled on wooden racks as neighbors stepped inside from the cool street.",
    ]
    total = 0
    while total < max_bytes:
        p1 = rng.choice(stories)
        p2 = rng.choice(stories)
        chunk = f"{p1} {p2}\n\n".encode("utf-8")
        yield chunk
        total += len(chunk)


def _iter_code_local(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    """Collect real clean Python files from stdlib + generate realistic JSON payloads."""
    stdlib_dir = Path(sys.prefix) / "Lib"
    py_files: list[Path] = []
    if stdlib_dir.exists():
        for p in stdlib_dir.glob("*.py"):
            if p.is_file() and 512 <= p.stat().st_size <= 65536:
                py_files.append(p)
    rng.shuffle(py_files)

    total = 0
    for idx, py_path in enumerate(py_files):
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
                    "model": "dsrt-hnet-0.02b-v5-preview",
                    "module": py_path.stem,
                    "bytes": len(chunk),
                    "routing": {"targetCompression": 5, "alpha": 0.03, "fp32Guard": True},
                    "metrics": [round(rng.uniform(1.1, 2.4), 4) for _ in range(4)],
                }
                j_chunk = (json.dumps(payload, indent=2) + "\n\n").encode("utf-8")
                yield j_chunk
                total += len(j_chunk)
        if total >= max_bytes:
            return

    templates = [
        'def compute_chunk_boundaries(probs: list[float], threshold: float = 0.5) -> list[int]:\n    return [1 if p >= threshold else 0 for p in probs]\n\n',
        '{\n  "service": "noitra-v5-preview",\n  "quantization": "INT8-dynamic",\n  "runtime": "onnxruntime-web",\n  "zeroEgress": true\n}\n\n',
    ]
    while total < max_bytes:
        chunk = rng.choice(templates).encode("utf-8")
        yield chunk
        total += len(chunk)


def _iter_multilingual(rng: random.Random, max_bytes: int) -> Iterator[bytes]:
    samples = [
        # Hindi (Devanagari UTF-8)
        "भारत में कृत्रिम बुद्धिमत्ता और भाषा मॉडल का विकास तेजी से हो रहा है। बिना टोकनाइज़र के बाइट-स्तरीय मॉडल विभिन्न लिपियों को समान रूप से समझ सकते हैं।\n",
        "सुबह की ठंडी हवा में बगीचे के फूल खिल उठे और पक्षियों की मधुर ध्वनि चारों ओर गूंजने लगी।\n",
        # Bengali (UTF-8)
        "বাংলা ভাষায় প্রযুক্তি এবং কৃত্রিম বুদ্ধিমত্তার ব্যবহার দিন দিন বৃদ্ধি পাচ্ছে। ডায়নামিক চাংকিং পদ্ধতি শব্দের সীমানা নিজেই নির্ণয় করে।\n",
        "নদীর তীরে শান্ত বিকেলে নৌকাগুলো ভেসে চলেছে এবং আকাশে সোনালী মেঘ জমেছে।\n",
        # Chinese (Hanzi UTF-8)
        "动态分块架构可以直接处理原始字节流，不需要预先构建固定词表，从而显著降低多语言文本的计算开销。\n",
        "清晨的微风吹过安静的校园，图书馆门口已经有不少学生在认真准备今天的实验。\n",
    ]
    total = 0
    while total < max_bytes:
        s1 = rng.choice(samples)
        s2 = rng.choice(samples)
        chunk = (s1 + s2 + "\n").encode("utf-8")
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
    target_mb: float = 80.0,
    seed: int = 42,
    use_hf: bool = True,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    total_bytes = int(target_mb * 1024 * 1024)
    eng_target = int(total_bytes * 0.50)
    code_target = int(total_bytes * 0.30)
    multi_target = total_bytes - eng_target - code_target

    eng_buf = bytearray()
    if use_hf:
        eng_buf.extend(_collect_bytes(_iter_english_hf(eng_target), eng_target))
    if len(eng_buf) < eng_target:
        eng_buf.extend(_collect_bytes(_iter_english_builtin(rng, eng_target - len(eng_buf)), eng_target - len(eng_buf)))

    code_buf = _collect_bytes(_iter_code_local(rng, code_target), code_target)
    multi_buf = _collect_bytes(_iter_multilingual(rng, multi_target), multi_target)

    # Interleave 4 KB blocks so train and val splits preserve the 50/30/20 mix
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
    parser.add_argument("--target-mb", type=float, default=80.0, help="Total corpus size in MB (default: 80)")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-hf", action="store_true", help="Skip HuggingFace download and use local/builtin mix")
    args = parser.parse_args()

    stats = build_corpus(
        out_dir=args.out_dir,
        target_mb=args.target_mb,
        seed=args.seed,
        use_hf=not args.no_hf,
    )
    print(f"Prepared corpus in {args.out_dir}: {stats}")


if __name__ == "__main__":
    main()
