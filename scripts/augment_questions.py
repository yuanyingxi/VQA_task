"""
Offline question rephrasing augmentation for VizWiz-VQA.

Reads the original train annotation JSON, generates semantically equivalent
rephrased questions via an LLM backend (or rule-based fallback), and outputs
an augmented JSON where each original entry produces 3 additional entries with
rephrased questions (4× total).

Usage:
    # With OpenAI (requires OPENAI_API_KEY env var)
    python scripts/augment_questions.py --backend openai

    # With Qwen via DashScope (requires DASHSCOPE_API_KEY env var)
    python scripts/augment_questions.py --backend qwen

    # Rule-based fallback (no API key needed)
    python scripts/augment_questions.py --backend fallback

    # Specify custom input/output paths
    python scripts/augment_questions.py --backend openai \\
        --input data/VizWiz-VQA/raw/Annotations/train.json \\
        --output data/VizWiz-VQA/raw/Annotations/train_augmented.json

    # Limit samples for testing
    python scripts/augment_questions.py --backend fallback --max_samples 100
"""

import argparse
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  LLM backends
# ---------------------------------------------------------------------------

def _call_openai(question: str, n: int = 3, model: str = "gpt-4o-mini") -> List[str]:
    """Rephrase via OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("openai package not installed; run: pip install openai")
        return []

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    prompt = (
        "Rephrase the following question into {n} semantically equivalent versions. "
        "Keep the meaning identical — the answer must stay the same. "
        "Return one rephrased question per line, with no numbering or prefixes.\n\n"
        "Original: {q}"
    ).format(n=n, q=question)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=256,
        )
        text = resp.choices[0].message.content.strip()
        lines = [line.strip("- ").strip() for line in text.split("\n") if line.strip()]
        return lines[:n]
    except Exception as e:
        logger.warning("OpenAI API call failed for question=%r: %s", question[:50], e)
        return []


def _call_qwen(question: str, n: int = 3, model: str = "qwen-plus") -> List[str]:
    """Rephrase via Qwen (DashScope) API."""
    try:
        from openai import OpenAI  # DashScope uses OpenAI-compatible API
    except ImportError:
        logger.error("openai package not installed; run: pip install openai")
        return []

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("DASHSCOPE_API_KEY not set")
        return []

    client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    prompt = (
        "Rephrase the following question into {n} semantically equivalent versions. "
        "Keep the meaning identical — the answer must stay the same. "
        "Return one rephrased question per line, with no numbering or prefixes.\n\n"
        "Original: {q}"
    ).format(n=n, q=question)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=256,
        )
        text = resp.choices[0].message.content.strip()
        lines = [line.strip("- ").strip() for line in text.split("\n") if line.strip()]
        return lines[:n]
    except Exception as e:
        logger.warning("Qwen API call failed for question=%r: %s", question[:50], e)
        return []


# ---------------------------------------------------------------------------
#  Rule-based fallback
# ---------------------------------------------------------------------------

# Each rule is (label, function) where function(q) -> str | None.
# Returning None = rule doesn't apply; returning a string = rephrased question.
_RULES = []


def _rule(label: str):
    """Decorator to register a rephrasing rule."""
    def wrap(fn):
        _RULES.append((label, fn))
        return fn
    return wrap


@_rule("what-is → can-you-tell-me")
def _r1(q: str) -> str | None:
    """What is X? → Can you tell me what X is? / What's X? → Can you tell me what is X?"""
    # "What's X" (contraction of "what is")
    m = re.match(r"(?i)^what's\s+(.+?)\??$", q)
    if m:
        rest = m.group(1).strip()
        return f"Can you tell me what is {rest}?"
    # "What is/are X"
    m = re.match(r"(?i)^what\s+(is|are)\s+(.+?)\??$", q)
    if m:
        verb, rest = m.group(1), m.group(2).strip()
        return f"Can you tell me what {verb} {rest}?"
    return None


@_rule("what-is → do-you-know")
def _r2(q: str) -> str | None:
    m = re.match(r"(?i)^what's\s+(.+?)\??$", q)
    if m:
        return f"Do you know what is {m.group(1).strip()}?"
    m = re.match(r"(?i)^what\s+(is|are)\s+(.+?)\??$", q)
    if m:
        verb, rest = m.group(1), m.group(2).strip()
        return f"Do you know what {verb} {rest}?"
    return None


@_rule("is-are-there → do-you-see")
def _r3(q: str) -> str | None:
    m = re.match(r"(?i)^(is|are)\s+there\s+(.+?)\??$", q)
    if m:
        return f"Do you see {m.group(2)}?"
    return None


@_rule("is-are-there → can-you-see")
def _r4(q: str) -> str | None:
    m = re.match(r"(?i)^(is|are)\s+there\s+(.+?)\??$", q)
    if m:
        return f"Can you see {m.group(2)}?"
    return None


@_rule("can-you → could-you")
def _r5(q: str) -> str | None:
    m = re.match(r"(?i)^can\s+you\s+(.+?)\??$", q)
    if m:
        return f"Could you {m.group(1)}?"
    return None


@_rule("can-you → would-you-be-able-to")
def _r6(q: str) -> str | None:
    m = re.match(r"(?i)^can\s+you\s+(.+?)\??$", q)
    if m:
        return f"Would you be able to {m.group(1)}?"
    return None


@_rule("do-does → can-you-tell-me-if")
def _r7(q: str) -> str | None:
    m = re.match(r"(?i)^(do|does)\s+(.+?)\??$", q)
    if m:
        return f"Can you tell me if {m.group(2)}?"
    return None


@_rule("how-many → what-is-the-number-of")
def _r8(q: str) -> str | None:
    m = re.match(r"(?i)^how\s+many\s+(.+?)\??$", q)
    if m:
        return f"What is the number of {m.group(1)}?"
    return None


@_rule("what-color → can-you-tell-me-the-color")
def _r9(q: str) -> str | None:
    m = re.match(r"(?i)^what\s+color\s+(.+?)\??$", q)
    if m:
        return f"Can you tell me the color of {m.group(1)}?"
    return None


@_rule("who-where → can-you-tell-me")
def _r10(q: str) -> str | None:
    m = re.match(r"(?i)^(who|where|when|why)\s+(.+?)\??$", q)
    if m:
        return f"Can you tell me {m.group(1)} {m.group(2)}?"
    return None


def _strip_q(text: str) -> str:
    """Remove trailing question marks and leading/trailing whitespace."""
    return text.rstrip("?").strip()


@_rule("generic → i-was-wondering")
def _r11(q: str) -> str | None:
    body = _strip_q(q)
    return f"I was wondering, {body[0].lower() + body[1:]}?"


@_rule("generic → could-you-let-me-know")
def _r12(q: str) -> str | None:
    body = _strip_q(q)
    return f"Could you let me know: {body[0].lower() + body[1:]}?"


def _rephrase_fallback(question: str, n: int = 3) -> List[str]:
    """Generate n rephrased questions using rule-based transformations."""
    results: List[str] = []
    seen: set = {question}

    for label, fn in _RULES:
        if len(results) >= n:
            break
        try:
            transformed = fn(question)
        except Exception:
            continue
        if transformed is None or transformed in seen:
            continue
        # Normalise: strip, capitalise, ensure trailing ?
        transformed = transformed.strip()
        transformed = transformed[0].upper() + transformed[1:]
        if not transformed.endswith("?"):
            transformed += "?"
        seen.add(transformed)
        results.append(transformed)

    return results[:n]


# ---------------------------------------------------------------------------
#  Main augmentation logic
# ---------------------------------------------------------------------------

BACKENDS = {
    "openai":  _call_openai,
    "qwen":    _call_qwen,
    "fallback": _rephrase_fallback,
}


def rephrase_question(question: str, backend: str, n: int = 3) -> List[str]:
    """Route to the selected backend."""
    fn = BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f"Unknown backend: {backend} (choose from {list(BACKENDS)})")
    return fn(question, n=n)


def augment_annotations(
    input_path: str,
    output_path: str,
    backend: str = "fallback",
    n_rephrasings: int = 3,
    max_samples: Optional[int] = None,
) -> None:
    """
    Read annotation JSON, generate rephrased questions, write augmented JSON.

    Each original entry produces 1 + n_rephrasings entries in the output.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        annotations: List[Dict] = json.load(f)

    if max_samples is not None:
        annotations = annotations[:max_samples]

    logger.info("Loaded %d annotations from %s", len(annotations), input_path)

    total_success = 0
    total_skip = 0
    augmented: List[Dict] = []

    for i, ann in enumerate(annotations):
        # Always keep the original
        augmented.append(ann)

        question = ann["question"]
        rephrased = rephrase_question(question, backend, n=n_rephrasings)

        for rq in rephrased:
            if not rq or rq == question:
                continue
            entry = {
                "image": ann["image"],
                "question": rq,
                "answers": ann["answers"],
                "answer_type": ann["answer_type"],
                "answerable": ann.get("answerable", 0),
            }
            augmented.append(entry)
            total_success += 1

        if not rephrased:
            total_skip += 1

        if (i + 1) % 1000 == 0 or (i + 1) == len(annotations):
            logger.info(
                "  Processed %d / %d  (generated %d rephrased, skipped %d)",
                i + 1, len(annotations), total_success, total_skip,
            )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(augmented, f, indent=2, ensure_ascii=False)

    logger.info(
        "Written %d entries to %s (original: %d, rephrased: %d, skipped originals: %d)",
        len(augmented), output_path, len(annotations), total_success, total_skip,
    )


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Augment VizWiz-VQA training data with question rephrasing.",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input annotation JSON (default: data/VizWiz-VQA/raw/Annotations/train.json)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output augmented JSON (default: <input_dir>/train_augmented_<backend>.json)",
    )
    parser.add_argument(
        "--backend", type=str, default="fallback",
        choices=list(BACKENDS),
        help="Rephrasing backend (default: fallback)",
    )
    parser.add_argument(
        "--n", type=int, default=3,
        help="Number of rephrasings per original question (default: 3)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Limit number of samples (for testing)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for rule-based fallback (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    random.seed(args.seed)

    # Resolve default paths relative to project root
    project_root = Path(__file__).resolve().parent.parent
    default_input = project_root / "data" / "VizWiz-VQA" / "raw" / "Annotations" / "train.json"

    input_path = Path(args.input) if args.input else default_input
    if not input_path.exists():
        logger.error("Input not found: %s", input_path)
        sys.exit(1)

    output_path = args.output
    if not output_path:
        output_dir = input_path.parent
        output_path = str(output_dir / f"train_augmented_{args.backend}.json")

    logger.info(
        "Backend: %s | Rephrasings/question: %d | Input: %s | Output: %s",
        args.backend, args.n, input_path, output_path,
    )

    # Validate backend prerequisites
    if args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY is not set. Use --backend fallback or set the env var.")
        sys.exit(1)
    if args.backend == "qwen" and not os.environ.get("DASHSCOPE_API_KEY"):
        logger.error("DASHSCOPE_API_KEY is not set. Use --backend fallback or set the env var.")
        sys.exit(1)

    augment_annotations(
        input_path=str(input_path),
        output_path=output_path,
        backend=args.backend,
        n_rephrasings=args.n,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
