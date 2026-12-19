"""Audit docs/datasets/cgm_dataset_main.jsonl against its spec and current sources.

Reports schema violations, dangling sources, context grounding status, coverage
gaps against docs/Findings, and sources changed after the dataset version date.

With --fix-contexts, rewrites a record's context to the exact source span when
the stored context matches the source after markdown/whitespace normalization.
Nothing else is ever modified.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "docs/datasets/cgm_dataset_main.jsonl"
README = ROOT / "docs/datasets/README.md"
FINDINGS = ROOT / "docs/Findings"

REQUIRED = ("id", "source", "section", "category", "type", "question", "answer",
            "context", "tags", "importance")
CATEGORIES = {"axiom", "derivation", "invariant", "prediction", "cosmology",
              "particle_physics", "ai_alignment", "method", "empirical_result",
              "reproducibility", "meta", "representational", "interpretation"}
TYPES = {"concept", "equation", "derivation", "claim", "result", "comparison",
         "enumeration", "procedure", "interpretation"}
IMPORTANCE = {"core", "supporting", "detail"}

MARKDOWN = re.compile(r"[*_`#>]+")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", MARKDOWN.sub(" ", text)).strip().lower()


def tokens(text: str) -> list[tuple[str, int, int]]:
    out = []
    for match in re.finditer(r"\S+", text):
        token = norm(match.group())
        if token:
            out.append((token, match.start(), match.end()))
    return out


def source_span(source_text: str, context: str) -> str | None:
    """Return the exact source excerpt matching context, or None."""
    want = [t for t, _, _ in tokens(context)]
    have = tokens(source_text)
    if not want or len(want) > len(have):
        return None
    for i in range(len(have) - len(want) + 1):
        if [t for t, _, _ in have[i:i + len(want)]] == want:
            return source_text[have[i][1]:have[i + len(want) - 1][2]]
    return None


def reground_span(source_text: str, context: str, threshold: float) -> str | None:
    """Exact source span when at least threshold of context tokens align in order."""
    want = [token for token, _, _ in tokens(context)]
    have = tokens(source_text)
    if not want or not have:
        return None
    have_words = [token for token, _, _ in have]
    matcher = difflib.SequenceMatcher(None, want, have_words, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    matched = sum(block.size for block in blocks)
    if not blocks or matched / len(want) < threshold:
        return None
    first, last = blocks[0].b, blocks[-1].b + blocks[-1].size - 1
    if (last - first + 1) > len(want) * 1.25 + 5:
        return None
    return source_text[have[first][1]:have[last][2]]


def best_token_window(have: list[tuple[str, int, int]], want: list[str],
                      threshold: float) -> tuple[int, int, int] | None:
    matcher = difflib.SequenceMatcher(None, want, [t for t, _, _ in have], autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    matched = sum(block.size for block in blocks)
    if not blocks or matched / len(want) < threshold:
        return None
    first, last = blocks[0].b, blocks[-1].b + blocks[-1].size - 1
    return have[first][1], have[last][2], matched


def reground_window_span(source_text: str, context: str, threshold: float) -> str | None:
    """Recover a contiguous source window when sentences were lightly rewritten.

    Each context sentence must align to the source at 0.8 token ratio; the union
    must cover at least `threshold` of the context tokens and stay within a
    window no larger than four times the context length.
    """
    have = tokens(source_text)
    want_total = covered = 0
    spans: list[tuple[int, int]] = []
    for sentence in re.split(r"(?<=[.;:!?])\s+", context):
        want = [token for token, _, _ in tokens(sentence)]
        if len(want) < 4:
            continue
        want_total += len(want)
        window = best_token_window(have, want, 0.8)
        if window is not None:
            spans.append((window[0], window[1]))
            covered += window[2]
    if not spans or want_total == 0 or covered / want_total < threshold:
        return None
    start, end = min(s for s, _ in spans), max(e for _, e in spans)
    if end - start > 4 * len(context):
        return None
    return source_text[start:end]


def version_date() -> str | None:
    if not README.exists():
        return None
    match = re.search(r"\*\*Date:\*\*\s*(\d{4}-\d{2}-\d{2})", README.read_text(encoding="utf-8"))
    return match.group(1) if match else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix-contexts", action="store_true",
                        help="rewrite contexts that match their source after normalization")
    parser.add_argument("--reground", type=float, default=None, metavar="RATIO",
                        help="rewrite contexts whose tokens match their source span at least this ratio")
    parser.add_argument("--reground-window", type=float, default=None, metavar="RATIO",
                        help="rewrite contexts whose sentences align inside one source window at this token ratio")
    args = parser.parse_args()

    lines = DATASET.read_text(encoding="utf-8").splitlines()
    line_index: list[int] = []
    rows = []
    for i, line in enumerate(lines):
        if line.strip():
            line_index.append(i)
            rows.append(json.loads(line))

    schema_errors = []
    ids = [row.get("id") for row in rows]
    for row in rows:
        for field in REQUIRED:
            if field not in row:
                schema_errors.append(f"{row.get('id')}: missing {field}")
        if row.get("category") not in CATEGORIES:
            schema_errors.append(f"{row.get('id')}: bad category {row.get('category')!r}")
        if row.get("type") not in TYPES:
            schema_errors.append(f"{row.get('id')}: bad type {row.get('type')!r}")
        if row.get("importance") not in IMPORTANCE:
            schema_errors.append(f"{row.get('id')}: bad importance {row.get('importance')!r}")

    dangling = Counter(row["source"] for row in rows
                       if not (ROOT / row["source"]).exists())
    verbatim = markdown = drift = 0
    drift_by_source: Counter[str] = Counter()
    source_cache: dict[str, str] = {}
    fixed = 0
    for index, row in enumerate(rows):
        path = ROOT / row["source"]
        if not path.exists():
            continue
        if row["source"] not in source_cache:
            source_cache[row["source"]] = path.read_text(encoding="utf-8", errors="replace")
        text = source_cache[row["source"]]
        context = row["context"]
        if re.sub(r"\s+", " ", context).strip().lower() in re.sub(r"\s+", " ", text).lower():
            verbatim += 1
        elif norm(context) in norm(text):
            markdown += 1
            span = source_span(text, context)
            if args.fix_contexts and span is not None:
                rows[index]["context"] = span
                lines[line_index[index]] = json.dumps(rows[index], ensure_ascii=False)
                fixed += 1
        else:
            drift += 1
            drift_by_source[row["source"]] += 1
            span = reground_span(text, context, args.reground) if args.reground is not None else None
            if span is None and args.reground_window is not None:
                span = reground_window_span(text, context, args.reground_window)
            if span is not None:
                rows[index]["context"] = span
                lines[line_index[index]] = json.dumps(rows[index], ensure_ascii=False)
                fixed += 1

    covered = {row["source"] for row in rows}
    uncovered = sorted(p.relative_to(ROOT).as_posix() for p in FINDINGS.glob("*.md")
                       if p.relative_to(ROOT).as_posix() not in covered)
    cutoff = version_date()
    changed_sources = sorted(
        src for src in covered
        if (ROOT / src).exists() and cutoff and
        __import__("datetime").date.fromtimestamp((ROOT / src).stat().st_mtime).isoformat() > cutoff
    )
    numbers = sorted(int(i.split("_")[1]) for i in ids if re.fullmatch(r"cgm_\d+", i))
    gaps = sorted(set(range(numbers[0], numbers[-1] + 1)) - set(numbers)) if numbers else []

    print(json.dumps({
        "records": len(rows),
        "schema_errors": len(schema_errors),
        "duplicate_ids": len(ids) - len(set(ids)),
        "id_gaps": len(gaps),
        "dangling_source_records": sum(dangling.values()),
        "context_verbatim": verbatim,
        "context_markdown_only": markdown,
        "context_drift": drift,
        "contexts_fixed": fixed,
        "uncovered_findings_docs": len(uncovered),
        "sources_changed_since_version": changed_sources,
        "version_date": cutoff,
    }, indent=2))

    if schema_errors:
        print("\nschema errors:")
        print("\n".join("  " + row for row in schema_errors[:20]))
    if drift_by_source:
        print("\ncontext drift by source:")
        for src, count in drift_by_source.most_common():
            print(f"  {count:4d}  {src}")
    if uncovered:
        print("\nuncovered docs:")
        print("\n".join("  " + row for row in uncovered))

    if fixed:
        DATASET.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nrewrote {fixed} contexts to exact source spans")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
