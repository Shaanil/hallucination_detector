"""Command-line interface for verification and golden-set evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .cache import VerificationCache
from .loaders import load_document
from .schemas import VerdictLabel
from .verifier import verify_text


def _read_text(path: str) -> str:
    return load_document(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hallucination-detector")
    commands = parser.add_subparsers(dest="command", required=True)

    verify = commands.add_parser("verify", help="verify one source and answer pair")
    verify.add_argument("--source", required=True)
    verify.add_argument("--answer", required=True)
    verify.add_argument("--mode", choices=("mock", "openai"), default="mock")
    verify.add_argument("--db")
    verify.add_argument("--retrieval", choices=("full", "semantic"), default="full")
    verify.add_argument("--top-k", type=int, default=3)
    verify.add_argument("--embedding-db")
    verify.add_argument("--json", action="store_true")
    verify.add_argument("--fail-on-contradiction", action="store_true")

    evaluate = commands.add_parser("eval", help="evaluate a JSONL golden set")
    evaluate.add_argument("--dataset", required=True)
    evaluate.add_argument("--mode", choices=("mock", "openai"), default="mock")
    evaluate.add_argument("--db")
    evaluate.add_argument("--retrieval", choices=("full", "semantic"), default="full")
    evaluate.add_argument("--top-k", type=int, default=3)
    evaluate.add_argument("--embedding-db")
    evaluate.add_argument("--out")
    return parser


def _verify_command(args: argparse.Namespace) -> int:
    try:
        report = verify_text(
            _read_text(args.source),
            _read_text(args.answer),
            mode=args.mode,
            db_path=args.db,
            retrieval_mode=args.retrieval,
            top_k=args.top_k,
            embedding_db_path=args.embedding_db,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(f"provider={report.provider} model={report.model} latency_ms={report.latency_ms}")
        for verdict in report.verdicts:
            print(f"[{verdict.label.value}] {verdict.claim.text} :: {verdict.reason}")
            for evidence in verdict.evidence:
                location = ""
                if evidence.start_char is not None and evidence.end_char is not None:
                    location = f" ({evidence.start_char}:{evidence.end_char})"
                print(f"  evidence{location}: {evidence.quote or '[no quote]'}")
        print(f"summary={json.dumps(report.summary, sort_keys=True)}")

    if args.fail_on_contradiction and report.summary.get(VerdictLabel.CONTRADICTED.value, 0) > 0:
        return 1
    return 0


def _positive(label: str) -> bool:
    return label in {VerdictLabel.CONTRADICTED.value, VerdictLabel.UNSUPPORTED.value}


def _evaluate_records(
    records: list[dict[str, Any]],
    mode: str,
    db_path: str | None,
    retrieval_mode: str = "full",
    top_k: int = 3,
    embedding_db_path: str | None = None,
) -> dict[str, Any]:
    reports = []
    for record in records:
        report = verify_text(
            record["source"],
            record["answer"],
            mode=mode,
            db_path=db_path,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            embedding_db_path=embedding_db_path,
        )
        reports.append((record, report))

    total = correct = tp = fp = fn = tn = 0
    per_label = {
        label.value: {"expected": 0, "predicted": 0, "correct": 0}
        for label in VerdictLabel
    }
    for record, report in reports:
        expected = record.get("expected", [])
        predicted = [verdict.label.value for verdict in report.verdicts]
        max_len = max(len(expected), len(predicted))
        for index in range(max_len):
            expected_label = expected[index] if index < len(expected) else VerdictLabel.NEEDS_REVIEW.value
            predicted_label = predicted[index] if index < len(predicted) else VerdictLabel.NEEDS_REVIEW.value
            expected_positive = _positive(expected_label)
            predicted_positive = _positive(predicted_label)
            total += 1
            correct += expected_label == predicted_label
            if expected_label in per_label:
                per_label[expected_label]["expected"] += 1
            if predicted_label in per_label:
                per_label[predicted_label]["predicted"] += 1
            if expected_label == predicted_label and expected_label in per_label:
                per_label[expected_label]["correct"] += 1
            tp += expected_positive and predicted_positive
            fp += not expected_positive and predicted_positive
            fn += expected_positive and not predicted_positive
            tn += not expected_positive and not predicted_positive

    cache_hits = sum(verdict.from_cache for _, report in reports for verdict in report.verdicts)
    cache_misses = total - cache_hits
    if db_path:
        cache_stats = VerificationCache(db_path).stats()
        cache_stats.update({"hits": cache_hits, "misses": cache_misses})
    else:
        cache_stats = {"hits": cache_hits, "misses": cache_misses, "entries": 0}
    return {
        "cases": len(records),
        "claims": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "per_label": per_label,
        "cache_hit_rate": round(cache_stats["hits"] / (cache_stats["hits"] + cache_stats["misses"]), 4) if cache_stats["hits"] + cache_stats["misses"] else 0.0,
        "cache": cache_stats,
        "mean_latency_ms": round(sum(report.latency_ms for _, report in reports) / len(reports), 3) if reports else 0.0,
    }


def _eval_command(args: argparse.Namespace) -> int:
    try:
        records = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
        metrics = _evaluate_records(
            records,
            args.mode,
            args.db,
            retrieval_mode=args.retrieval,
            top_k=args.top_k,
            embedding_db_path=args.embedding_db,
        )
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    output = json.dumps(metrics, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "verify":
        return _verify_command(args)
    if args.command == "eval":
        return _eval_command(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
