#!/usr/bin/env python3
"""Single-command CLI entrypoint for the Sourcera AI Engineer take-home.

Examples:
    python run_all.py part1
    python run_all.py part2 --language en
    python run_all.py part2 --offline              # Zero-cost dry run without API keys
    python run_all.py eval-checker                 # 100-claim LLM-AggreFact evaluation
    python run_all.py all                          # Runs Part 1, Part 2 (6 requests), and Checker Eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

# Allow running directly without editable install
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sourcera_briefing.agent import BriefingAgent
from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.audit import build_hand_audit_worksheet
from sourcera_briefing.config import get_settings
from sourcera_briefing.data import save_json
from sourcera_briefing.eval_checker import evaluate_checker
from sourcera_briefing.part1_classifier import TopicClassifier, train_and_evaluate_part1
from sourcera_briefing.schemas import BriefingOutput

console = Console()

REQUIRED_REQUESTS: list[str] = [
    "VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?",
    "Hypo Alpe Adria und Heta: Wie ist der Stand der Abwicklung?",
    "Bundespräsidentenwahl: Wer sind die Kandidaten und wie verlief die Wahl?",
    "Wie hat ChatGPT die Arbeit in Redaktionen verändert?",
]

CUSTOM_REQUESTS: list[str] = [
    "TTIP und CETA: Welche Kritik gibt es in Österreich an den Handelsabkommen?",
    "Apple und FBI: Worum geht es beim Streit um die iPhone-Entsperrung?",
]


def print_part1_summary(summary: dict[str, Any]) -> None:
    table = Table(title="Part 1 — Test Split Evaluation (10kGNAD, n=1,028)")
    table.add_column("Model")
    table.add_column("Macro-F1 (95% CI)")
    table.add_column("Accuracy (95% CI)")
    table.add_column("Train Time")

    for key, label in (("baseline", "Baseline (Word TF-IDF + LogReg)"), ("improved", "Improved (Word+Char TF-IDF + Calibrated LinearSVC)")):
        m = summary[key]
        f1 = m["macro_f1"]
        acc = m["accuracy"]
        table.add_row(
            label,
            f"{f1['estimate']:.4f} [{f1['ci_95_low']:.4f}, {f1['ci_95_high']:.4f}]",
            f"{acc['estimate']:.4f} [{acc['ci_95_low']:.4f}, {acc['ci_95_high']:.4f}]",
            f"{m['train_seconds']}s",
        )
    console.print(table)

    per_class = Table(title="Part 1 — Improved Model Per-Class Test Metrics")
    per_class.add_column("Topic")
    per_class.add_column("Precision", justify="right")
    per_class.add_column("Recall", justify="right")
    per_class.add_column("F1", justify="right")
    per_class.add_column("Support", justify="right")
    for topic, vals in summary["improved"]["per_class"].items():
        per_class.add_row(
            topic,
            f"{vals['precision']:.4f}",
            f"{vals['recall']:.4f}",
            f"{vals['f1']:.4f}",
            str(vals["support"]),
        )
    console.print(per_class)


def run_part1(n_bootstrap: int = 2000) -> dict[str, Any]:
    settings = get_settings()
    console.rule("[bold cyan]Part 1: Route the Wire (10kGNAD Topic Classifier)")
    _, summary = train_and_evaluate_part1(settings=settings, n_bootstrap=n_bootstrap)
    print_part1_summary(summary)
    console.print(f"[green]Saved Part 1 metrics to {settings.outputs_dir / 'part1_metrics.json'}[/green]")
    return summary


def run_part2(
    *,
    offline: bool = False,
    language: str = "en",
    custom_query: str | None = None,
    write_audit_worksheet: bool = False,
) -> list[BriefingOutput]:
    settings = get_settings()
    settings.ensure_dirs()
    console.rule("[bold cyan]Part 2: Grounded LangGraph Briefing Agent")

    classifier = TopicClassifier.load_or_train(settings=settings)
    archive = NewsArchive.load_or_build(settings=settings, classifier=classifier)
    agent = BriefingAgent(
        archive=archive,
        classifier=classifier,
        settings=settings,
        offline=offline,
    )

    requests = [custom_query] if custom_query else (REQUIRED_REQUESTS + CUSTOM_REQUESTS)
    results: list[BriefingOutput] = []

    for idx, req in enumerate(requests, start=1):
        console.print(f"\n[bold]Request {idx}/{len(requests)}:[/bold] {req}")
        out = agent.run(request=req, language="de" if language == "de" else "en")
        results.append(out)
        console.print(
            f"  Status: [bold]{out.status}[/bold] | Topic: {out.predicted_topic} "
            f"({out.topic_confidence}) | Bullets: {len(out.bullets)} kept, "
            f"{len(out.dropped_bullets)} dropped | Cost: ${out.trace.total_cost_usd:.5f} | "
            f"Latency: {out.trace.latency_ms:.0f}ms | Tools: {out.trace.total_tool_calls}"
        )
        for b_i, bullet in enumerate(out.bullets, start=1):
            rw_tag = " [rewritten]" if bullet.was_rewritten else ""
            console.print(
                f"    {b_i}. {bullet.text} [cyan]{bullet.cited_article_ids}[/cyan]{rw_tag}"
            )
        if not out.bullets:
            console.print(f"    [yellow]Note:[/yellow] {out.coverage_note}")

    if not custom_query:
        total_cost = round(sum(r.trace.total_cost_usd for r in results), 6)
        avg_latency = round(
            sum(r.trace.latency_ms for r in results) / max(1, len(results)), 1
        )
        payload = {
            "mode": results[0].trace.mode if results else "offline_mock",
            "language": language,
            "n_requests": len(results),
            "required_requests_count": len(REQUIRED_REQUESTS),
            "custom_requests_count": len(CUSTOM_REQUESTS),
            "total_cost_usd": total_cost,
            "avg_cost_per_briefing_usd": round(total_cost / max(1, len(results)), 6),
            "avg_latency_ms": avg_latency,
            "briefings": [r.model_dump() for r in results],
        }
        out_name = "briefings_offline.json" if offline else "briefings.json"
        save_json(settings.outputs_dir / out_name, payload)
        if write_audit_worksheet:
            build_hand_audit_worksheet(results, archive, settings.outputs_dir)
        console.print(
            f"\n[green]Saved {len(results)} briefings to {settings.outputs_dir / out_name} "
            f"(total cost: ${total_cost:.5f}, avg latency: {avg_latency:.0f}ms)[/green]"
        )
    else:
        console.print_json(json.dumps(results[0].model_dump(), ensure_ascii=False))

    return results


def run_eval_checker(*, offline: bool = False, n: int = 100, seed: int = 42) -> dict[str, Any]:
    settings = get_settings()
    console.rule("[bold cyan]Checker Evaluation: lytang/LLM-AggreFact (AggreFact-CNN)")
    summary = evaluate_checker(n=n, seed=seed, settings=settings, offline=offline)

    table = Table(title=f"AggreFact-CNN Evaluation (n={n}, seed={seed})")
    table.add_column("Method")
    table.add_column("Balanced Acc", justify="right")
    table.add_column("Unsupported Recall (TNR)", justify="right")
    table.add_column("Supported Precision", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("Accuracy", justify="right")

    rows = [
        ("Baseline: Always Supported", summary["baselines"]["majority_always_supported"]),
        ("Baseline: Lexical Overlap (>=0.65)", summary["baselines"]["lexical_overlap_0.65"]),
        (f"check_claim ({summary['checker_model']})", summary["check_claim"]),
    ]
    for name, m in rows:
        table.add_row(
            name,
            f"{m['balanced_accuracy']:.4f}",
            f"{m['unsupported_recall_tnr']:.4f}",
            f"{m['supported_precision']:.4f}",
            f"{m['macro_f1']:.4f}",
            f"{m['accuracy']:.4f}",
        )
    console.print(table)
    eff = summary["efficiency"]
    console.print(
        f"[green]Saved checker evaluation to {settings.outputs_dir / 'checker_eval.json'} "
        f"(total cost: ${eff['total_cost_usd']:.5f}, p50 latency: {eff['p50_latency_ms']:.0f}ms)[/green]"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Sourcera AI Engineer take-home runner")
    parser.add_argument(
        "command",
        choices=["part1", "part2", "eval-checker", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run Part 2 / checker with zero-cost deterministic offline mock client.",
    )
    parser.add_argument(
        "--language",
        choices=["en", "de"],
        default="en",
        help="Briefing output language (default: en).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run Part 2 on a single custom newsroom request.",
    )
    parser.add_argument(
        "--n-eval",
        type=int,
        default=100,
        help="Number of AggreFact-CNN claims to evaluate (default: 100).",
    )
    parser.add_argument(
        "--audit-worksheet",
        action="store_true",
        help="Also generate a side-by-side markdown worksheet for manual bullet auditing.",
    )
    args = parser.parse_args()

    if args.command == "part1":
        run_part1()
    elif args.command == "part2":
        run_part2(
            offline=args.offline,
            language=args.language,
            custom_query=args.query,
            write_audit_worksheet=args.audit_worksheet,
        )
    elif args.command == "eval-checker":
        run_eval_checker(offline=args.offline, n=args.n_eval)
    elif args.command == "all":
        run_part1()
        run_part2(offline=args.offline, language=args.language)
        if not args.offline:
            run_eval_checker(offline=False, n=args.n_eval)
        else:
            console.print(
                "[yellow]Skipping gated LLM-AggreFact download in --offline mode. "
                "Add HF_TOKEN and OPENROUTER_API_KEY to .env and run `python run_all.py eval-checker`.[/yellow]"
            )


if __name__ == "__main__":
    main()
