import argparse
import json
import math
import random
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import rag


DATA = rag.ROOT / "data" / "advanced_eval.jsonl"
METHODS = ("Baseline", "Split", "Hybrid")
BUDGETS = (2, rag.TOP_K)
GENERATION_METHODS = ("Baseline", "Hybrid", "Verified hybrid")
GENERATION_SAMPLE = {"c01", "c02", "c03", "c04", "c05", "c06"}


def baseline_plan(db, embeddings, question, budget):
    ranked = rag.retrieve(db, embeddings.question(question), budget)
    return [(question, ranked, [row for row in ranked if row["similarity"] >= rag.MIN_SIMILARITY])]


def evaluate_retrieval(db, embeddings, cases):
    results = []
    for case in cases:
        for budget in BUDGETS:
            question = case["question"]
            plans = (
                baseline_plan(db, embeddings, question, budget),
                rag.plan_retrieval(db, embeddings, question, budget, hybrid=False),
                rag.plan_retrieval(db, embeddings, question, budget),
            )
            candidates = {}
            for method, plan in zip(METHODS, plans, strict=True):
                ids = sorted({row["source_id"] for _, _, context in plan for row in context})
                if len(ids) > budget:
                    raise AssertionError(f"{method} exceeded its source budget for {case['id']}.")
                candidates[method] = ids
            results.append({"case": case, "budget": budget, "candidates": candidates})
    return results


def passes(case, candidate_ids):
    expected = set(case["expected"])
    return expected <= set(candidate_ids) if expected else not candidate_ids


def group_results(results, split, groups, budget):
    return [
        result for result in results
        if result["case"]["split"] == split
        and result["case"]["group"] in groups
        and result["budget"] == budget
    ]


def score_group(results):
    return [
        [passes(row["case"], row["candidates"][method]) for row in results]
        for method in METHODS
    ]


def paired_summary(results):
    baseline, _, hybrid = score_group(results)
    pairs = list(zip(baseline, hybrid, strict=True))
    gains = sum(not before and after for before, after in pairs)
    losses = sum(before and not after for before, after in pairs)
    n = gains + losses
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    rng = random.Random(404)
    deltas = []
    for _ in range(10_000):
        draws = rng.choices(pairs, k=len(pairs))
        deltas.append(sum(after - before for before, after in draws) / len(draws))
    deltas.sort()
    return gains, losses, p, deltas[250], deltas[9749]


def evaluate_generation(db, embeddings, cases):
    client = rag.ChatClient()
    results = []
    for case in cases:
        if case["split"] != "test" or (
            case["group"] not in {"unsupported", "partial"} and case["id"] not in GENERATION_SAMPLE
        ):
            continue
        question = case["question"]
        expected = set(case["expected"])
        baseline = baseline_plan(db, embeddings, question, rag.TOP_K)
        hybrid = rag.plan_retrieval(db, embeddings, question)
        for method, plan in zip(GENERATION_METHODS, (baseline, hybrid, hybrid), strict=True):
            answer, sources = rag.respond_to_parts(plan, client, verify=method == "Verified hybrid")
            cited = sorted(row["source_id"] for row in sources)
            if not expected:
                passed = answer == rag.NO_ANSWER and not cited
            else:
                passed = bool(cited) and set(cited) == expected
                if case["group"] == "partial":
                    passed = passed and "\nUnanswered: " in answer
            print(f"{case['id']} {method}: {'PASS' if passed else 'FAIL'}", file=sys.stderr, flush=True)
            results.append({
                "case": case, "method": method, "pass": passed, "answer": answer, "cited": cited,
            })
    return results


def markdown(retrieval, generation):
    lines = [
        "# Advanced RAG benchmark results", "",
        "The scores count successful questions. Unsupported retrieval scores count empty contexts.", "",
        "| Split and condition | Budget | Baseline | Split | Hybrid | Hybrid relative gain |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    combined = {"compound", "three-part"}
    groups = [
        ("test", combined, "Original benchmark · all compound"),
        ("test", {"compound"}, "Original benchmark · two questions"),
        ("test", {"three-part"}, "Original benchmark · three questions"),
        ("test", {"single"}, "Original benchmark · single policy"),
        ("test", {"unsupported"}, "Original benchmark · unsupported"),
        ("test", {"partial"}, "Original benchmark · known evidence in mixed requests"),
        ("confirm", combined, "Follow-up benchmark · all compound"),
        ("confirm", {"compound"}, "Follow-up benchmark · two questions"),
        ("confirm", {"three-part"}, "Follow-up benchmark · three questions"),
    ]
    for split, categories, title in groups:
        for budget in BUDGETS:
            rows = group_results(retrieval, split, categories, budget)
            totals = [sum(values) for values in score_group(rows)]
            counts = " | ".join(f"{count}/{len(rows)}" for count in totals)
            relative = f"{totals[-1] / totals[0] - 1:+.1%}" if totals[0] else "—"
            lines.append(f"| {title} | {budget} | {counts} | {relative} |")
    lines += ["", "## Paired comparison at K=3", ""]
    for split, label in (("test", "Original benchmark"), ("confirm", "Follow-up benchmark")):
        rows = group_results(retrieval, split, combined, rag.TOP_K)
        gains, losses, p, lower, upper = paired_summary(rows)
        lines.append(
            f"- {label} · {gains} changed from fail to pass and {losses} from pass to fail. Exact paired p = {p:.4f}. "
            f"95% question-bootstrap interval for the absolute change [{100 * lower:+.1f}, {100 * upper:+.1f}] points."
        )
    if generation:
        lines += ["", "## Live local generation at K=3", "",
                  "| Check | Baseline | Hybrid | Verified hybrid |", "|---|---:|---:|---:|"]
        for group, label in (
            ("compound", "Exact citation set"),
            ("unsupported", "Abstention with no citations"),
            ("partial", "Correct citation and explicit unanswered clause"),
        ):
            values = []
            for method in GENERATION_METHODS:
                scores = [row["pass"] for row in generation if row["case"]["group"] == group and row["method"] == method]
                values.append(f"{sum(scores)}/{len(scores)}")
            lines.append(f"| {label} | {' | '.join(values)} |")
    else:
        lines += ["", "Live generation was skipped for this run."]
    return "\n".join(lines) + "\n"


def write_result(path, content):
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(content, encoding="utf-8")
        pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Replay the Module 3 baseline and evaluate Module 4 retrieval.")
    parser.add_argument("--db", type=Path, default=rag.DEFAULT_DB)
    parser.add_argument("--generation", action="store_true", help="Also run the fixed live Qwen sample.")
    parser.add_argument("--output", type=Path, help="Write the generated Markdown report.")
    parser.add_argument("--json", type=Path, help="Save candidates and any live answers for audit.")
    args = parser.parse_args()

    cases = rag.read_jsonl(DATA)
    with closing(rag.open_index(args.db)) as db:
        embeddings = rag.Embeddings()
        embeddings.question = lru_cache(maxsize=256)(embeddings.question)
        retrieval = evaluate_retrieval(db, embeddings, cases)
        generation = evaluate_generation(db, embeddings, cases) if args.generation else []
    report = markdown(retrieval, generation)
    print(report, end="")
    if args.output:
        write_result(args.output, report)
    if args.json:
        write_result(
            args.json,
            json.dumps({"retrieval": retrieval, "generation": generation}, ensure_ascii=False, indent=2) + "\n",
        )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
