#!/usr/bin/env python3
"""Audit exported Sherlocking teams and compare sweep settings without model/GPU imports.

Usage:
    python prof_rec_colab/analyze_sherlocking_sweep.py
    python prof_rec_colab/analyze_sherlocking_sweep.py /path/to/sweep --rank-by mrr

Each direction is one evaluation. Hit@K means the actual collaborator occurs
in at least one of the first K TEAMS, not an individual-faculty ranking.
Runs are compared on their shared cases; all-case metrics are exported too.
Inputs are read only. Reports default to <sweep>/analysis/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


RUN_PATTERN = re.compile(r"lambda_([0-9p.]+)_gamma_([0-9p.]+)")
DEFAULT_SWEEP = Path(__file__).resolve().parent / "output_leave_one_out70_final_sweep"
RANK_METRICS = ("hit_at_1", "hit_at_5", "hit_at_10", "mrr", "exact_match_rate")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_equal(actual, expected, context):
    if isinstance(actual, (float, int)) and isinstance(expected, (float, int)):
        equal = math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
    else:
        equal = actual == expected
    if not equal:
        raise ValueError(f"{context}: calculated {actual!r}, saved {expected!r}")


def audit_case(folder, evaluation, lambda_value, gamma_value):
    """Recompute recovery from membership CSV, checking saved evaluation values."""
    case = folder.name
    if evaluation["case"] != case:
        raise ValueError(f"{folder}: evaluation case does not match directory")
    initiator = evaluation["initiator_id"]
    truth = set(evaluation["actual_collaborator_ids"]) - {initiator}
    if not truth or not evaluation.get("ground_truth_available"):
        raise ValueError(f"{folder}: missing evaluation ground truth")
    with (folder / "recommended_teams.csv").open(newline="", encoding="utf-8") as stream:
        teams = list(csv.DictReader(stream))
    if not teams:
        raise ValueError(f"{folder}: no exported teams")
    ranks, first_selected, seen_teams = {}, None, set()
    for rank, team in enumerate(teams, 1):
        check_equal(int(team["rank"]), rank, f"{case}: CSV rank")
        ids = team["professor_ids"].split(";")
        if initiator not in ids or len(ids) != len(set(ids)):
            raise ValueError(f"{case}: invalid team IDs at rank {rank}")
        selected = set(ids) - {initiator}
        key = frozenset(selected)
        if key in seen_teams:
            raise ValueError(f"{case}: duplicate exported team at rank {rank}")
        seen_teams.add(key)
        check_equal(len(selected), int(team["additional_count"]), f"{case}: team size")
        if rank == 1:
            first_selected = selected
        for professor in truth & selected:
            ranks.setdefault(professor, rank)
    first_rank = min(ranks.values(), default=None)
    hits = {f"hit_at_{k}": int(first_rank is not None and first_rank <= k)
            for k in (1, 5, 10)}
    reciprocal = 1 / first_rank if first_rank is not None else 0.0
    recall = len(first_selected & truth) / len(truth)
    for name, value in {**hits, "first_hit_reciprocal_rank": reciprocal,
                        "default_team_recall": recall}.items():
        check_equal(value, evaluation[name], f"{case}: {name}")
    calculated_ranks = {professor: ranks.get(professor) for professor in sorted(truth)}
    check_equal(calculated_ranks, evaluation["actual_collaborator_best_team_rank"],
                f"{case}: collaborator ranks")
    metadata = read_json(folder / "run_metadata.json")
    for name, value in (("lambda_network", lambda_value), ("gamma_team_cost", gamma_value)):
        check_equal(value, metadata[name], f"{case}: metadata {name}")
        if name in evaluation:
            check_equal(value, evaluation[name], f"{case}: evaluation {name}")
    # Hash inputs/settings that must be fixed for a meaningful sweep comparison.
    # Lambda/gamma are deliberately excluded; source-cluster selection can vary
    # between directions, but it must remain fixed across settings for one case.
    fixed = {"query": read_json(folder / "qwen_decomposed_query.json"),
             "truth": sorted(truth), "held_out_paper_id": evaluation["held_out_paper_id"],
             "paper_removed": evaluation["paper_removed"],
             "cluster_policy": evaluation.get("cluster_policy"),
             "search_engine": evaluation.get("search_engine")}
    for name in ("encoder_model", "objective_mode", "max_additional_professors",
                 "team_cost_exponent", "requirement_count", "initiator_only_scientific_score"):
        fixed[name] = metadata[name]
    fixed["calibration"] = {name: metadata["raw_similarity_calibration"].get(name)
                            for name in ("method", "rbf_beta", "low", "high")}
    fixed["brokerage_settings"] = metadata["brokerage_method"]
    fingerprint = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    first = teams[0]
    record = {"run": folder.parent.name, "case": case,
              "held_out_paper_id": evaluation["held_out_paper_id"],
              "initiator_id": initiator, "lambda_network": lambda_value,
              "gamma_team_cost": gamma_value, **hits,
              "first_hit_rank": first_rank, "mrr": reciprocal,
              "hit_anywhere": int(first_rank is not None),
              "default_team_recall": recall,
              # Empty recommendations contribute zero to macro precision.
              "default_team_precision": (len(first_selected & truth) / len(first_selected)
                                         if first_selected else 0.0),
              "exact_match": int(first_selected == truth),
              "true_positive_count": len(first_selected & truth),
              "additional_count": len(first_selected),
              "team_size": len(first_selected) + 1, "exported_team_count": len(teams),
              "paper_removed": bool(evaluation["paper_removed"]),
              "scientific_gain": float(first["scientific_score"]) - metadata["initiator_only_scientific_score"]}
    for name in ("scientific_score", "brokerage_score", "team_cost", "objective_score"):
        record[name] = float(first[name])
    return record, fingerprint


def load_run(folder):
    match = RUN_PATTERN.fullmatch(folder.name)
    lambda_value, gamma_value = (float(x.replace("p", ".")) for x in match.groups())
    cases, fingerprints = {}, {}
    selection_path = folder / "historical_cases.json"
    selection = read_json(selection_path) if selection_path.is_file() else None
    for completion in sorted(folder.glob("*/evaluation.json")):
        evaluation = read_json(completion)
        if selection is not None:
            pid = evaluation.get("held_out_paper_id")
            if pid not in selection:
                continue
            expected = {author[0] for author in selection[pid]["authors"]}
            observed = {evaluation.get("initiator_id"), *evaluation.get("actual_collaborator_ids", [])}
            if observed != expected:
                continue
        record, fingerprint = audit_case(completion.parent, evaluation,
                                         lambda_value, gamma_value)
        cases[record["case"]] = record
        fingerprints[record["case"]] = fingerprint
    summary_path = folder / "evaluation_summary.json"
    summary_matches = None
    if summary_path.exists():
        summary = read_json(summary_path)
        names = [row["case"] for row in summary]
        if len(names) != len(set(names)):
            raise ValueError(f"{summary_path}: duplicate cases")
        summary_matches = set(names) == set(cases)
    return {"name": folder.name, "lambda_network": lambda_value,
            "gamma_team_cost": gamma_value, "cases": cases, "fingerprints": fingerprints,
            "summary_matches_completion_markers": summary_matches,
            "skipped_papers": len(read_json(folder / "skipped_cases.json"))
                if (folder / "skipped_cases.json").exists() else None,
            "generation_failures": len(read_json(folder / "generation_failures.json"))
                if (folder / "generation_failures.json").exists() else None}


def summarize(run, case_names):
    records = [run["cases"][name] for name in sorted(case_names)]
    if not records:
        raise ValueError(f"{run['name']}: no cases to summarize")
    result = {"run": run["name"], "lambda_network": run["lambda_network"],
              "gamma_team_cost": run["gamma_team_cost"], "evaluations": len(records)}
    for k in (1, 5, 10):
        count = sum(r[f"hit_at_{k}"] for r in records)
        result[f"hit_at_{k}_count"] = count
        result[f"hit_at_{k}"] = count / len(records)
    result["hit_anywhere_count"] = sum(r["hit_anywhere"] for r in records)
    result["hit_anywhere"] = result["hit_anywhere_count"] / len(records)
    result["exact_match_count"] = sum(r["exact_match"] for r in records)
    result["exact_match_rate"] = result["exact_match_count"] / len(records)
    for name in ("mrr", "default_team_recall", "default_team_precision"):
        result[name] = statistics.mean(r[name] for r in records)
    for name in ("team_size", "additional_count", "exported_team_count", "scientific_score",
                 "brokerage_score", "team_cost", "objective_score", "scientific_gain"):
        result[f"mean_{name}"] = statistics.mean(r[name] for r in records)
    total_selected = sum(r["additional_count"] for r in records)
    result["micro_precision"] = (sum(r["true_positive_count"] for r in records) / total_selected
                                 if total_selected else 0.0)
    sizes = Counter(r["additional_count"] for r in records)
    for count in range(max(3, max(sizes)) + 1):
        result[f"additional_{count}_count"] = sizes[count]
    result["no_collaborator_rate"] = sizes[0] / len(records)
    papers = defaultdict(list)
    for record in records:
        papers[record["held_out_paper_id"]].append(record)
    complete = [directions for directions in papers.values() if len(directions) == 2]
    result["papers"] = len(papers)
    result["papers_with_both_directions"] = len(complete)
    for k in (1, 5, 10):
        either = sum(any(r[f"hit_at_{k}"] for r in directions) for directions in complete)
        both = sum(all(r[f"hit_at_{k}"] for r in directions) for directions in complete)
        result[f"paper_either_direction_hit_at_{k}_count"] = either
        result[f"paper_both_directions_hit_at_{k}_count"] = both
        result[f"paper_either_direction_hit_at_{k}"] = either / len(complete) if complete else None
        result[f"paper_both_directions_hit_at_{k}"] = both / len(complete) if complete else None
    result["all_target_papers_removed"] = all(r["paper_removed"] for r in records)
    return result


def compare_runs(runs, rank_by="hit_at_1"):
    if not runs or any(not run["cases"] for run in runs):
        raise ValueError("Every comparison run must have at least one completed evaluation")
    common = set.intersection(*(set(run["cases"]) for run in runs))
    union = set.union(*(set(run["cases"]) for run in runs))
    if not common:
        raise ValueError("No shared cases across runs; cannot rank settings fairly")
    reference = runs[0]
    for run in runs[1:]:
        for case in common:
            if run["fingerprints"][case] != reference["fingerprints"][case]:
                raise ValueError(f"{run['name']}/{case}: query, truth, or fixed settings differ "
                                 f"from {reference['name']}; comparison is confounded")
    summaries = [summarize(run, common) for run in runs]
    summaries.sort(key=lambda row: (-row[rank_by], -row["hit_at_1"], -row["mrr"],
                                   -row["hit_at_5"], -row["hit_at_10"],
                                   row["lambda_network"], row["gamma_team_cost"]))
    for rank, summary in enumerate(summaries, 1):
        summary["rank"] = rank
    baseline = next((run for run in runs if run["lambda_network"] == .25
                     and run["gamma_team_cost"] == .05), None)
    for summary in summaries:
        if baseline is None:
            break
        run = next(run for run in runs if run["name"] == summary["run"])
        wins = sum(run["cases"][c]["hit_at_1"] > baseline["cases"][c]["hit_at_1"] for c in common)
        losses = sum(run["cases"][c]["hit_at_1"] < baseline["cases"][c]["hit_at_1"] for c in common)
        summary.update(baseline_top1_wins=wins, baseline_top1_losses=losses,
                       baseline_top1_ties=len(common)-wins-losses,
                       baseline_top1_delta=(wins-losses)/len(common))
    return summaries, common, union


def render_report(summaries, runs, common, union, rank_by):
    lines = [f"Sherlocking sweep: {len(runs)} settings; ranked by {rank_by}",
             f"Shared evaluations: {len(common)}; union: {len(union)}; "
             f"same case sets: {all(set(run['cases']) == common for run in runs)}",
             "Recovery recomputed from recommended_teams.csv and checked against evaluation.json.",
             "Query, ground truth, and recorded fixed settings agree across compared cases.",
             "Hit@K counts teams, not faculty. Team size includes the initiator.", "",
             "Rank  Lambda Gamma   Top1 (hits)     Top5     Top10      MRR    Exact    Anywhere  Team size  Empty",
             "----  ------ -----  -------------  -------  -------  -------  -------  --------  ---------  ------"]
    for s in summaries:
        lines.append(f"{s['rank']:>4}  {s['lambda_network']:>6g} {s['gamma_team_cost']:>5g}  "
                     f"{s['hit_at_1']:>6.2%} ({s['hit_at_1_count']:>3}/{s['evaluations']})  "
                     f"{s['hit_at_5']:>7.2%}  {s['hit_at_10']:>7.2%}  {s['mrr']:>7.4f}  "
                     f"{s['exact_match_rate']:>7.2%}  {s['hit_anywhere']:>8.2%}  "
                     f"{s['mean_team_size']:>9.3f}  {s['no_collaborator_rate']:>6.2%}")
    lines += ["", "Best settings by metric (including ties):"]
    for metric in RANK_METRICS:
        best = max(s[metric] for s in summaries)
        names = ", ".join(s["run"] for s in summaries if s[metric] == best)
        lines.append(f"  {metric}: {best:.6f} -- {names}")
    winner = summaries[0]
    if "baseline_top1_delta" in winner:
        lines += ["", "Rank-1 setting versus baseline lambda=0.25, gamma=0.05:",
                  f"  Top1 change: {100*winner['baseline_top1_delta']:+.2f} percentage points; "
                  f"paired wins/losses/ties: {winner['baseline_top1_wins']}/"
                  f"{winner['baseline_top1_losses']}/{winner['baseline_top1_ties']}."]
    lines += ["", "Per-run coverage and audit:"]
    for run in runs:
        lines.append(f"  {run['name']}: {len(run['cases'])} completed; "
                     f"skipped papers={run['skipped_papers']}; generation failures={run['generation_failures']}; "
                     f"summary case set agrees={run['summary_matches_completion_markers']}")
    lines += ["", "Rates are fractions in CSV/JSON. Macro precision treats empty recommendations as zero.",
              "Paper-level either/both-direction metrics use only papers with both directions completed.",
              "Objective scores use different weights across settings; select by recovery metrics.",
              "Best means best observed on this sweep, not an independent test estimate.",
              "The underlying evaluation retains its approximate-LOO/full-corpus cluster policy."]
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", nargs="?", type=Path, default=DEFAULT_SWEEP)
    parser.add_argument("--output-dir", type=Path, help="Default: <sweep_dir>/analysis")
    parser.add_argument("--rank-by", choices=RANK_METRICS, default="hit_at_1")
    args = parser.parse_args(argv)
    root = args.sweep_dir.resolve()
    folders = sorted(p for p in root.iterdir() if p.is_dir() and RUN_PATTERN.fullmatch(p.name))
    if not folders:
        raise ValueError(f"No lambda_*_gamma_* run directories in {root}")
    runs = []
    for folder in folders:
        print(f"Auditing {folder.name} ...", file=sys.stderr, flush=True)
        run = load_run(folder)
        if run["cases"]:
            runs.append(run)
        else:
            print(f"WARNING: {folder.name} has no completed cases; excluded", file=sys.stderr)
    summaries, common, union = compare_runs(runs, args.rank_by)
    all_case_summaries = [summarize(run, run["cases"]) for run in runs]
    report = render_report(summaries, runs, common, union, args.rank_by)
    output = (args.output_dir or root / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "leaderboard.csv", summaries)
    write_csv(output / "all_cases_summary.csv", all_case_summaries)
    write_csv(output / "per_case.csv", [{**record, "in_shared_comparison": case in common}
              for run in runs for case, record in sorted(run["cases"].items())])
    (output / "report.txt").write_text(report, encoding="utf-8")
    payload = {"sweep_dir": str(root), "rank_by": args.rank_by,
               "shared_evaluations": len(common), "union_evaluations": len(union),
               "leaderboard": summaries, "all_cases_summary": all_case_summaries,
               "run_audits": [{key: value for key, value in run.items()
                               if key not in ("cases", "fingerprints")} for run in runs]}
    (output / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report)
    print(f"Reports written to {output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Analysis failed: {exc}") from exc
