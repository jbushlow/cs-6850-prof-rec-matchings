#!/usr/bin/env python3
"""Compare saved sweep results on nested academic-unit rarity cutoffs.

Uses the actual evaluated faculty pairs, not the current historical-case file.
Cutoffs are percentage units and exclusive, matching the selection generator.
No model runs or input changes. Outputs default to <sweep>/analysis/cutoffs/.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from analyze_sherlocking_sweep import (
    DEFAULT_SWEEP, RUN_PATTERN, compare_runs, load_run, read_json,
)

BASE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    if records:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", nargs="?", type=Path, default=DEFAULT_SWEEP)
    parser.add_argument("--selection-dir", type=Path, default=BASE / "get_collabs_to_remove")
    parser.add_argument("--nodes", type=Path, default=BASE / "data/nodes.csv")
    parser.add_argument("--authorships", type=Path, default=BASE / "data/authorships.csv")
    parser.add_argument("--clusters", type=Path, default=BASE / "embedding_cache" /
                        "Qwen3-Embedding-0.6B/paper_retrieval_v1/" /
                        "topic_clusters_ncut_eig70_all/paper_clusters.jsonl")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cutoffs", type=float, nargs="+",
                        default=[.3, .2, .15, .1, .075, .05, .025, .02, .01, .005])
    args = parser.parse_args()
    if any(not 0 < c <= .3 for c in args.cutoffs):
        parser.error("Cutoffs must be in (0, 0.3] for the supplied exhaustive pair audit")
    selection = args.selection_dir
    mapping = {r["raw_department_labels"]: json.loads(r["academic_units"])
               for r in rows(selection / "academic_unit_mapping_0p3.csv")}
    units = {r["faculty_id"]: mapping[r["departments"]] for r in rows(args.nodes)}
    stats = {tuple(sorted((r["academic_unit_a"], r["academic_unit_b"]))): r
             for r in rows(selection / "academic_unit_stats_0p3.csv")}
    runs = [load_run(folder) for folder in sorted(args.sweep.iterdir())
            if folder.is_dir() and RUN_PATTERN.fullmatch(folder.name)]
    original, common, _ = compare_runs(runs)
    reference = runs[0]
    with args.clusters.open(encoding="utf-8") as stream:
        labels = {r["paper_id"]: r["cluster_id"] for r in map(json.loads, stream)}
    counts = defaultdict(Counter)
    for r in rows(args.authorships):
        if r["paper_id"] in labels:
            counts[r["author_id"]][labels[r["paper_id"]]] += 1
    case_audit = []
    for case in sorted(common):
        folder = args.sweep / reference["name"] / case
        evaluation = read_json(folder / "evaluation.json")
        if not case_audit:
            exported = {r["paper_id"]: r["cluster_id"]
                        for r in read_json(folder / "paper_topic_assignments.json")}
            expected = dict(labels)
            if evaluation["paper_removed"]:
                expected.pop(evaluation["held_out_paper_id"], None)
            if exported != expected:
                raise ValueError("Cluster cache differs from saved evaluation corpus")
        ids = sorted({evaluation["initiator_id"], *evaluation["actual_collaborator_ids"]})
        if len(ids) != 2:
            raise ValueError(f"{case}: expected a two-faculty target")
        if not all(units[i] for i in ids):
            raise ValueError(f"{case}: missing academic units")
        combinations = {tuple(sorted((u, v))) for u in units[ids[0]] for v in units[ids[1]]}
        same = any(u == v for u, v in combinations)
        rate = max(float(stats[p]["active_collaboration_rate_pct"]) for p in combinations)
        target = next(i for i in ids if i != evaluation["initiator_id"])
        target_counts = counts[target].copy()
        if evaluation["paper_removed"] and evaluation["held_out_paper_id"] in labels:
            target_counts[labels[evaluation["held_out_paper_id"]]] -= 1
        primary = (min(target_counts, key=lambda c: (-target_counts[c], c))
                   if target_counts and max(target_counts.values()) > 0 else None)
        source = read_json(folder / "run_metadata.json")["brokerage_method"]["source_cluster"]
        case_audit.append(dict(case=case, paper_id=evaluation["held_out_paper_id"],
                               faculty_id_a=ids[0], faculty_id_b=ids[1],
                               academic_units_a=json.dumps(units[ids[0]]),
                               academic_units_b=json.dumps(units[ids[1]]),
                               same_unit=same, max_cross_unit_collaboration_rate_pct=rate,
                               passes_current_0p3_rule=not same and rate < .3,
                               source_cluster=source, target_primary_cluster=primary,
                               target_passes_broker_source_rule=source is not None and primary == source))
    audit = {r["case"]: r for r in case_audit}
    directions_by_paper = Counter(r["paper_id"] for r in case_audit)
    if any(n != 2 for n in directions_by_paper.values()):
        raise ValueError("Expected both saved directions for each shared paper")
    # Check the affiliation/rate join independently against the exhaustive audit.
    exhaustive = rows(selection / "academic_unit_pair_cases_0p3.csv")
    pair_rates = {(r["paper_id"], tuple(sorted((r["faculty_id_a"], r["faculty_id_b"])))):
                  float(r["max_cross_unit_collaboration_rate_pct"]) for r in exhaustive}
    evaluated_pairs = set()
    for r in case_audit:
        key = (r["paper_id"], (r["faculty_id_a"], r["faculty_id_b"]))
        evaluated_pairs.add(key)
        if r["passes_current_0p3_rule"]:
            if key not in pair_rates or abs(pair_rates[key] - r["max_cross_unit_collaboration_rate_pct"]) > 1e-12:
                raise ValueError(f"Pair audit disagrees for {r['case']}")
    leaderboard, coverage = [], []
    lines = ["Academic-unit cutoff sensitivity of the saved sweep",
             f"Original shared evaluations: {len(common)}; settings: {len(runs)}.",
             "Saved team memberships and recovery metrics audited for every setting.",
             "All cross-affiliation unit combinations must have rate strictly below cutoff.",
             "Cutoffs are percentages: 0.1 means 0.1%, not 10%.",
             "Rankings use Hit@1, breaking ties by MRR, Hit@5, Hit@10, lambda, gamma.",
             "Both directions are retained together; directions of a paper are not independent.",
             "Hit@K is measured over exported teams, not individual faculty.", "",
             f"Current 0.3% rule rejects {sum(not r['passes_current_0p3_rule'] for r in case_audit)} "
             "saved directions. See case_rates.csv for the actual rates.",
             f"Actual target fails the broker source-cluster rule in "
             f"{sum(not r['target_passes_broker_source_rule'] for r in case_audit)}/{len(common)} directions.",
             "Such a target cannot itself earn the new-link brokerage reward; it may still improve science.", ""]
    for cutoff in sorted(set(args.cutoffs), reverse=True):
        eligible = {case for case in common if not audit[case]["same_unit"]
                    and audit[case]["max_cross_unit_collaboration_rate_pct"] < cutoff}
        # Regenerating the selection can choose a different representative pair
        # on multi-faculty papers. Count its missing results separately.
        regenerated = {}
        for r in exhaustive:
            if float(r["max_cross_unit_collaboration_rate_pct"]) < cutoff:
                pair = tuple(sorted((r["faculty_id_a"], r["faculty_id_b"])))
                pid = r["paper_id"]
                regenerated[pid] = min(regenerated.get(pid, pair), pair)
        missing = sum((pid, pair) not in evaluated_pairs for pid, pair in regenerated.items())
        coverage.append(dict(cutoff_pct=cutoff, evaluated_papers=len(eligible) // 2,
                             evaluated_directions=len(eligible),
                             target_fails_broker_source_rule=sum(
                                 not audit[c]['target_passes_broker_source_rule'] for c in eligible),
                             regenerated_selected_papers=len(regenerated),
                             regenerated_pairs_without_saved_evaluation=missing))
        lines.append(f"Cutoff <{cutoff:g}%: {len(eligible)} directions; {len(eligible)//2} papers")
        if not eligible:
            lines.append("  No saved evaluations at this cutoff.\n")
            continue
        filtered = [{**run, "cases": {c: run["cases"][c] for c in eligible},
                     "fingerprints": {c: run["fingerprints"][c] for c in eligible}} for run in runs]
        summaries, _, _ = compare_runs(filtered)
        for summary in summaries:
            leaderboard.append({"cutoff_pct": cutoff, **summary})
            lines.append(f"  {summary['rank']:2}. lambda={summary['lambda_network']:g}, "
                         f"gamma={summary['gamma_team_cost']:g}: "
                         f"Hit@1={summary['hit_at_1']:.2%} ({summary['hit_at_1_count']}/{len(eligible)}), "
                         f"Hit@5={summary['hit_at_5']:.2%}, Hit@10={summary['hit_at_10']:.2%}, "
                         f"MRR={summary['mrr']:.4f}")
        lines.append("")
    # Preserve the original, unfiltered summary for a reproducible reference.
    for summary in original:
        leaderboard.append({"cutoff_pct": "original_unfiltered", **summary})
    lines += ["These are nested subsets of completed evaluations, not newly generated datasets.",
              "Regeneration may select other faculty pairs; missing/previously skipped papers need new runs.",
              "coverage.csv counts regenerated representatives without saved evaluations.",
              "Small-cutoff results have few papers; this is exploratory parameter selection."]
    output = args.output_dir or args.sweep / "analysis/cutoffs"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "leaderboard.csv", leaderboard)
    write_csv(output / "case_rates.csv", case_audit)
    write_csv(output / "coverage.csv", coverage)
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved cutoff analysis to {output}")
    print("\n".join(lines[:13]))


if __name__ == "__main__":
    main()
