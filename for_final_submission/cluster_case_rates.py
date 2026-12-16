#!/usr/bin/env python3
"""Recompute source/target cluster compatibility on a fixed saved case cohort.

Uses cached query embeddings and the same source-cluster formula as the fast
historical pipeline. Runs no language models, retrieval, or team searches.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
REFERENCE = BASE / "output_leave_one_out70_final_sweep"
MODEL = "Qwen/Qwen3-Embedding-0.6B"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cache_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def project_vector(query, cache_dir):
    texts = [r["description"] for r in query["requirements"]] + [query["abstract"].strip()]
    key = cache_key({"version": 1, "model": MODEL, "role": "query", "texts": texts})
    path = cache_dir / f"{key}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved query embedding: {path}")
    vectors = np.load(path, allow_pickle=False)
    if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-2, rtol=0)):
        raise ValueError(f"Invalid saved query embeddings: {path}")
    # FastCorpus.retrieve first converts vectors to float32, then normalizes
    # the project vector in float64 when choosing its source cluster.
    vector = vectors[-1].astype(np.float32).astype(np.float64)
    return vector / np.linalg.norm(vector)


def leave_one_out_counts(counts, paper_cluster):
    result = counts.copy()
    if paper_cluster is not None:
        if result[paper_cluster] < 1:
            raise ValueError("Held-out paper missing from faculty's cluster counts")
        result[paper_cluster] -= 1
    return result


def primary_cluster(counts):
    return int(np.argmax(counts)) if counts.sum() > 0 else None


def source_cluster(counts, centers, vector):
    if counts.sum() <= 0:
        return None
    profile = counts / counts.sum()
    aligned = profile * np.maximum(centers @ vector, 0)
    return int(np.argmax(aligned if aligned.sum() > 1e-10 else profile))


def write_csv(path, records):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-n", type=int, required=True)
    parser.add_argument("--reference-case-rates", type=Path,
                        default=REFERENCE / "analysis/cutoffs/case_rates.csv")
    parser.add_argument("--reference-run", type=Path, default=REFERENCE / "lambda_0_gamma_0p03")
    parser.add_argument("--query-cache", type=Path,
                        default=BASE / "embedding_cache/sherlocking_final_runtime_v1/queries")
    parser.add_argument("--authorships", type=Path, default=BASE / "data/authorships.csv")
    args = parser.parse_args()
    manifest = read_json(args.clusters / "manifest.json")
    if (manifest.get("status") != "complete" or manifest.get("model") != MODEL
            or manifest.get("requested_clusters") != args.expected_n
            or manifest.get("n_eig") != args.expected_n):
        raise ValueError("Clustering manifest does not match the requested model/N_EIG/N_CLUSTERS")
    with (args.clusters / "paper_clusters.jsonl").open(encoding="utf-8") as stream:
        assignments = [json.loads(line) for line in stream if line.strip()]
    labels = {r["paper_id"]: int(r["cluster_id"]) for r in assignments}
    if len(labels) != len(assignments) or len(labels) != manifest["document_count"]:
        raise ValueError("Cluster assignment count disagrees with manifest")
    centers = np.load(args.clusters / "centroids.npy", allow_pickle=False).astype(np.float64)
    k = manifest["actual_clusters"]
    if centers.shape != (k, manifest["embedding_dimension"]) or not np.isfinite(centers).all():
        raise ValueError("Invalid cluster centroids")
    if any(c < 0 or c >= k for c in labels.values()):
        raise ValueError("Cluster ID out of bounds")
    counts = defaultdict(lambda: np.zeros(k, dtype=np.float64))
    author_papers = defaultdict(set)
    for r in read_csv(args.authorships):
        paper, author = r["paper_id"], r["author_id"]
        if paper in labels:
            counts[author][labels[paper]] += 1
            author_papers[author].add(paper)
    cohort = read_csv(args.reference_case_rates)
    if not cohort or len({r["case"] for r in cohort}) != len(cohort):
        raise ValueError("Reference cohort is empty or contains duplicate directions")
    output, vectors, checked_reference = [], {}, False
    for row in cohort:
        folder = args.reference_run / row["case"]
        evaluation = read_json(folder / "evaluation.json")
        query = read_json(folder / "qwen_decomposed_query.json")
        metadata = read_json(folder / "run_metadata.json")
        initiator = evaluation["initiator_id"]
        partners = set(evaluation["actual_collaborator_ids"]) - {initiator}
        if len(partners) != 1:
            raise ValueError(f"{row['case']}: expected exactly one actual collaborator")
        target = partners.pop()
        paper = evaluation["held_out_paper_id"]
        if (paper != row["paper_id"] or {initiator, target} != {row["faculty_id_a"], row["faculty_id_b"]}
                or query["initiator_id"] != initiator or metadata["encoder_model"] != MODEL):
            raise ValueError(f"{row['case']}: reference inputs disagree")
        if not checked_reference:
            # Verify that changing the clustering keeps the same document corpus.
            saved_ids = {r["paper_id"] for r in read_json(folder / "paper_topic_assignments.json")}
            if evaluation["paper_removed"]:
                saved_ids.add(paper)
            if saved_ids != labels.keys():
                raise ValueError("New clustering uses a different paper corpus from the saved run")
            checked_reference = True
        if evaluation["paper_removed"]:
            if paper not in author_papers[initiator] or paper not in author_papers[target]:
                raise ValueError(f"{row['case']}: held-out paper missing from target authorships")
            removed = labels[paper]
        else:
            removed = None
        own = leave_one_out_counts(counts[initiator], removed)
        other = leave_one_out_counts(counts[target], removed)
        if paper not in vectors:
            vectors[paper] = project_vector(query, args.query_cache)
        vector = vectors[paper]
        if vector.shape != (centers.shape[1],):
            raise ValueError("Query/centroid embedding dimensions differ")
        source = source_cluster(own, centers, vector)
        primary = primary_cluster(other)
        output.append({**row, "source_cluster": source, "target_primary_cluster": primary,
                       "target_passes_broker_source_rule": source is not None and primary == source})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "case_rates.csv", output)
    cutoff_rows = []
    for cutoff in (.3, .2, .15, .1, .075, .05, .025, .02, .01, .005):
        chosen = [r for r in output if r["same_unit"].lower() == "false"
                  and float(r["max_cross_unit_collaboration_rate_pct"]) < cutoff]
        passed = sum(r["target_passes_broker_source_rule"] for r in chosen)
        cutoff_rows.append(dict(cutoff_pct=cutoff, directions=len(chosen),
                                papers=len({r["paper_id"] for r in chosen}),
                                target_passes_broker_source_rule=passed,
                                target_fails_broker_source_rule=len(chosen)-passed,
                                target_pass_rate=passed/len(chosen) if chosen else None))
    write_csv(args.output_dir / "cluster_case_coverage.csv", cutoff_rows)
    passed = sum(r["target_passes_broker_source_rule"] for r in output)
    summary = dict(n_eig=manifest["n_eig"], requested_clusters=manifest["requested_clusters"],
                   actual_clusters=k, directions=len(output),
                   target_passes_broker_source_rule=passed,
                   target_fails_broker_source_rule=len(output)-passed,
                   reference_case_rates=str(args.reference_case_rates.resolve()),
                   reference_run=str(args.reference_run.resolve()),
                   cluster_manifest=str((args.clusters / "manifest.json").resolve()),
                   scope="Source-cluster eligibility only; no recommendation recovery rerun")
    (args.output_dir / "cluster_case_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"N={args.expected_n}, actual clusters={k}: target passes in {passed}/{len(output)} directions")
    print(f"Wrote {args.output_dir / 'case_rates.csv'}")


if __name__ == "__main__":
    main()
