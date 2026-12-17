#!/usr/bin/env python3
"""Run Sherlocking against a frozen pre-cutoff graph; analysis is separate.

python run_sherlocking_temporal.py --cutoff 2026-01-01 --until 2027-01-01 --prepare-only
python run_sherlocking_temporal.py --cutoff 2026-01-01 --until 2027-01-01
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, timedelta
from pathlib import Path

from analyze_sherlocking_temporal import input_artifact_digest
from sherlocking_temporal_cache import cached_retrieval
from sherlocking_temporal_data import (
    BASE_DIR, QUERY_COHORTS, build_experiment, digest, export_inputs, faculty_metadata,
    publication_date, read_inputs, write_json,
)


def initialize_worker(corpus, snapshot, projects, requirements, vectors, config, retrieval_options=None):
    import torch
    import sherlocking_leave_one_out_final as sherlock

    global _RUNTIME
    configure(sherlock, config)
    torch.cuda.set_device(corpus.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _RUNTIME = (corpus, snapshot, projects, requirements, vectors, config, retrieval_options)


def configure(sherlock, config):
    sherlock.GPU_DEVICE = config["device"]
    sherlock.SIMILARITY_TRANSFORM = "rbf"
    sherlock.RBF_BETA = config["rbf_beta"]
    sherlock.EVIDENCE_LABEL_THRESHOLD = None
    sherlock.EVIDENCE_LABEL_RAW_COSINE = config["label_raw_cosine"]
    sherlock.FAST_LOO_ACTIVE = False  # NCUT must match the historical corpus exactly.


def evaluate_paper(pid):
    import sherlocking_leave_one_out_final as sherlock

    corpus, snapshot, projects, requirements, vectors, config, retrieval_options = _RUNTIME
    started = time.perf_counter()
    project = projects[pid]
    retrieval = cached_retrieval(corpus, vectors[pid], retrieval_options)
    graph = sherlock.make_collaboration_graph(snapshot)
    rows = []
    for initiator in project["author_ids"]:
        query = {"title": project["title"], "abstract": project["abstract"],
                 "initiator_id": initiator, "requirements": requirements[pid]["requirements"]}
        prepared = corpus.prepare(snapshot, graph, query, retrieval)
        artifacts = sherlock.recommend(snapshot, query,
            encoder=sherlock.TextEncoder(model=sherlock.QWEN_MODEL, device=str(corpus.device)),
            max_additional=config["max_additional"], lambda_network=config["lambda_network"],
            gamma_team_cost=config["gamma_team_cost"], team_cost_exponent=config["team_cost_exponent"],
            objective_mode="combined", restarts=config["restarts"], top_r=config["top_r"],
            max_rounds=config["max_rounds"], n_teams=1, seed=config["seed"], _prepared=prepared)
        rows.append({"initiator_id": initiator,
                     "actual_collaborator_ids": [p for p in project["author_ids"] if p != initiator],
                     "default_team": artifacts["result"]["selected_default_team"]})
        del artifacts, prepared
        for method in (sherlock.Objective.science, sherlock.Objective.network, sherlock.Objective.cost,
                       sherlock.Objective.combined, sherlock.Objective.value):
            method.cache_clear()
    del retrieval, graph
    gc.collect()
    return {"paper_id": pid, "requirements": requirements[pid]["requirements"],
            "queries": rows, "elapsed_seconds": round(time.perf_counter() - started, 2)}


def ensure_historical_clusters(sherlock, snapshot, output, config, cache_root=None):
    import cluster_ncut_abstracts as ncut

    by_id = {p["id"]: p for prof in snapshot["professors"] for p in prof["papers"]}
    ids = sorted(by_id)
    fingerprint = ncut.fingerprint_documents((pid, hashlib.sha256(
        f"{by_id[pid].get('title') or ''}. {by_id[pid].get('abstract') or ''}".strip(" .").encode()
    ).hexdigest()) for pid in ids)
    output = Path(output)
    source_hash = hashlib.sha256((BASE_DIR / "cluster_ncut_abstracts.py").read_bytes()).hexdigest()
    provenance = {"historical_document_fingerprint": fingerprint,
                  "n_clusters": config["n_clusters"], "n_eig": config["n_clusters"],
                  "source_code_sha256": source_hash, "embedding_model": sherlock.QWEN_MODEL}
    legacy_provenance = dict(provenance)
    embedding_manifest = json.loads((sherlock.EMBEDDING_CACHE_DIR / "manifest.json").read_text())
    provenance["embedding_manifest_sha256"] = digest(embedding_manifest)
    alias = output / "historical_ncut"
    folder = (Path(cache_root) / "temporal_ncut" / digest(provenance)).resolve() if cache_root else alias

    def reusable(candidate, expected):
        try:
            marker = json.loads((candidate / "temporal_provenance.json").read_text())
            manifest = json.loads((candidate / "manifest.json").read_text())
            return (marker == expected and manifest.get("status") == "complete"
                    and manifest.get("document_fingerprint_sha256") == fingerprint
                    and manifest.get("document_count") == len(ids)
                    and manifest.get("model") == sherlock.QWEN_MODEL
                    and manifest.get("source_embedding_fingerprint_sha256") ==
                        embedding_manifest.get("source_fingerprint_sha256")
                    and all((candidate / name).is_file() for name in (
                        "paper_clusters.jsonl", "centroids.npy", "spectral_embeddings.npy")))
        except (OSError, ValueError):
            return False

    folder.parent.mkdir(parents=True, exist_ok=True)
    with folder.with_name(folder.name + ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Waiting for shared historical NCUT cache: {folder}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        if not reusable(folder, provenance):
            # Preserve matching historical NCUT created by the earlier runner.
            if (cache_root and not folder.exists() and
                    (reusable(alias, provenance) or reusable(alias, legacy_provenance))):
                shutil.copytree(alias, folder)
            else:
                ncut.EMBEDDING_CACHE_DIR = sherlock.EMBEDDING_CACHE_DIR
                ncut.OUTPUT_DIR = folder
                ncut.N_CLUSTERS = ncut.N_EIG = config["n_clusters"]
                ncut.DEVICE = "cuda"
                ncut.OVERWRITE = True
                ncut.run(paper_ids=ids)
            write_json(folder / "temporal_provenance.json", provenance)
        else:
            print(f"Reusing historical-only NCUT: {folder}", flush=True)
    if cache_root and (alias.is_symlink() or not alias.exists()):
        alias.unlink(missing_ok=True)
        alias.symlink_to(os.path.relpath(folder, output), target_is_directory=True)
    return folder


def execute(args, *, inputs=None, precomputed_queries=None):
    output = args.output_dir.resolve()
    print(f"Preparing frozen snapshot: papers before {args.cutoff}; queries before {args.until}", flush=True)
    data, papers = inputs if inputs is not None else read_inputs(args.data_dir)
    experiment = build_experiment(data, papers, args.cutoff, args.until, args.cohort)
    snapshot, projects = experiment["snapshot"], experiment["projects"]
    if not projects:
        raise ValueError("No eligible abstracts in the requested period")
    if not experiment["summary"]["historical_scoring_papers"]:
        raise ValueError("No dated historical paper evidence before cutoff")
    config = {"engine": "frozen_temporal_sherlocking_v1", "lambda_network": args.lambda_network,
              "gamma_team_cost": args.gamma_team_cost, "max_additional": 3,
              "team_cost_exponent": 1.5, "objective_mode": "combined", "restarts": 30,
              "top_r": 4, "max_rounds": 12, "seed": 42, "rbf_beta": 2.0,
              "label_raw_cosine": 0.60, "device": args.device, "n_clusters": args.n_clusters,
              "query_cohort": args.cohort,
              "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
              "generative_model": "Qwen/Qwen3-4B",
              "embedding_cache": str(args.embedding_cache.resolve()),
              "source_code_hashes": {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
                  for name in ("sherlocking_leave_one_out_final.py", "qwen_requirements.py",
                      "faculty_data.py", "cluster_ncut_abstracts.py", "sherlocking_temporal_data.py",
                      "run_sherlocking_temporal.py", "sherlocking_temporal_cache.py")}}
    signature = digest({"config": config, "snapshot": snapshot, "projects": projects})
    export_inputs(output, experiment)
    manifest_path = output / "run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    manifest = {"status": "prepared", "experiment_signature": signature, "config": config,
                "input_artifact_digest": input_artifact_digest(output),
                "project_ids": sorted(projects),
                "project_initiators": {p: v["author_ids"] for p, v in projects.items()},
                "paper_signatures": {}, "completed_paper_ids": []}
    # Preparing an identical run should not erase an already completed manifest.
    if args.prepare_only and previous.get("experiment_signature") == signature:
        manifest = previous
    write_json(manifest_path, manifest)
    print(json.dumps(experiment["summary"], indent=2), flush=True)
    if args.prepare_only:
        print(f"Inputs prepared without model inference: {output}", flush=True)
        return

    import torch
    import torch.multiprocessing  # CUDA IPC reducers for spawned workers.
    import sherlocking_leave_one_out_final as sherlock

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Inputs are prepared; run inference on the GPU host.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("The existing fast Sherlocking engine requires a CUDA device")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure(sherlock, config)
    sherlock.SEED = config["seed"]
    sherlock.EMBEDDING_CACHE_DIR = args.embedding_cache.resolve()
    # Safe to reuse content-validated requirement/query caches from LOO runs.
    sherlock.FAST_CACHE_DIR = args.cache_dir.resolve()
    sherlock.PRECOMPUTED_TOPIC_CLUSTERS_DIR = ensure_historical_clusters(
        sherlock, snapshot, output, config, cache_root=args.cache_dir.resolve())
    manifest["historical_ncut_dir"] = str(sherlock.PRECOMPUTED_TOPIC_CLUSTERS_DIR)
    # A refit or replaced embedding cache must invalidate prior recommendations,
    # even when the selected paper IDs and text are unchanged.
    manifest["inference_signature"] = digest({
        "experiment": signature,
        "embedding_manifest": json.loads((sherlock.EMBEDDING_CACHE_DIR / "manifest.json").read_text()),
        "historical_ncut_artifacts": {name: hashlib.sha256(
            (sherlock.PRECOMPUTED_TOPIC_CLUSTERS_DIR / name).read_bytes()).hexdigest()
            for name in ("manifest.json", "paper_clusters.jsonl", "centroids.npy")}})
    manifest["status"] = "running"
    write_json(manifest_path, manifest)
    if precomputed_queries is None:
        requirements, failures = sherlock.prepare_requirement_cache(projects, device)
        vectors = sherlock.prepare_query_cache(projects, requirements, device)
    else:
        ready, failed, embeddings = precomputed_queries
        requirements = {pid: ready[pid] for pid in projects if pid in ready}
        failures = {pid: failed[pid] for pid in projects if pid in failed}
        vectors = {pid: embeddings[pid] for pid in requirements}
    write_json(output / "generation_failures.json", failures)
    manifest["generation_failures"] = failures
    pending_ids = []
    for pid, requirement in requirements.items():
        vector_hash = hashlib.sha256(vectors[pid].tobytes()).hexdigest()
        paper_signature = digest({"inference": manifest["inference_signature"], "paper": pid,
                                  "requirements": requirement, "query_vectors_sha256": vector_hash})
        manifest["paper_signatures"][pid] = paper_signature
        path = output / "recommendations" / f"{pid}.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        if (record.get("run_signature") == paper_signature and
                record.get("experiment_signature") == signature):
            manifest["completed_paper_ids"].append(pid)
        else:
            pending_ids.append(pid)
    write_json(manifest_path, manifest)
    if pending_ids:
        # Independent Qwen document embeddings may come from the full export;
        # only historical rows enter retrieval, and NCUT validation stays exact.
        corpus = sherlock.FastCorpus(snapshot, device, embedding_cache_subset=True)
        retrieval_options = {"root": str(args.cache_dir.resolve() / "temporal_retrieval"),
            "rbf_beta": config["rbf_beta"],
            "namespace": digest({"historical_documents": corpus.manifest["document_fingerprint_sha256"],
                "embedding_manifest": json.loads((sherlock.EMBEDDING_CACHE_DIR / "manifest.json").read_text()),
                "retrieval_code": config["source_code_hashes"]["sherlocking_leave_one_out_final.py"],
                "cache_code": config["source_code_hashes"]["sherlocking_temporal_cache.py"],
                "rbf_beta": config["rbf_beta"], "label_raw_cosine": config["label_raw_cosine"],
                "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(device)})}
        manifest["retrieval_cache"] = retrieval_options
        write_json(manifest_path, manifest)
        started = time.perf_counter()
        workers = min(args.workers, len(pending_ids))
        print(f"{len(pending_ids)} papers pending; {workers} concurrent paper workers", flush=True)
        pool = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"), initializer=initialize_worker,
            initargs=(corpus, snapshot, projects, requirements, vectors, config, retrieval_options))
        iterator = iter(pending_ids)
        pending = {}
        try:
            for _ in range(workers):
                pid = next(iterator, None)
                if pid is not None:
                    pending[pool.submit(evaluate_paper, pid)] = pid
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not done:
                    print(f"Progress: {len(manifest['completed_paper_ids'])}/{len(projects)} papers; "
                          f"{len(pending)} in flight", flush=True)
                for future in done:
                    pid = pending.pop(future)
                    record = future.result()
                    record.update(experiment_signature=signature,
                                  run_signature=manifest["paper_signatures"][pid])
                    write_json(output / "recommendations" / f"{pid}.json", record)
                    manifest["completed_paper_ids"].append(pid)
                    manifest["completed_paper_ids"].sort()
                    write_json(manifest_path, manifest)
                    print(f"{pid}: {len(record['queries'])} initiators; "
                          f"{len(manifest['completed_paper_ids'])}/{len(projects)} papers; "
                          f"elapsed {(time.perf_counter() - started)/60:.1f} min", flush=True)
                    next_pid = next(iterator, None)
                    if next_pid is not None:
                        pending[pool.submit(evaluate_paper, next_pid)] = next_pid
        except BaseException:
            manifest["status"] = "interrupted"
            write_json(manifest_path, manifest)
            for future in pending:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    manifest["status"] = "complete" if len(manifest["completed_paper_ids"]) == len(projects) else "incomplete"
    write_json(manifest_path, manifest)
    if manifest["status"] != "complete":
        raise RuntimeError("Some abstracts failed requirement generation. See generation_failures.json; rerun to retry.")
    print(f"Finished. Analyze separately: python {BASE_DIR / 'analyze_sherlocking_temporal.py'} --run-dir {output}")


def paper_date_groups(projects, papers):
    groups = defaultdict(list)
    for pid in projects:
        day = publication_date(papers[pid])
        if day is None:
            raise ValueError(f"{pid}: per-paper snapshots require an exact publication date")
        groups[day.isoformat()].append(pid)
    return {day: sorted(ids) for day, ids in sorted(groups.items())}


def execute_per_paper(args):
    """Share each strict pre-publication snapshot among targets on the same day."""
    if args.cohort != "all-abstracts":
        raise ValueError("Per-paper snapshots use --cohort all-abstracts (at least one roster faculty)")
    data, papers = read_inputs(args.data_dir)
    experiment = build_experiment(data, papers, args.cutoff, args.until, "all-abstracts")
    projects = experiment["projects"]
    if not projects:
        raise ValueError("No eligible abstract papers in the sample window")
    groups = paper_date_groups(projects, papers)
    output = args.output_dir.resolve()
    faculty = faculty_metadata(data)
    write_json(output / "faculty.json", faculty)
    manifest = {"snapshot_policy": "per-paper", "status": "prepared",
                "sample_start": args.cutoff.isoformat(), "until_exclusive": args.until.isoformat(),
                "query_cohort": "all-abstracts", "query_papers": len(projects),
                "directional_queries": sum(len(p["author_ids"]) for p in projects.values()),
                "distinct_snapshot_dates": len(groups), "date_groups": groups,
                "faculty_sha256": digest(faculty), "completed_dates": [], "incomplete_dates": [],
                "group_signatures": {}, "lambda_network": args.lambda_network,
                "gamma_team_cost": args.gamma_team_cost}
    manifest_path = output / "run_manifest.json"
    write_json(manifest_path, manifest)
    print(json.dumps({key: manifest[key] for key in (
        "snapshot_policy", "status", "sample_start", "until_exclusive", "query_cohort", "query_papers",
        "directional_queries", "distinct_snapshot_dates", "lambda_network", "gamma_team_cost")}, indent=2), flush=True)
    if args.prepare_only:
        print("Prepared sample plan only; no model loading, NCUT fitting or GPU use.", flush=True)
        return
    import torch
    import sherlocking_leave_one_out_final as sherlock

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no GPU run was started")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Per-paper inference requires a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sherlock.FAST_CACHE_DIR = args.cache_dir.resolve()
    sherlock.SEED = 42
    manifest["status"] = "running"
    write_json(manifest_path, manifest)
    # One generative/embedding-model lifetime for the entire sample pool.
    requirements, failures = sherlock.prepare_requirement_cache(projects, device)
    vectors = sherlock.prepare_query_cache(projects, requirements, device)
    write_json(output / "generation_failures.json", failures)
    for day in groups:
        child = argparse.Namespace(**vars(args))
        child.cutoff = date.fromisoformat(day)
        child.until = child.cutoff + timedelta(days=1)
        child.output_dir = output / "snapshots" / day
        child.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Snapshot {day}: {len(groups[day])} target papers; all evidence strictly before {day}", flush=True)
        try:
            execute(child, inputs=(data, papers), precomputed_queries=(requirements, failures, vectors))
        except RuntimeError:
            child_path = child.output_dir / "run_manifest.json"
            child_manifest = json.loads(child_path.read_text()) if child_path.is_file() else {}
            if child_manifest.get("status") != "incomplete":
                manifest["status"] = "interrupted"
                write_json(manifest_path, manifest)
                raise
            manifest["incomplete_dates"].append(day)
        else:
            manifest["completed_dates"].append(day)
        child_manifest = json.loads((child.output_dir / "run_manifest.json").read_text())
        if set(child_manifest["project_ids"]) != set(groups[day]):
            raise ValueError(f"Snapshot query coverage differs from selected sample on {day}")
        manifest["group_signatures"][day] = child_manifest["experiment_signature"]
        write_json(manifest_path, manifest)
        gc.collect()
        torch.cuda.empty_cache()
    manifest["status"] = "incomplete" if manifest["incomplete_dates"] else "complete"
    write_json(manifest_path, manifest)
    if manifest["status"] != "complete":
        raise RuntimeError("Some date groups are incomplete; rerun to retry failed requirements")
    print(f"Finished {len(projects)} papers. Analyze: python {BASE_DIR / 'analyze_sherlocking_temporal.py'} --run-dir {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--until", type=date.fromisoformat,
                        help="Exclusive end date; default January 1 following cutoff year")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--embedding-cache", type=Path,
        default=BASE_DIR / "embedding_cache/Qwen3-Embedding-0.6B/paper_retrieval_v1")
    parser.add_argument("--cache-dir", type=Path,
                        default=BASE_DIR / "embedding_cache/sherlocking_final_runtime_v1")
    parser.add_argument("--device", default=os.environ.get("SHERLOCK_DEVICE", "cuda:1"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SHERLOCK_CASE_WORKERS", "4")))
    parser.add_argument("--lambda-network", type=float, default=0.25)
    parser.add_argument("--gamma-team-cost", type=float, default=0.05)
    parser.add_argument("--n-clusters", type=int, default=70)
    parser.add_argument("--cohort", choices=QUERY_COHORTS, default="new-collaboration-abstracts",
                        help="Default: abstract papers containing a faculty pair absent before cutoff")
    parser.add_argument("--snapshot-policy", choices=["fixed", "per-paper"], default="fixed",
                        help="Per-paper keeps only publications strictly before each target's date")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.until = args.until or date(args.cutoff.year + 1, 1, 1)
    args.output_dir = args.output_dir or BASE_DIR / f"output_temporal_{args.cutoff.isoformat()}"
    if args.workers < 1 or args.n_clusters < 2:
        parser.error("Require workers >= 1 and n-clusters >= 2")
    if not all(math.isfinite(v) and v >= 0 for v in (args.lambda_network, args.gamma_team_cost)):
        parser.error("Lambda and gamma must be finite and nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another runner is using {args.output_dir}") from exc
        if args.snapshot_policy == "per-paper":
            execute_per_paper(args)
        else:
            execute(args)


if __name__ == "__main__":
    main()
