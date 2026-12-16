#!/usr/bin/env python3
"""Sherlocking: paper evidence + requirement-relevant structural-hole brokerage.

Scientific: F_q(T) = sum_j w_j max_{p in {initiator} union T} S[p,j].
Brokerage: new team edges initiator--broker create open wedges to observed
           coauthors with evidence for complementary project requirements.
           Per wedge the harmonic intermediary payoff is 2*g_q(scientist)/r.
Total:      J_q(T) = F_q(T) + lambda_network * B_q,u(T)
                       - gamma_team_cost * |T|**team_cost_exponent.
            T contains additional collaborators; the initiator has no cost.

Qwen3-4B generatively decomposes each input project abstract into research
requirements. Qwen3-Embedding then does retrieval; observed coauthorships plus
precomputed NCUT paper clusters determine network brokerage.



run: OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u /home/jiasheng/CS6850/prof_rec_colab/sherlocking_leave_one_out_final.py
"""

from __future__ import annotations

import csv
import ast
import gc
import hashlib
import itertools
import json
import math
import random
import re
import os
import sys
import fcntl
import multiprocessing
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

from faculty_data import (apply_missing_abstract_policy, load_faculty_files,
                          MISSING_ABSTRACT_CHOICES)

# ============================================================================
# SETTINGS -- EDIT THESE VARIABLES, THEN RUN:  python sherlocking.py
# Paths are relative to this script, so it runs from any working directory.
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent

# What should this script do? "recommend" is the normal pipeline.
# Other options: "inspect-data", "decompose", "evolve".
ACTION = "recommend"

# Real faculty and publication data (the default inputs).
NODES_CSV = BASE_DIR / "data/nodes.csv"
AUTHORSHIPS_CSV = BASE_DIR / "data/authorships.csv"
PAPERS_JSONL_GZ = BASE_DIR / "data/papers.jsonl.gz"
FACULTY_EDGES_CSV = BASE_DIR / "data/faculty_edges.csv"
QUERY_JSON = BASE_DIR / "examples/proposal_real_faculty2.json"
OUTPUT_DIR = BASE_DIR / "output_leave_one_out70_final"

# How to handle a paper with no abstract: "title", "skip", or "error".
# "title" means score the paper using its title alone, when available.
MISSING_ABSTRACT = "title"

# Embedding model and team-selection parameters.
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_GENERATIVE_MODEL = "Qwen/Qwen3-4B"  # Separate instruct/generative model
MAX_ADDITIONAL = 3
# Choose which objective drives BOTH team search and recommendation ranking:
#   "science"   = scientific requirement coverage F(T) minus team cost
#   "brokerage" = normalized network brokerage B(T) minus team cost
#   "combined"  = F(T) + LAMBDA_NETWORK * B(T) minus team cost
OBJECTIVE_MODE = "combined"
LAMBDA_NETWORK = float(os.environ.get("SHERLOCK_LAMBDA", "0.25"))
# Cost applies to every additional collaborator, including existing coauthors.
# Total team size remains capped at MAX_ADDITIONAL + 1 = 4.
GAMMA_TEAM_COST = float(os.environ.get("SHERLOCK_GAMMA", "0.05"))
TEAM_COST_EXPONENT = 1.5
# Component 2 uses the previously computed NCUT paper clusters directly.
# The number of clusters is read from the saved NCUT manifest; there are no
# per-requirement cluster-count, similarity-cutoff, or saturation parameters.
# Use the output of embed_qwen_abstracts(2).py when available. When missing,
# Qwen embeds texts normally as before. An existing mismatched cache raises.
USE_EMBEDDING_CACHE = True
EMBEDDING_CACHE_DIR = (BASE_DIR / "embedding_cache" /
                       QWEN_MODEL.rsplit("/", 1)[-1] / "paper_retrieval_v1")
# Required: existing offline NCUT output, strictly checked against paper IDs,
# text hashes and model. Run cluster_ncut_abstracts.py once beforehand.
PRECOMPUTED_TOPIC_CLUSTERS_DIR = EMBEDDING_CACHE_DIR / "topic_clusters_ncut_eig70_all"
# Default scoring uses a smooth monotonic RBF transform of the ORIGINAL cosine.
# No percentile clipping: distinct similarities such as 0.55 and 0.85 stay distinct.
SIMILARITY_TRANSFORM = "rbf"        # "rbf", "positive_cosine", or "percentile" (legacy)
RBF_BETA = 2.0                     # exp(-beta * (1 - raw_combined_cosine))
EVIDENCE_LABEL_RAW_COSINE = 0.60   # Starting point; empirical tuning recommended
EVIDENCE_LABEL_THRESHOLD = None    # None derives the label cutoff from raw cosine
THRESHOLD_LOW = None               # Only used for legacy "percentile" mode
THRESHOLD_HIGH = None              # Only used for legacy "percentile" mode
RESTARTS = 30
TOP_R = 4
MAX_ROUNDS = 12
# Export every distinct team visited by greedy or randomized search. Rank 1 is
# the default selection; the remaining rows are ordered by the active objective.
# Set this to an integer only when a smaller presentation export is desired.
N_TEAMS = None
EXACT_CHECK_MAX_CANDIDATES = 0
SEED = 42

# Shared CUDA runtime. Override on the command line without editing this file.
GPU_DEVICE = os.environ.get("SHERLOCK_DEVICE", "cuda:1")
GENERATION_BATCH_SIZE = int(os.environ.get("SHERLOCK_GENERATION_BATCH", "24"))
QUERY_BATCH_SIZE = int(os.environ.get("SHERLOCK_QUERY_BATCH", "64"))
RETRIEVAL_BATCH_SIZE = int(os.environ.get("SHERLOCK_RETRIEVAL_BATCH", "64"))
TEAM_BATCH_SIZE = int(os.environ.get("SHERLOCK_TEAM_BATCH", "8192"))
CPU_WORKERS = int(os.environ.get("SHERLOCK_CPU_WORKERS", "6"))
CASE_WORKERS = int(os.environ.get("SHERLOCK_CASE_WORKERS", "4"))
FAST_CACHE_DIR = BASE_DIR / "embedding_cache" / "sherlocking_final_runtime_v1"
HISTORICAL_CASES_FILE = BASE_DIR / "get_collabs_to_remove/academic_unit_pair_historical_cases_0p3.py"
FAST_HISTORICAL = True
RESUME_COMPLETED = True

# Optional/legacy workflows: normally leave these alone.
# If True, recommendations use LEGACY_DATA_JSON instead of the four CSV/GZ files.
USE_LEGACY_JSON = False
LEGACY_DATA_JSON = BASE_DIR / "examples/professors_v1.json"
# The fast historical workflow caches validated generative requirements by
# abstract, model and prompt. Normal/ongoing legacy workflows generate anew.
EVOLVE_UPDATE_JSON = BASE_DIR / "examples/observed_update.json"
UTILITY_OUTPUT_JSON = BASE_DIR / "output_utility.json"
# ============================================================================


# FAST_LOO_EVALUATION_EXTENSION_V1
# Run ACTION="recommend". The original CSV/GZ files and on-disk caches are NEVER edited.
# "normal" preserves normal Sherlocking; "historical" uses a held-out publication;
# "ongoing" runs each proposal JSON as an independent evaluation.
EVALUATION_MODE = "historical"   # "normal", "historical", "ongoing"
HISTORICAL_PAPER_ID = "all"  # all papers in HISTORICAL_CASES_FILE, or one ID
HISTORICAL_DIRECTIONS = "both"  # "both", "first", "second"
REMOVE_TARGET_PAPER = True      # Set False to run a deliberate leakage-control baseline
# Optional abstract overrides (e.g. if a paper's abstract is absent from input data).
HISTORICAL_ABSTRACT_OVERRIDES = {
    # "W2952116188": "Full abstract pasted here",
}
ONGOING_PROPOSAL_JSONS = [
    #BASE_DIR / "examples/proposal_real_faculty2.json",
    #BASE_DIR / "examples/proposal_real_faculty.json",
]
EVALUATION_OUTPUT_DIR = Path(os.environ.get(
    "SHERLOCK_OUTPUT_DIR", str(BASE_DIR / "output_leave_one_out70_final"))).expanduser().resolve()
# Matching completed baseline directions may be linked into the sweep rather
# than recomputed/copied. Signatures must match before any reuse is allowed.
BASELINE_OUTPUT_DIR = BASE_DIR / "output_leave_one_out70_final"

# Paper IDs and verified pairs supplied as evaluation ground truth, NOT fed to Qwen.
HISTORICAL_CASES = {
    "W2952116188": {"title": "Understanding Ditch Maintenance Decisions of Local Highway Agencies for Improved Water Resources across New York State", "authors": [("ac7459b14ad4967b5d65", "Rebecca Schneider"), ("e288b531d2ce7f9b0dc7", "David Orr")]},
    "W2397156396": {"title": "Investigating the Heart Pump Implant Decision Process", "authors": [("2ea0d556dfc06964b180", "James Francis Antaki"), ("f408f4e2672bf8c5b081", "Qian Yang")]},
    "W3129826397": {"title": "Lessons From Joint Improvisation Workshops for Musicians and Robotics Engineers", "authors": [("6a79ec625db5664fa22d", "Guy Hoffman"), ("6db54a026bed103844bd", "Marianthi Papalexandri-Alexandri")]},
    "W2890019192": {"title": "Efficient search of compositional space for hybrid organic–inorganic perovskites via Bayesian optimization", "authors": [("019c6348a9e4be302860", "Paulette Clancy"), ("33e84d462d0b1ca5813f", "Peter Frazier")]},
    "W4308205573": {"title": "Behavioral framing and consumer acceptance of new food technologies: Factors influencing consumer demand for active packaging", "authors": [("76c8b04c104ee58aa1e5", "David Just"), ("80e654e14ed731a2a963", "Julie Goddard")]},
    "W4308186549": {"title": "Equitable buyouts? Learning from state, county, and local floodplain management programs", "authors": [("d951ba0e05acdff6e997", "Jamie Vanucchi"), ("db61d4c6d5acc1aa5966", "Amelia Greiner Safi")]},
    "W7118516690": {"title": "Obesity disrupts ovarian hemodynamics during the preovulatory and luteal phases in mice", "authors": [("bad2a85e7b51af872ee5", "Rebecca M. Williams"), ("e4520cc95eb0f4aaaf58", "Yi Athena Ren")]},
    "W3201503543": {"title": "Drosophila suzukii (Diptera: Drosophilidae): A Decade of Research Towards a Sustainable Integrated Pest Management Program", "authors": [("3c56465a5f343e9c98b4", "Miguel I. Gómez"), ("cd242026a66d724e436d", "Gregory Loeb")]},
    "W2954238068": {"title": "Communicating Climate Change", "authors": [("54bcf25078a86d97cba7", "Marianne Krasny"), ("e7a580459e3607ec803b", "Jonathon Schuldt")]},
}
FAST_LOO_ACTIVE = False

EPS = 1e-10

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def split_sentences(abstract):
    """Transparent sentence segmentation, not a scientific claim extractor."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|;\s*", abstract.strip()) if s.strip()]


def validate_dataset(data):
    professors = data.get("professors")
    if not isinstance(professors, list) or not professors:
        raise ValueError("professors must be a nonempty list")
    ids = set()
    paper_texts = {}
    for p in professors:
        pid = p.get("id")
        if not isinstance(pid, str) or not pid.strip() or pid in ids:
            raise ValueError("professor ids must be unique nonempty strings")
        ids.add(pid)
        if not isinstance(p.get("name"), str) or not p["name"].strip():
            raise ValueError(f"{pid}: missing name")
        papers = p.get("papers")
        if not isinstance(papers, list):
            raise ValueError(f"{pid}: papers must be a list")
        local_ids = set()
        for paper in papers:
            paper_id = paper.get("id")
            if not isinstance(paper_id, str) or not paper_id.strip() or paper_id in local_ids:
                raise ValueError(f"{pid}: paper ids must be unique nonempty strings")
            local_ids.add(paper_id)
            title = str(paper.get("title") or "").strip()
            abstract = str(paper.get("abstract") or "").strip()
            if not title and not abstract:
                raise ValueError(f"{pid}/{paper_id}: paper needs an abstract or a title")
            signature = (title, abstract)
            if paper_id in paper_texts and signature != paper_texts[paper_id]:
                raise ValueError(f"Conflicting metadata for shared paper {paper_id}")
            paper_texts[paper_id] = signature
    for edge in data.get("coauthorship_edges", []):
        if edge.get("source") not in ids or edge.get("target") not in ids or edge["source"] == edge["target"]:
            raise ValueError(f"Invalid observed coauthorship edge: {edge}")
    return ids


def resolve_requirements(query, ids):
    if query.get("initiator_id") not in ids:
        raise ValueError("initiator_id must be one of the professor ids")
    requirements = query.get("requirements")
    if requirements is None or requirements == []:
        raise ValueError("No requirements: generative Qwen decomposition must run first")
    if not isinstance(requirements, list) or not requirements:
        raise ValueError("requirements must be a nonempty list")
    clean = []
    for i, r in enumerate(requirements):
        if not isinstance(r, dict) or not isinstance(r.get("description"), str) or not r["description"].strip():
            raise ValueError(f"Requirement {i}: description must be nonempty text")
        weight = float(r.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("requirement weights must be finite and nonnegative")
        clean.append({"id": f"req_{i+1}", "description": r["description"].strip(), "weight": weight})
    weight_sum = sum(r["weight"] for r in clean)
    if weight_sum <= 0:
        raise ValueError("At least one requirement needs positive weight")
    for r in clean:
        r["weight"] /= weight_sum
    return clean


def build_heterogeneous_graph(data):
    """Professor + paper nodes and authorship edges; observed coauthorship only."""
    graph = nx.Graph()
    for p in data["professors"]:
        graph.add_node(f"prof:{p['id']}", node_type="professor", id=p["id"],
                       name=p["name"], department=p.get("department", ""))
        for d in p["papers"]:
            key = f"paper:{d['id']}"
            if key not in graph:
                graph.add_node(key, node_type="paper", id=d["id"],
                               title=d.get("title", ""), abstract=d.get("abstract", ""),
                               text_source=d.get("text_source", "abstract" if d.get("abstract") else "title"),
                               year=d.get("year"), doi=d.get("doi"),
                               publication_url=d.get("publication_url"))
            graph.add_edge(f"prof:{p['id']}", key, edge_type="authorship",
                           **d.get("authorship_metadata", {}))
    for e in data.get("coauthorship_edges", []):
        graph.add_edge(f"prof:{e['source']}", f"prof:{e['target']}",
                       edge_type="observed_coauthorship",
                       **{k: e[k] for k in ("weight", "last_year", "paper_ids") if k in e})
    return graph


def make_collaboration_graph(data):
    """Only professors + observed coauthorship; no paper nodes/edges."""
    g = nx.Graph()
    g.add_nodes_from(p["id"] for p in data["professors"])
    g.add_edges_from((e["source"], e["target"],
                      {k: e[k] for k in ("weight", "last_year", "paper_ids") if k in e})
                     for e in data.get("coauthorship_edges", []))
    return g


def _dense_similarity(a, b):
    sim = a @ b.T
    return np.asarray(sim.toarray() if hasattr(sim, "toarray") else sim, dtype=np.float64)


class TextEncoder:
    """Qwen3 text embeddings: instructed project/requirements as queries,
    paper titles/abstracts and evidence sentences as retrieval documents.

    No TF-IDF or implicit fallback; downloading Qwen model weights may be needed.
    Generative Qwen3 requirement decomposition runs separately before retrieval.
    """
    def __init__(self, backend="qwen3", model="Qwen/Qwen3-Embedding-0.6B", batch_size=64,
                 device=None):
        if backend != "qwen3":
            raise ValueError("Only the Qwen3 text embedding backend is supported")
        if not model.startswith("Qwen/Qwen3-Embedding-"):
            raise ValueError("QWEN_MODEL must be a Qwen3 text embedding checkpoint, e.g. Qwen/Qwen3-Embedding-0.6B")
        self.backend, self.model, self.batch_size = backend, model, batch_size
        self._model = None
        self.device = device

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install the Qwen3 embedding requirements: pip install -r requirements.txt") from exc
            try:
                self._model = SentenceTransformer(self.model, device=self.device)
            except Exception as exc:
                raise RuntimeError(f"Could not load {self.model}; Qwen3 weights must be accessible locally or downloaded") from exc
        return self._model

    def _embed(self, texts, role):
        model = self._load()
        method = model.encode_query if role == "query" else model.encode_document
        vectors = np.asarray(method(texts, normalize_embeddings=True,
                                    batch_size=self.batch_size, show_progress_bar=False), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Qwen3 embedding output shape mismatch")
        return vectors

    def encode_queries(self, texts):
        return self._embed(texts, "query")

    def encode_documents(self, texts):
        return self._embed(texts, "document")


def evidence_type(project_cosine, requirement_sentence_cosine, score, *,
                  strong_project_cutoff, weak_project_cutoff,
                  strong_sentence_cutoff, score_threshold=0.65):
    """Heuristic descriptive label, never proof of scientific transfer.

    A strong requirement-specific paper match is necessary for either label.
    Project and sentence cutoffs come from Qwen3 cosine distributions.
    """
    if score < score_threshold:
        return "partial_or_weak_match"
    if project_cosine >= strong_project_cutoff:
        return "similarity_candidate"
    if project_cosine <= weak_project_cutoff and requirement_sentence_cosine >= strong_sentence_cutoff:
        return "complementary_candidate_needs_review"
    return "partial_or_weak_match"


def read_retrieval_embedding_cache(cache_root, model_name, paper_ids, full_texts,
                                   passage_info):
    """Read the exact document/passage cache written by embed_qwen_abstracts.

    Return None if it has not been generated; fail loudly if present but stale.
    Title-only papers and abstract sentences must agree on entry IDs AND text.
    """
    root = Path(cache_root)
    manifest_path = root / "manifest.json"
    if not root.exists():
        return None
    if not manifest_path.is_file():
        raise ValueError(f"Embedding cache exists without manifest: {root}")
    manifest = load_json(manifest_path)
    if (manifest.get("status") != "complete" or manifest.get("model") != model_name
            or manifest.get("format_version") != 1 or not manifest.get("normalized")
            or manifest.get("role") != "document"):
        raise ValueError(f"Incomplete or incompatible retrieval embedding cache: {root}")

    from collections import Counter
    passage_counts = Counter()
    passage_items = []
    for pid, text, _ in passage_info:
        i = passage_counts[pid]
        passage_counts[pid] += 1
        passage_items.append((f"{pid}:passage:{i:05d}", text))
    expected = {
        "documents": list(zip(paper_ids, full_texts)),
        "passages": passage_items,
    }
    import torch
    outputs = []
    for kind in ("documents", "passages"):
        index_path = root / kind / "index.jsonl"
        with index_path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        items = expected[kind]
        # Normal mode retains exact full-corpus validation. Fast LOO accepts a
        # subset but requires every active entry and hash to match the cache.
        if not FAST_LOO_ACTIVE and len(records) != len(items):
            raise ValueError(f"Cached {kind} count differs from current papers: {root}")
        cache_by_id = {r["entry_id"]: r for r in records}
        if len(cache_by_id) != len(records):
            raise ValueError(f"Duplicate cached {kind} entries")
        if FAST_LOO_ACTIVE and not set(eid for eid, _ in items).issubset(cache_by_id):
            raise ValueError(f"Held-out run has uncached {kind} IDs; regenerate full cache")
        current_shard_path = None
        saved = None
        arrays = []
        for idx, (eid, content) in enumerate(items):
            rec = cache_by_id[eid] if FAST_LOO_ACTIVE else records[idx]
            if (rec.get("entry_id") != eid or
                    rec.get("text_sha256") != hashlib.sha256(content.encode("utf-8")).hexdigest()):
                raise ValueError(f"Cached {kind} text/ID differs for {eid}; rebuild the cache")
            shard_path = rec["shard"]
            if shard_path != current_shard_path:
                saved = torch.load(root / shard_path, map_location="cpu", weights_only=True)
                current_shard_path = shard_path
            row = int(rec["row"])
            if (saved["entry_ids"][row] != eid or saved["text_sha256"][row] != rec["text_sha256"]):
                raise ValueError(f"Corrupt embedding cache shard {shard_path}")
            arrays.append(saved["embeddings"][row].to(torch.float32).numpy().copy())
        arr = np.stack(arrays)
        if not np.isfinite(arr).all() or arr.ndim != 2 or (np.linalg.norm(arr, axis=1) < EPS).any():
            raise ValueError(f"Invalid embeddings in {kind} cache")
        outputs.append(arr)
    if outputs[0].shape[1] != outputs[1].shape[1]:
        raise ValueError("Document/passage cache vector dimensions do not agree")
    return outputs[0], outputs[1]


def score_papers(data, requirements, encoder, low=None, high=None,
                  evidence_label_threshold=None, project_abstract=None,
                  cache_root=None, return_retrieval_vectors=False,
                  similarity_transform="rbf", rbf_beta=2.0,
                  label_raw_cosine_cutoff=0.60):
    """Qwen3 retrieval with signed raw cosine and a configurable score mapping.

    z = 0.5*cos(query, full document) + 0.5*best passage cosine.
    Default score = exp(-beta*(1-z)) in (0,1], avoiding percentile saturation.
    Keep original z in output as raw_combined_cosine for interpretability.
    """
    if similarity_transform not in ("rbf", "positive_cosine", "percentile"):
        raise ValueError("similarity_transform must be rbf, positive_cosine, or percentile")
    if not math.isfinite(rbf_beta) or not 0 < rbf_beta <= 20:
        raise ValueError("RBF_BETA must be finite and in (0,20]")
    if not math.isfinite(label_raw_cosine_cutoff) or not -1 <= label_raw_cosine_cutoff <= 1:
        raise ValueError("EVIDENCE_LABEL_RAW_COSINE must be within [-1,1]")
    if similarity_transform != "percentile" and (low is not None or high is not None):
        raise ValueError("THRESHOLD_LOW/HIGH apply only to the legacy percentile mode")
    if similarity_transform == "percentile":
        if (low is None) != (high is None):
            raise ValueError("Set both THRESHOLD_LOW and THRESHOLD_HIGH, or neither")
        if low is not None and not (math.isfinite(low) and math.isfinite(high) and -1 <= low < high <= 1):
            raise ValueError("Require -1 <= low < high <= 1 for cosine calibration")
    if evidence_label_threshold is None:
        if similarity_transform == "rbf":
            evidence_label_threshold = math.exp(-rbf_beta * (1-label_raw_cosine_cutoff))
        elif similarity_transform == "positive_cosine":
            evidence_label_threshold = max(label_raw_cosine_cutoff, 0.0)
        else:
            evidence_label_threshold = 0.65  # legacy label cutoff
    if not 0 <= evidence_label_threshold <= 1:
        raise ValueError("evidence label threshold must be within [0,1]")
    papers = {}
    authors = defaultdict(set)
    for p in data["professors"]:
        for d in p["papers"]:
            papers[d["id"]] = {**d, "title": str(d.get("title") or "").strip(),
                                "abstract": str(d.get("abstract") or "").strip()}
            authors[d["id"]].add(p["id"])
    paper_ids = sorted(papers)
    if not paper_ids:
        raise ValueError("No scorable papers. Try setting MISSING_ABSTRACT to 'title' or check the input files.")
    full_texts = [f"{papers[pid].get('title') or ''}. {papers[pid].get('abstract') or ''}".strip(" .")
                  for pid in paper_ids]
    # For title-only papers, use the title as BOTH the full document and the
    # single evidence passage, while labelling it as title (not abstract).
    passage_info = [(paper_id, sentence, "abstract")
                    for paper_id in paper_ids if papers[paper_id].get("abstract")
                    for sentence in split_sentences(papers[paper_id]["abstract"])]
    passage_info += [(paper_id, papers[paper_id]["title"], "title")
                     for paper_id in paper_ids if not papers[paper_id].get("abstract")]
    # Preserve deterministic paper order in the best-passage index.
    passage_info.sort(key=lambda row: row[0])
    req_texts = [r["description"] for r in requirements]
    project_text = str(project_abstract or " ".join(req_texts)).strip()
    query_vecs = encoder.encode_queries(req_texts + [project_text])
    cached = (read_retrieval_embedding_cache(cache_root, encoder.model,
                                             paper_ids, full_texts, passage_info)
              if cache_root is not None else None)
    if cached is None:
        document_vecs = encoder.encode_documents(full_texts + [s for _, s, _ in passage_info])
        full_vecs, sent_vecs = document_vecs[:len(paper_ids)], document_vecs[len(paper_ids):]
    else:
        full_vecs, sent_vecs = cached
    if (query_vecs.ndim != 2 or query_vecs.shape[0] != len(req_texts)+1
            or full_vecs.shape[0] != len(paper_ids) or sent_vecs.shape[0] != len(passage_info)
            or query_vecs.shape[1] != full_vecs.shape[1] or full_vecs.shape[1] != sent_vecs.shape[1]):
        raise ValueError("Encoder/cache output shape mismatch")
    nr, npapers = len(req_texts), len(paper_ids)
    req_vecs, project_vec = query_vecs[:nr], query_vecs[nr:nr+1]
    full_sim = np.clip(_dense_similarity(req_vecs, full_vecs), -1, 1)
    project_doc_sim = np.clip(_dense_similarity(project_vec, full_vecs)[0], -1, 1)
    sent_sim = np.clip(_dense_similarity(req_vecs, sent_vecs), -1, 1)
    offsets = defaultdict(list)
    for idx, (paper_id, _, _) in enumerate(passage_info):
        offsets[paper_id].append(idx)
    # One maximum sentence score per (requirement, paper), for scoring and labels.
    best_indices = np.zeros((nr, npapers), dtype=int)
    best_sentence_sim = np.zeros((nr, npapers), dtype=np.float64)
    for k, paper_id in enumerate(paper_ids):
        idxs = offsets[paper_id]
        for j in range(nr):
            best_loc = int(idxs[int(np.argmax(sent_sim[j, idxs]))])
            best_indices[j, k] = best_loc
            best_sentence_sim[j, k] = sent_sim[j, best_loc]
    raw_sim = 0.5 * (full_sim + best_sentence_sim)
    calibration_low = calibration_high = None
    if similarity_transform == "rbf":
        # Preserves strict order of ALL cosine scores, even when negative.
        # 0.55 -> ~0.407, 0.85 -> ~0.741 when beta=2.
        calibrated = np.exp(-rbf_beta * (1.0 - raw_sim))
        method = "rbf_on_combined_cosine"
    elif similarity_transform == "positive_cosine":
        # Useful no-hyperparameter comparison; negatives become zero evidence.
        calibrated = np.maximum(raw_sim, 0.0)
        method = "positive_part_raw_cosine"
    else:
        if low is None:
            calibration_low, calibration_high = (float(v) for v in np.percentile(raw_sim, [10, 90]))
            method = "within_query_p10_p90"
        else:
            calibration_low, calibration_high = float(low), float(high)
            method = "fixed_user_supplied"
        if calibration_high-calibration_low < 1e-8:
            calibrated = np.full_like(raw_sim, 0.5)
            method += "_degenerate_equal_scores"
        else:
            calibrated = np.clip((raw_sim-calibration_low)/(calibration_high-calibration_low), 0, 1)
    project_high = float(np.percentile(project_doc_sim, 75))
    project_low = float(np.percentile(project_doc_sim, 50))
    strong_sentence = np.percentile(best_sentence_sim, 75, axis=1)
    calibration = {"method": method, "low": calibration_low, "high": calibration_high,
                   "percentiles": ([10, 90] if low is None else None)
                   if similarity_transform == "percentile" else None,
                   "rbf_beta": rbf_beta if similarity_transform == "rbf" else None,
                   "raw_cosine_label_cutoff": label_raw_cosine_cutoff
                   if similarity_transform != "percentile" else None,
                   "raw_combined_cosine_p10_p50_p90": [float(x) for x in np.percentile(raw_sim, [10, 50, 90])],
                   "label_score_threshold": evidence_label_threshold,
                   "label_project_high_p75": project_high,
                   "label_project_low_p50": project_low,
                   "label_sentence_high_p75_per_requirement": [float(v) for v in strong_sentence],
                   "warning": "Similarity scores and quantile labels are retrieval heuristics, not calibrated probabilities of expertise."}
    scores = {p["id"]: np.zeros(nr, dtype=np.float64) for p in data["professors"]}
    selected_evidence = {p["id"]: [None] * nr for p in data["professors"]}
    paper_evidence = []
    for k, paper_id in enumerate(paper_ids):
        for j in range(nr):
            best_passage, passage_source = passage_info[int(best_indices[j, k])][1:]
            doc_cos = float(full_sim[j, k])
            sentence_cos = float(best_sentence_sim[j, k])
            raw = float(raw_sim[j, k])
            score = float(calibrated[j, k])
            record = {"requirement_id": requirements[j]["id"],
                      "requirement": requirements[j]["description"],
                      "paper_id": paper_id, "title": papers[paper_id].get("title", ""),
                      "year": papers[paper_id].get("year"), "author_ids": sorted(authors[paper_id]),
                      "text_source": "abstract" if papers[paper_id].get("abstract") else "title",
                      "score": round(score, 7), "raw_combined_cosine": round(raw, 7),
                      "document_cosine": round(doc_cos, 7), "sentence_cosine": round(sentence_cos, 7),
                      "project_document_cosine": round(float(project_doc_sim[k]), 7),
                      "supporting_passage": best_passage,
                      "supporting_passage_source": passage_source,
                      "supporting_abstract_sentence": best_passage if passage_source == "abstract" else None,
                      "relationship_candidate": evidence_type(
                          float(project_doc_sim[k]), sentence_cos, score,
                          strong_project_cutoff=project_high,
                          weak_project_cutoff=project_low,
                          strong_sentence_cutoff=float(strong_sentence[j]),
                          score_threshold=evidence_label_threshold)}
            paper_evidence.append(record)
            for professor in authors[paper_id]:
                old = float(scores[professor][j])
                previous = selected_evidence[professor][j]
                if (previous is None or score > old + EPS or
                    (abs(score-old) <= EPS and
                     (raw > previous["raw_combined_cosine"]+EPS or
                      (abs(raw-previous["raw_combined_cosine"]) <= EPS and paper_id < previous["paper_id"])))):
                    scores[professor][j] = score
                    selected_evidence[professor][j] = record
    if return_retrieval_vectors:
        retrieval_vectors = {"paper_ids": paper_ids, "documents": full_vecs,
                             "requirements": req_vecs, "project": project_vec[0],
                             "model": encoder.model}
        return scores, selected_evidence, paper_evidence, calibration, retrieval_vectors
    return scores, selected_evidence, paper_evidence, calibration


def _l2_normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), EPS)


def load_precomputed_topic_clusters(folder, data, paper_ids, dimension, model):
    """Read an offline NCUT assignment, verifying exact document IDs and hashes.

    The offline file is tied to a corpus, not merely a shape: reordering papers,
    replacing abstracts, or changing the Qwen checkpoint must fail visibly.
    """
    root = Path(folder)
    mf = root / "manifest.json"
    af = root / "paper_clusters.jsonl"
    cf = root / "centroids.npy"
    if not all(p.is_file() for p in (mf, af, cf)):
        raise FileNotFoundError(f"NCUT preclustering missing/incomplete at {root}; "
                                "run python cluster_ncut_abstracts.py first")
    manifest = load_json(mf)
    if (manifest.get("status") != "complete" or manifest.get("format_version") != 1
            or manifest.get("method") != "ncut_pytorch_nystrom_kway"
            or manifest.get("model") != model
            or (not FAST_LOO_ACTIVE and manifest.get("document_count") != len(paper_ids))
            or manifest.get("embedding_dimension") != dimension):
        raise ValueError("Precomputed NCUT manifest differs from the model or paper corpus")
    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Duplicate unique paper IDs")
    by_id = {paper["id"]: paper for prof in data["professors"] for paper in prof["papers"]}
    expected = {}
    for pid in paper_ids:
        paper = by_id[pid]
        full_text = f"{paper.get('title') or ''}. {paper.get('abstract') or ''}".strip(" .")
        expected[pid] = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    from cluster_ncut_abstracts import fingerprint_documents
    if not FAST_LOO_ACTIVE and fingerprint_documents(expected.items()) != manifest.get("document_fingerprint_sha256"):
        raise ValueError("Precomputed NCUT paper IDs or title/abstract hashes are stale")
    records = [json.loads(line) for line in af.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != manifest["document_count"]:
        raise ValueError("Incomplete precomputed NCUT assignment table")
    by_cached_id = {r["paper_id"]: r for r in records}
    if len(by_cached_id) != len(records):
        raise ValueError("Duplicate precomputed NCUT assignment IDs")
    if not FAST_LOO_ACTIVE and list(by_cached_id) != paper_ids:
        raise ValueError("Precomputed NCUT assignments are not in expected order")
    labels = []
    for pid in paper_ids:
        rec = by_cached_id.get(pid)
        if rec is None or rec.get("text_sha256") != expected[pid]:
            raise ValueError(f"Precomputed NCUT text/ID mismatch: {pid}")
        labels.append(rec["cluster_id"])
    labels = np.asarray(labels)
    k = manifest["actual_clusters"]
    if (not np.issubdtype(labels.dtype, np.integer) or k < 2
            or (labels < 0).any() or (labels >= k).any()):
        raise ValueError("Precomputed NCUT labels are invalid")
    centers = np.load(cf, allow_pickle=False)
    if (centers.shape != (k, dimension) or not np.isfinite(centers).all()
            or not np.allclose(np.linalg.norm(centers, axis=1), 1, atol=1e-3)):
        raise ValueError("Invalid precomputed NCUT Qwen-space centroids")
    if not FAST_LOO_ACTIVE and np.any(np.bincount(labels, minlength=k) <= 0):
        raise ValueError("Precomputed NCUT contains empty clusters")
    return labels.astype(np.int32), centers.astype(np.float64), manifest


def build_topic_brokerage(data, graph, requirements, scores, initiator, retrieval,
                          paper_evidence, *, precomputed_dir):
    """Find real boundary brokers and requirement-relevant external coauthors.

    A broker publishes primarily in the initiator's project-aligned NCUT cluster
    and has an OBSERVED coauthor in a different primary NCUT cluster. Adding a
    previously absent initiator--broker edge can open initiator--broker--scientist
    wedges. Only scientists whose outside-cluster papers improve coverage of a
    different project requirement can be witnesses. No reach/exponential or
    arbitrary topic-similarity cutoffs are used.
    """
    paper_ids = retrieval["paper_ids"]
    documents = _l2_normalize(retrieval["documents"])
    dim = documents.shape[1]
    if not precomputed_dir:
        raise ValueError("Component 2 requires precomputed NCUT clusters")
    labels, centers, _manifest = load_precomputed_topic_clusters(
        precomputed_dir, data, paper_ids, dim, retrieval["model"])
    k = centers.shape[0]  # Inferred from the actual NCUT output.
    cluster_of_paper = dict(zip(paper_ids, map(int, labels)))

    # Each paper has one NCUT cluster; a faculty member's primary cluster is
    # their most-published cluster (deterministic lowest-ID tie-break).
    profiles = {p: np.zeros(k, dtype=np.float64) for p in graph.nodes}
    for prof in data["professors"]:
        profile = profiles[prof["id"]]
        for paper in prof["papers"]:
            cluster = cluster_of_paper.get(paper["id"])
            if cluster is not None:
                profile[cluster] += 1.0
        if profile.sum() > 0:
            profile /= profile.sum()
    primary = {p: (int(np.argmax(profile)) if profile.sum() > EPS else None)
               for p, profile in profiles.items()}

    project_vec = _l2_normalize(retrieval["project"])
    project_cos = centers @ project_vec
    initiator_profile = profiles[initiator]
    source_cluster = None
    if initiator_profile.sum() > EPS:
        source_scores = initiator_profile * np.maximum(project_cos, 0.0)
        if source_scores.sum() <= EPS:
            source_scores = initiator_profile
        source_cluster = int(np.argmax(source_scores))

    # Identify the scientific requirement the initiator most strongly covers.
    # An external scientist must improve a DIFFERENT requirement, based on
    # papers actually assigned outside the initiator's source topic.
    weights = np.array([r["weight"] for r in requirements], dtype=np.float64)
    own_scores = np.asarray(scores[initiator], dtype=np.float64)
    strongest = weights * own_scores
    home_requirement = int(np.argmax(strongest)) if strongest.max() > EPS else None
    req_idx = {r["id"]: j for j, r in enumerate(requirements)}
    outside_scores = {p: np.zeros(len(requirements), dtype=np.float64)
                      for p in graph.nodes}
    outside_papers = {p: {} for p in graph.nodes}
    if source_cluster is not None:
        for row in paper_evidence:
            if cluster_of_paper.get(row["paper_id"]) == source_cluster:
                continue
            j = req_idx[row["requirement_id"]]
            paper_score = float(row["score"])
            for p in row["author_ids"]:
                if paper_score > outside_scores[p][j]:
                    outside_scores[p][j] = paper_score
                    outside_papers[p][j] = row

    names = {p["id"]: p["name"] for p in data["professors"]}
    own_neighbors = set(graph.neighbors(initiator))
    witness_by_scientist = {}

    def relevant_scientist(s):
        if s in witness_by_scientist:
            return witness_by_scientist[s]
        best = None
        if home_requirement is not None:
            for j, req in enumerate(requirements):
                if j == home_requirement:
                    continue
                # Explicit presence check prevents treating missing paper evidence
                # as a zero-valued paper score when experimenting with signed cosine.
                if j not in outside_papers[s]:
                    continue
                improvement = max(0.0, float(outside_scores[s][j] - own_scores[j]))
                relevance = float(own_scores[home_requirement] * weights[j] * improvement)
                if relevance <= EPS:
                    continue
                if best is None or relevance > best["relevance"]:
                    best = {
                        "scientist_id": s,
                        "scientist_name": names[s],
                        "scientist_primary_cluster": primary[s],
                        "requirement_id": req["id"],
                        "requirement_description": req["description"],
                        "initiator_requirement_score": float(own_scores[j]),
                        "scientist_outside_paper_score": float(outside_scores[s][j]),
                        "relevance": relevance,
                        "supporting_paper": outside_papers[s][j],
                    }
        witness_by_scientist[s] = best
        return best

    witnesses_by_broker = {}
    if source_cluster is not None:
        for b in sorted(graph.nodes):
            if b == initiator or b in own_neighbors or primary[b] != source_cluster:
                continue
            witnesses = []
            for s in sorted(graph.neighbors(b)):
                if (s == initiator or s in own_neighbors or
                        primary[s] is None or primary[s] == source_cluster):
                    continue
                relevant = relevant_scientist(s)
                if relevant is not None:
                    witnesses.append(relevant)
            if witnesses:
                witnesses_by_broker[b] = tuple(witnesses)

    # One global, team-independent bound: at most K direct-link benefits and
    # at most 2*g(s) across all selected brokers for each external scientist.
    all_witnesses = {w["scientist_id"]: w for witnesses in witnesses_by_broker.values()
                     for w in witnesses}
    titles = {d["id"]: d.get("title", "") for p in data["professors"] for d in p["papers"]}
    topics = []
    for c in range(k):
        idxs = np.flatnonzero(labels == c)
        examples = sorted(idxs, key=lambda i: (-float(documents[i] @ centers[c]), paper_ids[i]))[:3]
        topics.append({
            "id": c, "paper_count": len(idxs),
            "representative_papers": [
                {"paper_id": paper_ids[i], "title": titles.get(paper_ids[i], "")}
                for i in examples],
            "source_cluster": c == source_cluster,
            "project_cosine": round(float(project_cos[c]), 7),
            "eligible_external_scientist_count": sum(
                w["scientist_primary_cluster"] == c for w in all_witnesses.values()),
        })
    return {
        "paper_cluster": cluster_of_paper,
        "profiles": profiles,
        "primary_clusters": primary,
        "source_cluster": source_cluster,
        "home_requirement": (requirements[home_requirement]["id"]
                             if home_requirement is not None else None),
        "witnesses_by_broker": witnesses_by_broker,
        "relevant_scientists": all_witnesses,
        "topics": topics,
        "settings": {
            "model": "requirement_relevant_new_open_wedges_harmonic_v1",
            "cluster_source": "precomputed_ncut",
            "actual_clusters": k,
            "source_cluster": source_cluster,
            "initiator_primary_requirement": (requirements[home_requirement]["id"]
                                               if home_requirement is not None else None),
            "eligible_boundary_brokers": len(witnesses_by_broker),
            "distinct_relevant_external_scientists": len(all_witnesses),
            "direct_link_unit_alpha0": 1.0,
            "intermediary_payoff": "2 * scientific_relevance / number_of_two_hop_intermediaries",
        },
    }


class Objective:
    """Mode-selectable scientific / structural-hole objective.

    The team contains the initiator plus selected additional professors.
    Each proposed initiator--broker edge is evaluated on the FULL team graph:
    new edges can create competing intermediaries or close open wedges.
    Observed coauthorship edges are never modified.
    """

    def __init__(self, initiator, graph, scores, weights, *, max_additional=3,
                 lambda_network=0.25, topic_brokerage=None, objective_mode="combined",
                 gamma_team_cost=0.05, team_cost_exponent=1.5):
        if initiator not in graph:
            raise ValueError("Unknown initiator")
        if max_additional < 0 or not math.isfinite(lambda_network) or lambda_network < 0:
            raise ValueError("max_additional and lambda_network must be nonnegative")
        if not math.isfinite(gamma_team_cost) or gamma_team_cost < 0:
            raise ValueError("gamma_team_cost must be finite and nonnegative")
        if not math.isfinite(team_cost_exponent) or team_cost_exponent <= 0:
            raise ValueError("team_cost_exponent must be finite and positive")
        if topic_brokerage is None:
            raise ValueError("NCUT structural-hole brokerage data must be computed first")
        if objective_mode not in ("science", "brokerage", "combined"):
            raise ValueError("objective_mode must be 'science', 'brokerage', or 'combined'")
        self.objective_mode = objective_mode
        self.u, self.g, self.scores = initiator, graph, scores
        self.w = np.asarray(weights, dtype=np.float64)
        if len(self.w) == 0 or abs(float(self.w.sum()) - 1) > 1e-6:
            raise ValueError("weights must be nonempty and normalized")
        if any(p not in scores for p in graph.nodes):
            raise ValueError("Missing professor score vector")
        self.max_additional = int(max_additional)
        self.lambda_network = float(lambda_network)
        self.gamma_team_cost = float(gamma_team_cost)
        self.team_cost_exponent = float(team_cost_exponent)
        self.topic_brokerage = topic_brokerage
        self.witnesses = topic_brokerage["witnesses_by_broker"]
        self.original_neighbors = {p: frozenset(graph.neighbors(p)) for p in graph.nodes}
        self.initiator_neighbors = self.original_neighbors[initiator]
        distinct_witnesses = topic_brokerage["relevant_scientists"]
        self.network_normalizer = (
            float(self.max_additional) +
            2.0 * sum(w["relevance"] for w in distinct_witnesses.values())
        ) if self.witnesses and self.max_additional > 0 else 0.0
        self.topic_brokerage["settings"]["normalization_upper_bound"] = self.network_normalizer

    def valid(self, additional):
        members = set(additional)
        return (len(members) <= self.max_additional and self.u not in members
                and members.issubset(self.g.nodes))

    @lru_cache(maxsize=100000)
    def science(self, additional: frozenset):
        members = sorted(additional | {self.u})
        mat = np.vstack([self.scores[p] for p in members])
        return float(self.w @ mat.max(axis=0))

    def _open_wedges(self, additional):
        """Yield (broker, relevant-scientist evidence, r_us) on proposed graph.

        With only new initiator--member edges, N_T(u)=N_G(u) union T. For s != u,
        intersecting that set with N_G(s) counts the same two-hop paths as
        materializing G_T, without copying the entire collaboration graph.
        """
        proposed_neighbors = self.initiator_neighbors | frozenset(additional)
        for b in sorted(additional):
            if b in self.initiator_neighbors:
                continue  # Not a newly created direct link.
            for scientist in self.witnesses.get(b, ()):
                s = scientist["scientist_id"]
                if s in proposed_neighbors:
                    continue  # An existing/proposed u--s edge closes this wedge.
                r_us = len(proposed_neighbors & self.original_neighbors[s])
                if r_us:
                    yield b, scientist, r_us

    @lru_cache(maxsize=100000)
    def network(self, additional: frozenset):
        if not additional or self.network_normalizer <= EPS:
            return 0.0
        # Each eligible new u--b edge gets +1 only if it creates at least one
        # relevant open wedge. Each wedge contributes 2*g_q(s)/r_us.
        active_brokers = set()
        intermediary = 0.0
        for b, scientist, r_us in self._open_wedges(additional):
            active_brokers.add(b)
            intermediary += 2.0 * scientist["relevance"] / r_us
        raw = len(active_brokers) + intermediary
        return float(np.clip(raw / self.network_normalizer, 0.0, 1.0))

    @lru_cache(maxsize=100000)
    def cost(self, additional: frozenset):
        """Coordination cost; count selected collaborators, not observed edges."""
        return self.gamma_team_cost * len(additional)**self.team_cost_exponent

    @lru_cache(maxsize=100000)
    def combined(self, additional: frozenset):
        """Three-term combined score, independent of the active search mode."""
        return (self.science(additional) + self.lambda_network * self.network(additional)
                - self.cost(additional))

    @lru_cache(maxsize=100000)
    def value(self, additional: frozenset):
        """Active search objective; greedy, revisions, and ranking all use this."""
        if self.objective_mode == "science":
            return self.science(additional) - self.cost(additional)
        if self.objective_mode == "brokerage":
            return self.network(additional) - self.cost(additional)
        return self.combined(additional)

    def components(self, additional):
        additional = frozenset(additional)
        if not self.valid(additional):
            raise ValueError("Invalid proposed team")
        return {"scientific": self.science(additional),
                "brokerage": self.network(additional),
                "team_cost": self.cost(additional),
                "combined": self.combined(additional),
                "objective": self.value(additional)}

    def marginal(self, candidate, additional):
        team = frozenset(additional)
        if candidate in team or candidate == self.u or len(team) >= self.max_additional:
            return float("-inf")
        return self.value(team | {candidate}) - self.value(team)

    def brokerage_explanation(self, candidate, team):
        """Actual proposed brokerage paths, with observed coauthors and papers."""
        paths = []
        for b, s, r_us in self._open_wedges(frozenset(team)):
            if b != candidate:
                continue
            observed = self.g[b][s["scientist_id"]]
            raw_payoff = 2.0 * s["relevance"] / r_us
            paths.append({
                "broker_id": b,
                "new_collaboration_edge": {"source": self.u, "target": b},
                "observed_coauthor_edge": {
                    "source": b, "target": s["scientist_id"],
                    "paper_ids": observed.get("paper_ids", []),
                    "weight": observed.get("weight"),
                    "last_year": observed.get("last_year"),
                },
                "external_scientist_id": s["scientist_id"],
                "external_scientist_name": s["scientist_name"],
                "external_scientist_primary_cluster": s["scientist_primary_cluster"],
                "requirement_id": s["requirement_id"],
                "requirement_description": s["requirement_description"],
                "initiator_requirement_score": round(s["initiator_requirement_score"], 7),
                "scientist_outside_paper_score": round(s["scientist_outside_paper_score"], 7),
                "relevance": round(s["relevance"], 7),
                "two_hop_intermediaries": r_us,
                "raw_intermediary_payoff": round(raw_payoff, 7),
                "normalized_intermediary_payoff": round(
                    raw_payoff / self.network_normalizer, 7),
                "scientific_supporting_paper": s["supporting_paper"],
            })
        paths.sort(key=lambda x: (-x["raw_intermediary_payoff"], x["external_scientist_id"]))
        return paths


def _event(obj, run, round_index, phase, action, before, after, **details):
    before, after = frozenset(before), frozenset(after)
    evt = {"round": round_index, "phase": phase, "action": action,
           "additional_before": sorted(before), "additional_after": sorted(after),
           "scientific_after": round(obj.science(after), 7),
           "brokerage_after": round(obj.network(after), 7),
           "team_cost_after": round(obj.cost(after), 7),
           "combined_after": round(obj.combined(after), 7),
           "combined_gain": round(obj.combined(after)-obj.combined(before), 7),
           "objective_after": round(obj.value(after), 7),
           "objective_gain": round(obj.value(after)-obj.value(before), 7)}
    evt.update(details)
    run["events"].append(evt)
    run["visited"].add(after)


def sequential_search(candidates, obj, *, seed, top_r=4, max_rounds=12,
                      min_gain=1e-9, randomized=True, forced_first=None):
    """Randomized restricted-candidate greedy + immediately accepted local edits.

    Later choices depend on previously selected people. Randomized order affects
    discovery paths; final objective is order invariant.
    """
    rng = random.Random(seed)
    run = {"seed": seed, "search_type": "randomized" if randomized else "greedy",
           "forced_first": forced_first, "events": [], "rounds": [],
           "visited": {frozenset()}}
    team = frozenset()
    if forced_first is not None:
        if forced_first not in candidates or obj.max_additional == 0:
            raise ValueError("Invalid forced first selection")
        new = team | {forced_first}
        _event(obj, run, 0, "construction", "forced_first", team, new, candidate=forced_first)
        team = new
    while len(team) < obj.max_additional:
        ranked = sorted(((obj.marginal(p, team), p) for p in candidates if p not in team),
                        key=lambda x: (-x[0], x[1]))
        eligible = [(gain, p) for gain, p in ranked if gain > min_gain]
        if not eligible:
            break
        gain, chosen = rng.choice(eligible[:top_r]) if randomized else eligible[0]
        new = team | {chosen}
        _event(obj, run, 0, "construction", "add", team, new,
               candidate=chosen, marginal_gain=round(gain, 7))
        team = new
    run["constructed_additional"] = sorted(team)
    for round_num in range(1, max_rounds + 1):
        changed = 0
        attempts = 0
        # Re-evaluate after every accepted edit; do not score from an old team.
        for candidate in rng.sample(candidates, len(candidates)) if randomized else candidates:
            if candidate in team:
                continue
            proposals = []
            if len(team) < obj.max_additional:
                proposals.append(("add", team | {candidate}, None))
            removals = rng.sample(sorted(team), len(team)) if randomized else sorted(team)
            proposals.extend(("swap", (team - {removed}) | {candidate}, removed)
                             for removed in removals)
            for action, trial, removed in proposals:
                attempts += 1
                gain = obj.value(trial)-obj.value(team)
                if gain > min_gain:
                    before = team
                    team = trial
                    _event(obj, run, round_num, "revision", action, before, team,
                           candidate=candidate, removed=removed)
                    changed += 1
                    break
        for removed in (rng.sample(sorted(team), len(team)) if randomized else sorted(team)):
            trial = team-{removed}
            attempts += 1
            if obj.value(trial)-obj.value(team) > min_gain:
                before = team
                team = trial
                _event(obj, run, round_num, "revision", "remove", before, team, removed=removed)
                changed += 1
        run["rounds"].append({"round": round_num, "attempted_edits": attempts,
                              "accepted_edits": changed, "team": sorted(team),
                              "score": round(obj.value(team), 7)})
        if changed == 0:
            break
    run["final_additional"] = sorted(team)
    run["final_score"] = round(obj.value(team), 7)
    return run


def nondominated(teams, obj):
    """Pareto nondominance within discovered pool; ties are both nondominated."""
    teams = list(teams)
    coords = {t: (obj.science(t), obj.network(t)) for t in teams}
    frontier = set()
    for t in teams:
        s, b = coords[t]
        if not any((coords[o][0] >= s-EPS and coords[o][1] >= b-EPS and
                    (coords[o][0] > s+EPS or coords[o][1] > b+EPS))
                   for o in teams if o != t):
            frontier.add(t)
    return frontier


def team_record(team, obj, profs, requirements, selected_evidence, evidence_min_score=0.0):
    team = frozenset(team)
    full = [obj.u] + sorted(team)
    comps = obj.components(team)
    need_details = []
    for j, req in enumerate(requirements):
        owner = min(full, key=lambda p: (-obj.scores[p][j], p))
        best = selected_evidence[owner][j]
        need_details.append({"requirement_id": req["id"], "description": req["description"],
                             "weight": req["weight"], "team_quality": round(float(obj.scores[owner][j]), 7),
                             "best_professor_id": owner,
                             "best_professor_name": profs[owner]["name"],
                             "best_professor_departments": profs[owner].get("departments", ""),
                             "best_paper": best})
    contributions = []
    for p in sorted(team):
        without = team-{p}
        evidence = []
        for j, req in enumerate(requirements):
            if obj.scores[p][j] + EPS >= evidence_min_score:
                evidence.append({"requirement_id": req["id"],
                                 "professor_requirement_score": round(float(obj.scores[p][j]), 7),
                                 "best_paper": selected_evidence[p][j]})
        contributions.append({"professor_id": p, "name": profs[p]["name"],
                              "departments": profs[p].get("departments", ""),
                              "scientific_leave_one_out": round(obj.science(team)-obj.science(without), 7),
                              "brokerage_leave_one_out": round(obj.network(team)-obj.network(without), 7),
                              "team_cost_leave_one_out": round(obj.cost(team)-obj.cost(without), 7),
                              "combined_leave_one_out": round(obj.combined(team)-obj.combined(without), 7),
                              "objective_leave_one_out": round(obj.value(team)-obj.value(without), 7),
                              "supporting_papers_by_requirement": evidence,
                              "brokerage_path_evidence": obj.brokerage_explanation(p, team)})
    return {"professor_ids": full, "additional_professor_ids": sorted(team),
            # Python tuples become two-element arrays in JSON. Keeping each
            # name beside its department makes recommendation inspection easy.
            "professor_name_department_pairs": [
                (profs[p]["name"], profs[p].get("departments", "")) for p in full],
            "hypothetical_collaboration_links": [
                {"source": obj.u, "source_name": profs[obj.u]["name"],
                 "source_departments": profs[obj.u].get("departments", ""),
                 "target": p, "target_name": profs[p]["name"],
                 "target_departments": profs[p].get("departments", ""), "directed": False,
                 "already_observed_coauthors": obj.g.has_edge(obj.u, p),
                 "would_be_new_edge": not obj.g.has_edge(obj.u, p)}
                for p in sorted(team)],
            "professors": [{"id": p, "name": profs[p]["name"],
                            "departments": profs[p].get("departments", "")} for p in full],
            "additional_count": len(team), "scientific_score": round(comps["scientific"], 7),
            "brokerage_score": round(comps["brokerage"], 7),
            "team_cost": round(comps["team_cost"], 7),
            "unpenalized_combined_score": round(
                comps["scientific"] + obj.lambda_network * comps["brokerage"], 7),
            "combined_score": round(comps["combined"], 7),
            "objective_score": round(comps["objective"], 7),
            "objective_mode": obj.objective_mode,
            "per_requirement": need_details, "contributions": contributions}


def make_query_evidence_graph(heterogeneous, requirements, paper_evidence, min_score=0.05):
    """Ephemeral project view: paper -> query-requirement scientific edges.

    Unlike stable authorship/coauthorship, these relationships are specific to
    ONE input abstract. They are NOT inserted into the observed dataset.
    """
    if not 0 <= min_score <= 1:
        raise ValueError("Query evidence graph minimum score must be in [0,1]")
    nodes = list(heterogeneous["nodes"])
    edges = list(heterogeneous["edges"])
    for req in requirements:
        nodes.append({"id": f"query:{req['id']}", "node_type": "query_requirement",
                      "description": req["description"], "weight": req["weight"]})
    for row in paper_evidence:
        if row["score"] + EPS < min_score or row["score"] <= 0:
            continue
        edges.append({"source": f"paper:{row['paper_id']}",
                      "target": f"query:{row['requirement_id']}",
                      "edge_type": "query_scientific_evidence",
                      "directed": True, "score": row["score"],
                      "relationship_candidate": row["relationship_candidate"],
                      "supporting_abstract_sentence": row["supporting_abstract_sentence"],
                      "supporting_passage": row["supporting_passage"],
                      "supporting_passage_source": row["supporting_passage_source"],
                      "document_cosine": row["document_cosine"],
                      "project_document_cosine": row["project_document_cosine"],
                      "sentence_cosine": row["sentence_cosine"]})
    return {"nodes": nodes, "edges": edges,
            "note": "Project-specific paper-to-requirement evidence edges. Not observed collaborations or proven knowledge transfer."}


def recommend(data, query, *, encoder=None, max_additional=3, lambda_network=0.25,
              gamma_team_cost=0.05, team_cost_exponent=1.5,
              threshold_low=None, threshold_high=None,
              evidence_label_threshold=None, restarts=30, top_r=4,
              max_rounds=12, min_gain=1e-9,
              n_teams=5, seed=42, exact_check_max_candidates=0,
              objective_mode="combined", similarity_transform="rbf",
              rbf_beta=2.0, label_raw_cosine_cutoff=0.60,
              embedding_cache_dir=None, topic_cluster_dir=None, _prepared=None):
    ids = validate_dataset(data)
    reqs = resolve_requirements(query, ids)
    if encoder is None:
        encoder = TextEncoder()
    if restarts < 0 or top_r < 1 or max_rounds < 0 or (n_teams is not None and n_teams < 1):
        raise ValueError("Invalid search parameters")
    if objective_mode not in ("science", "brokerage", "combined"):
        raise ValueError("objective_mode must be 'science', 'brokerage', or 'combined'")
    if min_gain < 0 or exact_check_max_candidates < 0:
        raise ValueError("Gains and exact cap must be nonnegative")
    if _prepared is None:
        scores, evidence, paper_rows, calibration, retrieval = score_papers(
            data, reqs, encoder, threshold_low, threshold_high,
            evidence_label_threshold, project_abstract=query.get("abstract"),
            cache_root=embedding_cache_dir, return_retrieval_vectors=True,
            similarity_transform=similarity_transform, rbf_beta=rbf_beta,
            label_raw_cosine_cutoff=label_raw_cosine_cutoff)
        graph = make_collaboration_graph(data)
    else:
        scores, evidence, paper_rows, calibration, retrieval, graph, topics = _prepared
    u = query["initiator_id"]
    profs = {p["id"]: p for p in data["professors"]}
    weights = [r["weight"] for r in reqs]
    if _prepared is None:
        topics = build_topic_brokerage(data, graph, reqs, scores, u, retrieval,
                                       paper_rows, precomputed_dir=topic_cluster_dir)
    objective_class = Objective if _prepared is None else CudaObjective
    obj = objective_class(u, graph, scores, weights, max_additional=max_additional,
                    lambda_network=lambda_network, topic_brokerage=topics,
                    objective_mode=objective_mode, gamma_team_cost=gamma_team_cost,
                    team_cost_exponent=team_cost_exponent)
    candidates = sorted(set(profs)-{u})
    if _prepared is not None:
        obj.evaluate_many(frozenset({b}) for b in topics["witnesses_by_broker"])
    singleton_brokerage_values = [obj.network(frozenset({b}))
                                 for b in topics["witnesses_by_broker"]]
    maximum_singleton_brokerage = max(singleton_brokerage_values, default=0.0)
    positive_singleton_brokers = sum(v > EPS for v in singleton_brokerage_values)
    if _prepared is not None:
        runs = batched_search(candidates, obj, seed=seed, restarts=restarts,
                              top_r=top_r, max_rounds=max_rounds, min_gain=min_gain)
    else:
        runs = [sequential_search(candidates, obj, seed=seed, top_r=top_r,
                                  max_rounds=max_rounds, min_gain=min_gain, randomized=False)]
        for k in range(restarts):
            forced = candidates[k] if k < len(candidates) and max_additional > 0 else None
            runs.append(sequential_search(candidates, obj, seed=seed+k+1, top_r=top_r,
                                          max_rounds=max_rounds, min_gain=min_gain,
                                          randomized=True, forced_first=forced))
    discovered = {team for run in runs for team in run["visited"]}
    greedy_visited = runs[0]["visited"]
    randomized_visited = set().union(*(run["visited"] for run in runs[1:])) if len(runs) > 1 else set()
    final_teams = {frozenset(run["final_additional"]) for run in runs}
    exact = None
    if exact_check_max_candidates and len(candidates) <= exact_check_max_candidates:
        all_teams = {frozenset(s) for k in range(min(max_additional, len(candidates))+1)
                     for s in itertools.combinations(candidates, k)}
        discovered |= all_teams
        exact = {"enumerated_team_count": len(all_teams),
                 "best_objective": round(max(obj.value(s) for s in all_teams), 7)}
    frontier = nondominated(discovered, obj)
    if objective_mode == "combined":
        order = lambda t: (-obj.value(t), -obj.science(t), -obj.network(t),
                           len(t), tuple(sorted(t)))
    else:
        # Do not use the disabled component as a tie-breaker.
        order = lambda t: (-obj.value(t), len(t), tuple(sorted(t)))
    # Include intermediate visited states (including forced-first teams) as
    # alternatives. Every rank uses the same penalized objective, without a
    # semantic-coverage eligibility filter or special treatment for rank 1.
    ranked = sorted(discovered, key=order)
    picks = ranked if n_teams is None else ranked[:n_teams]
    teams = []
    for idx, team in enumerate(picks, 1):
        if _prepared is None or idx == 1:
            record = team_record(team, obj, profs, reqs, evidence,
                                 evidence_min_score=calibration["label_score_threshold"])
        else:
            full = [u] + sorted(team)
            record = {"professor_ids": full, "additional_professor_ids": sorted(team),
                      "professor_name_department_pairs": [(profs[p]["name"], profs[p].get("departments", "")) for p in full],
                      "additional_count": len(team), "objective_mode": objective_mode,
                      "scientific_score": round(obj.science(team), 7),
                      "brokerage_score": round(obj.network(team), 7),
                      "team_cost": round(obj.cost(team), 7),
                      "unpenalized_combined_score": round(obj.science(team)+lambda_network*obj.network(team), 7),
                      "combined_score": round(obj.combined(team), 7),
                      "objective_score": round(obj.value(team), 7)}
        record.update({"rank": idx, "is_default": idx == 1,
                       "pareto_nondominated_in_discovered_pool": team in frontier,
                       "seen_as_final_run_team": team in final_teams,
                       "visited_by_greedy": team in greedy_visited,
                       "visited_by_randomized_search": team in randomized_visited})
        teams.append(record)
    # Sets are used internally to deduplicate path states; do not serialize them.
    for run in runs:
        run["visited_unique_team_count"] = len(run["visited"])
        del run["visited"]
    returned_origin_counts = {
        "greedy_only": sum(t["visited_by_greedy"] and
                           not t["visited_by_randomized_search"] for t in teams),
        "randomized_only": sum(t["visited_by_randomized_search"] and
                               not t["visited_by_greedy"] for t in teams),
        "both": sum(t["visited_by_greedy"] and
                    t["visited_by_randomized_search"] for t in teams),
        "neither": sum(not t["visited_by_greedy"] and
                       not t["visited_by_randomized_search"] for t in teams),
    }
    result = {"project_title": query.get("title", ""), "initiator_id": u,
              "initiator_name": profs[u]["name"],
              "initiator_departments": profs[u].get("departments", ""),
              "model": "paper_evidence_qwen3_structural_holes_v1", "encoder_backend": encoder.backend,
              "encoder_model": encoder.model,
              "max_additional_professors": max_additional,
              "max_team_size_including_initiator": max_additional+1,
              "lambda_network": lambda_network,
              "gamma_team_cost": gamma_team_cost,
              "team_cost_exponent": team_cost_exponent,
              "team_cost_definition": "gamma_team_cost * additional_count**team_cost_exponent",
              "objective_mode": objective_mode,
              "objective_definition": {
                  "science": "F(T) - gamma_team_cost * |T|**team_cost_exponent",
                  "brokerage": "B(T) - gamma_team_cost * |T|**team_cost_exponent",
                  "combined": "F(T) + lambda_network * B(T) - gamma_team_cost * |T|**team_cost_exponent"}[objective_mode],
              "raw_similarity_calibration": calibration,
              "maximum_singleton_brokerage": round(maximum_singleton_brokerage, 9),
              "positive_singleton_broker_count": positive_singleton_brokers,
              "relationship_label_threshold": calibration["label_score_threshold"],
              "input_data_summary": data.get("source_summary"),
              "requirement_count": len(reqs),
              "initiator_only_scientific_score": round(obj.science(frozenset()), 7),
              "initiator_only_brokerage_score": 0.,
              "brokerage_method": topics["settings"],
              "brokerage_definition": (
                  "A selected boundary professor becomes a new intermediary on the open wedge "
                  "initiator--broker--observed external coauthor. The coauthor must have "
                  "outside-source-cluster publication evidence improving a different project "
                  "requirement. Each newly created broker edge receives direct-link benefit "
                  "1 if it opens a relevant wedge; each wedge receives 2*relevance/r_us. "
                  "The team payoff is divided by a fixed data-dependent upper bound. "
                  "This is a project-conditioned extension of Kleinberg-style harmonic "
                  "structural-hole payoff, not the original network game."),
              "source_and_destination_topics": topics["topics"],
              "discovered_unique_team_count": len(discovered),
              "greedy_visited_unique_team_count": len(greedy_visited),
              "randomized_visited_unique_team_count": len(randomized_visited),
              "returned_team_search_origin_counts": returned_origin_counts,
              "number_of_search_runs": len(runs),
              "pareto_frontier_count": len(frontier), "recommended_teams": teams,
              "selected_default_team": teams[0],
              "exact_check": exact,
              "warnings": [
                  "Paper similarity is a retrieval proxy, not verified expertise or individual author contribution.",
                  "Similarity/complementary labels are tentative and should be manually evaluated.",
                  "NCUT clusters are unsupervised heuristics; review the source and external scientists' clusters for topic coherence.",
                  "Only observed broker-scientist edges support proposed intermediary paths; no future introductions are guaranteed.",
                  "Brokerage extends Kleinberg-style harmonic open-wedge payoff with requirement relevance; it is not the paper's exact network game.",
                  "All proposed u-to-candidate edges are hypothetical; the observed graph is unchanged.",
                  "All teams are ranked by the active objective including team cost; rank 1 is the default. No scientific-tolerance filter is applied.",
                  "Requirements were decomposed by generative Qwen3 from the proposal abstract; Qwen3-Embedding scores paper evidence.",
                  "Scores use a configured monotonic transform of paper cosine, not a calibrated probability of expertise.",
                  "Title-only papers use the title as the evidence passage; title-based evidence is less detailed than abstract-based evidence."
              ]}
    professor_directory = [
        {"professor_id": p, "name": profs[p]["name"],
         "departments": profs[p].get("departments", "")}
        for p in sorted(profs)
    ]
    return {"result": result,
            "professor_directory": professor_directory,
            "topic_papers": [{"paper_id": pid, "cluster_id": int(topics["paper_cluster"][pid])}
                             for pid in retrieval["paper_ids"]],
            "paper_evidence": paper_rows,
            "trace": {"objective_mode": objective_mode,
                      "greedy": runs[0], "randomized_runs": runs[1:]}}


def export_results(folder, artifacts, *, shared_files=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # These were duplicate representations or large derived graphs. Remove
    # stale copies so a rerun leaves the output directory in its new compact
    # form. Their useful information remains in the retained files below.
    for filename in ("requirements.json", "graph.json", "professor_directory.json",
                     "professor_directory.csv", "query_evidence_graph.json",
                     "paper_evidence.json", "paper_evidence.csv", "rounds.csv"):
        path = folder / filename
        if path.exists():
            path.unlink()
    # Compact metadata and one detailed selected team replace the large dumps.
    save_json(folder/"run_metadata.json", {k: v for k, v in artifacts["result"].items()
                                          if k not in ("recommended_teams", "selected_default_team")})
    save_json(folder/"selected_team.json", artifacts["result"]["selected_default_team"])
    for key, filename in [("topic_papers", "paper_topic_assignments.json"),
                          ("trace", "trace.json")]:
        if shared_files and filename in shared_files:
            _link_shared_file(folder/filename, shared_files[filename])
        else:
            save_json(folder/filename, artifacts[key])
    directory = {row["professor_id"]: row for row in artifacts["professor_directory"]}
    # Full paper-by-requirement evidence remains available in memory for
    # scoring and brokerage, but is intentionally not exported: the table has
    # one row per paper/requirement pair and can occupy hundreds of MB per run.
    with (folder/"recommended_teams.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["rank", "professor_ids", "professor_name_department_pairs",
                "additional_count", "objective_mode", "objective_score", "scientific_score",
                "brokerage_score", "team_cost", "unpenalized_combined_score", "combined_score", "is_default",
                "pareto_nondominated_in_discovered_pool",
                "visited_by_greedy", "visited_by_randomized_search", "seen_as_final_run_team"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for team in artifacts["result"]["recommended_teams"]:
            writer.writerow({
                **{k: team[k] for k in cols if k not in
                   ("professor_ids", "professor_name_department_pairs")},
                "professor_ids": ";".join(team["professor_ids"]),
                "professor_name_department_pairs": json.dumps(
                    team["professor_name_department_pairs"], ensure_ascii=False),
            })
    with (folder/"recommended_edges.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["source", "source_professor", "target", "target_professor",
                "already_observed_coauthors", "scientific_leave_one_out",
                "brokerage_leave_one_out", "team_cost_leave_one_out", "combined_leave_one_out", "objective_leave_one_out"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        chosen = artifacts["result"]["selected_default_team"]
        for p in chosen["contributions"]:
            source = artifacts["result"]["initiator_id"]
            p_id = p["professor_id"]
            link = next(link for link in chosen["hypothetical_collaboration_links"] if link["target"] == p_id)
            writer.writerow({"source": source,
                             "source_professor": repr((directory[source]["name"],
                                                       directory[source]["departments"])),
                             "target": p_id,
                             "target_professor": repr((directory[p_id]["name"],
                                                       directory[p_id]["departments"])),
                             "already_observed_coauthors": link["already_observed_coauthors"],
                             **{key: p[key] for key in cols[5:]}})


def evolve(data, updates):
    """Create a new observed-data snapshot. Recommendations NEVER become facts."""
    validate_dataset(data)
    new = deepcopy(data)
    by_id = {p["id"]: p for p in new["professors"]}
    for p in updates.get("new_professors", []):
        if p["id"] in by_id:
            raise ValueError(f"Existing professor id: {p['id']}")
        new["professors"].append(p)
        by_id[p["id"]] = p
    for item in updates.get("new_papers", []):
        pid = item["professor_id"]
        p = by_id[pid]
        if all(x["id"] != item["paper"]["id"] for x in p["papers"]):
            p["papers"].append(item["paper"])
    seen = {frozenset((e["source"], e["target"])) for e in new.get("coauthorship_edges", [])}
    for e in updates.get("new_collaborations", []):
        key = frozenset((e["source"], e["target"]))
        if key not in seen:
            new.setdefault("coauthorship_edges", []).append(e)
            seen.add(key)
    new["version"] = int(data.get("version", 1))+1
    new.setdefault("update_log", []).append({"version": new["version"],
                                               "note": updates.get("note", "Verified observed-data update")})
    validate_dataset(new)
    return new


def _load_configured_data():
    """Choose between the bundled four-file dataset and the legacy JSON format."""
    if USE_LEGACY_JSON:
        return apply_missing_abstract_policy(load_json(LEGACY_DATA_JSON), MISSING_ABSTRACT)
    return load_faculty_files(NODES_CSV, AUTHORSHIPS_CSV, PAPERS_JSONL_GZ,
                              FACULTY_EDGES_CSV, missing_abstract=MISSING_ABSTRACT)


def _original_main():
    """Run using the editable SETTINGS section above (no CLI arguments)."""
    if MISSING_ABSTRACT not in MISSING_ABSTRACT_CHOICES:
        raise ValueError(f"MISSING_ABSTRACT must be one of {MISSING_ABSTRACT_CHOICES}")
    if ACTION not in ("recommend", "inspect-data", "decompose", "evolve"):
        raise ValueError(f"Unknown ACTION: {ACTION!r}")

    if ACTION == "inspect-data":
        data = _load_configured_data()
        if USE_LEGACY_JSON:
            print(f"Validated legacy faculty JSON: {LEGACY_DATA_JSON}")
            print(f"Professors: {len(data['professors'])}")
        else:
            print(json.dumps(data["source_summary"], indent=2))
        print("Input validation successful. No Qwen3 model was loaded.")
        return

    if ACTION == "evolve":
        updated = evolve(load_json(LEGACY_DATA_JSON), load_json(EVOLVE_UPDATE_JSON))
        save_json(UTILITY_OUTPUT_JSON, updated)
        print(f"Observed snapshot updated to version {updated['version']}: {UTILITY_OUTPUT_JSON}")
        return

    # Qwen receives only query["abstract"], never papers or graph data.
    from qwen_requirements import decompose_query
    raw_query = load_json(QUERY_JSON)
    query = decompose_query(raw_query, model_name=QWEN_GENERATIVE_MODEL)
    if ACTION == "decompose":
        save_json(UTILITY_OUTPUT_JSON, query)
        print(f"Qwen3 generated {len(query['requirements'])} requirements: {UTILITY_OUTPUT_JSON}")
        return

    # For ACTION="recommend", use the Qwen response DIRECTLY (no manual merge).
    # Save the exact augmented query for traceability/review.
    generated_query_path = OUTPUT_DIR / "qwen_decomposed_query.json"
    save_json(generated_query_path, query)
    print(f"Qwen3 generated {len(query['requirements'])} requirements: {generated_query_path}")

    data = _load_configured_data()
    if not USE_LEGACY_JSON:
        print("Loaded input files:", json.dumps(data["source_summary"], indent=2))

    artifacts = recommend(data, query,
                          encoder=TextEncoder(model=QWEN_MODEL),
                          max_additional=MAX_ADDITIONAL,
                          lambda_network=LAMBDA_NETWORK,
                          gamma_team_cost=GAMMA_TEAM_COST, team_cost_exponent=TEAM_COST_EXPONENT,
                          objective_mode=OBJECTIVE_MODE,
                          threshold_low=THRESHOLD_LOW,
                          threshold_high=THRESHOLD_HIGH,
                          evidence_label_threshold=EVIDENCE_LABEL_THRESHOLD,
                          similarity_transform=SIMILARITY_TRANSFORM,
                          rbf_beta=RBF_BETA,
                          label_raw_cosine_cutoff=EVIDENCE_LABEL_RAW_COSINE,
                          restarts=RESTARTS, top_r=TOP_R, max_rounds=MAX_ROUNDS,
                          n_teams=N_TEAMS,
                          exact_check_max_candidates=EXACT_CHECK_MAX_CANDIDATES,
                          embedding_cache_dir=EMBEDDING_CACHE_DIR if USE_EMBEDDING_CACHE else None,
                          topic_cluster_dir=PRECOMPUTED_TOPIC_CLUSTERS_DIR,
                          seed=SEED)
    export_results(OUTPUT_DIR, artifacts)
    result = artifacts["result"]
    print(f"Objective mode: {result['objective_mode']} | "
          f"Found {result['discovered_unique_team_count']} unique visited teams "
          f"(greedy visited {result['greedy_visited_unique_team_count']}, "
          f"randomized runs visited {result['randomized_visited_unique_team_count']}); "
          f"returned {len(result['recommended_teams'])}")
    origins = result["returned_team_search_origin_counts"]
    print("Returned-team origins: "
          f"greedy only={origins['greedy_only']}, "
          f"randomized only={origins['randomized_only']}, "
          f"both={origins['both']}, neither={origins['neither']}")
    if result["initiator_only_scientific_score"] >= 1.0 - 1e-7:
        print("WARNING: initiator alone has (almost) perfect scientific coverage; "
              "the current brokerage witness rule requires external improvement "
              "over initiator scores and can therefore produce all-zero brokerage.")
    print(f"Similarity transform: {result['raw_similarity_calibration']['method']} "
          f"(beta={result['raw_similarity_calibration']['rbf_beta']})")
    print(f"Initiator-only science: {result['initiator_only_scientific_score']:.6f}")
    print("Brokerage diagnostic: "
          f"eligible boundary brokers={result['brokerage_method']['eligible_boundary_brokers']}, "
          f"relevant external scientists={result['brokerage_method']['distinct_relevant_external_scientists']}")
    print(f"Positive brokerage singleton candidates: {result['positive_singleton_broker_count']} "
          f"| max singleton brokerage: {result['maximum_singleton_brokerage']:.8f}")
    for team in result["recommended_teams"]:
        members = "; ".join(
            f"{p['name']} ({p['departments'] or 'department unavailable'}, {p['id']})"
            for p in team["professors"])
        print(f"  #{team['rank']} {members}: "
              f"science={team['scientific_score']:.6f} "
              f"brokerage={team['brokerage_score']:.6f} "
              f"cost={team['team_cost']:.6f} "
              f"combined={team['combined_score']:.6f} "
              f"objective={team['objective_score']:.6f} "
              f"[greedy={team['visited_by_greedy']}, "
              f"randomized={team['visited_by_randomized_search']}]")
    print(f"Saved to {OUTPUT_DIR}")



def _fast_loo_filter(data, held_out_id):
    """In-memory target-only removal; no modification of CSV, cache or graph files."""
    # Publications and source records are read-only; copy only the containers
    # changed by this holdout so CPU workers can share the full corpus safely.
    new = {**data, "professors": [{**p, "papers": list(p["papers"])}
                                for p in data["professors"]]}
    removed_from = []
    for prof in new["professors"]:
        if any(str(p["id"]) == held_out_id for p in prof["papers"]):
            removed_from.append(prof["id"])
        prof["papers"] = [p for p in prof["papers"] if str(p["id"]) != held_out_id]
    if not removed_from:
        raise ValueError(f"Held-out paper {held_out_id} was not found in loaded publications")
    affected = set(removed_from)
    remaining = {p["id"]: {str(paper["id"]) for paper in p["papers"]}
                 for p in new["professors"]}
    cleaned = []
    removed_edges = 0
    for original in new.get("coauthorship_edges", []):
        a, b = original["source"], original["target"]
        if a not in affected or b not in affected:
            cleaned.append(original)  # Unaffected observed edge, bit-for-bit.
            continue
        joint_remaining = remaining[a] & remaining[b]
        tracked = original.get("paper_ids")
        if isinstance(tracked, (list, tuple, set)):
            # Use the source edge's tracked paper support if available.
            tracked_remaining = [p for p in tracked if str(p) != held_out_id]
            if not tracked_remaining and not joint_remaining:
                removed_edges += 1
                continue
            revised = dict(original)
            revised["paper_ids"] = tracked_remaining
            if held_out_id in {str(p) for p in tracked}:
                if isinstance(revised.get("weight"), (int, float)):
                    revised["weight"] = max(0, revised["weight"] - 1)
                # The original last_year might be attributed to target.
                revised.pop("last_year", None)
            cleaned.append(revised)
        elif joint_remaining:
            # Other publication(s) still support the observed link.
            revised = dict(original)
            if isinstance(revised.get("weight"), (int, float)):
                revised["weight"] = max(0, revised["weight"] - 1)
            revised.pop("last_year", None)
            cleaned.append(revised)
        else:
            # This edge has no other evidence in the loaded corpus.
            removed_edges += 1
    new["coauthorship_edges"] = cleaned
    new["source_summary"] = {
        **(new.get("source_summary") or {}),
        "evaluation_held_out_paper": held_out_id,
        "evaluation_removed_author_ids": sorted(removed_from),
        "evaluation_removed_edges": removed_edges,
    }
    validate_dataset(new)
    return new

def _historical_abstract(data, pid):
    override = HISTORICAL_ABSTRACT_OVERRIDES.get(pid, "").strip()
    if override:
        return override
    texts = {str(paper.get("abstract") or "").strip()
             for prof in data["professors"] for paper in prof["papers"]
             if str(paper["id"]) == pid and str(paper.get("abstract") or "").strip()}
    if len(texts) == 1:
        return texts.pop()
    if len(texts) > 1:
        raise ValueError(f"Conflicting abstracts for {pid}; use HISTORICAL_ABSTRACT_OVERRIDES")
    raise ValueError(f"No abstract in dataset for {pid}; paste into HISTORICAL_ABSTRACT_OVERRIDES")


def _actual_ids(proposal):
    # Ground truth is optional for ongoing proposals, since research may be ongoing.
    for key in ("actual_collaborator_ids", "real_collaborator_ids", "collaborator_ids",
                "ground_truth_collaborator_ids"):
        if key in proposal:
            value = proposal[key]
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f"{key} must be a list of faculty ID strings")
            return sorted(set(value))
    return []


def _evaluate(artifacts, expected_ids):
    result = artifacts["result"]
    initiator = result["initiator_id"]
    truth = sorted(set(expected_ids) - {initiator})
    teams = result["recommended_teams"]
    ranked = []
    for team in teams:
        selected = set(team["additional_professor_ids"])
        ranked.append({"rank": team["rank"], "matches": sorted(selected.intersection(truth)),
                       "recall": len(selected.intersection(truth))/len(truth) if truth else None,
                       "precision": len(selected.intersection(truth))/len(selected) if selected else None,
                       "exact_match": selected == set(truth) if truth else None})
    ranks = {p: next((row["rank"] for row in ranked if p in row["matches"]), None) for p in truth}
    return {"initiator_id": initiator, "actual_collaborator_ids": truth,
            "ground_truth_available": bool(truth),
            "actual_collaborator_best_team_rank": ranks,
            "hit_at_1": any(row["matches"] for row in ranked[:1]) if truth else None,
            "hit_at_5": any(row["matches"] for row in ranked[:5]) if truth else None,
            "hit_at_10": any(row["matches"] for row in ranked[:10]) if truth else None,
            "first_hit_reciprocal_rank": (1 / min(r for r in ranks.values() if r is not None)
                                          if any(r is not None for r in ranks.values()) else 0) if truth else None,
            "default_team_recall": ranked[0]["recall"] if ranked else None,
            "ranked_team_matches": ranked,
            "note": "These metrics measure matching faculty within searched teams, not a separate single-candidate ranking."}


def _run_evaluation_case(base_data, raw_query, case_name, expected_ids=(), held_out=None):
    global FAST_LOO_ACTIVE
    if not isinstance(raw_query.get("abstract"), str) or not raw_query["abstract"].strip():
        raise ValueError(f"{case_name}: query requires a nonempty abstract")
    folder = EVALUATION_OUTPUT_DIR / case_name
    folder.mkdir(parents=True, exist_ok=True)
    FAST_LOO_ACTIVE = bool(held_out and REMOVE_TARGET_PAPER)
    try:
        data = _fast_loo_filter(base_data, held_out) if FAST_LOO_ACTIVE else base_data
        from qwen_requirements import decompose_query
        query = decompose_query(raw_query, model_name=QWEN_GENERATIVE_MODEL)
        save_json(folder / "qwen_decomposed_query.json", query)
        artifacts = recommend(data, query, encoder=TextEncoder(model=QWEN_MODEL),
                              max_additional=MAX_ADDITIONAL, lambda_network=LAMBDA_NETWORK,
                              gamma_team_cost=GAMMA_TEAM_COST, team_cost_exponent=TEAM_COST_EXPONENT,
                              objective_mode=OBJECTIVE_MODE,
                              threshold_low=THRESHOLD_LOW, threshold_high=THRESHOLD_HIGH,
                              evidence_label_threshold=EVIDENCE_LABEL_THRESHOLD,
                              similarity_transform=SIMILARITY_TRANSFORM, rbf_beta=RBF_BETA,
                              label_raw_cosine_cutoff=EVIDENCE_LABEL_RAW_COSINE,
                              restarts=RESTARTS, top_r=TOP_R, max_rounds=MAX_ROUNDS,
                              n_teams=N_TEAMS,
                              exact_check_max_candidates=EXACT_CHECK_MAX_CANDIDATES,
                              embedding_cache_dir=EMBEDDING_CACHE_DIR if USE_EMBEDDING_CACHE else None,
                              topic_cluster_dir=PRECOMPUTED_TOPIC_CLUSTERS_DIR, seed=SEED)
        if held_out and REMOVE_TARGET_PAPER:
            if any(p["paper_id"] == held_out for p in artifacts["paper_evidence"]):
                raise AssertionError("Held-out paper leaked into evidence")
            if any(p["paper_id"] == held_out for p in artifacts["topic_papers"]):
                raise AssertionError("Held-out paper leaked into topic assignments")
        export_results(folder, artifacts)
        assessment = _evaluate(artifacts, expected_ids)
        assessment.update({"case": case_name, "held_out_paper_id": held_out,
                           "paper_removed": bool(held_out and REMOVE_TARGET_PAPER),
                           "cluster_policy": "fixed_full_corpus_ncut_centroids_and_assignments",
                           "cluster_leakage_caveat": "Full-corpus NCUT clusters include the held-out paper's historic influence; this is a FAST approximate leave-one-out test.",
                           "source_files_untouched": True,
                           "original_coauthor_edges_rebuilt_from_surviving_publications": bool(held_out and REMOVE_TARGET_PAPER)})
        save_json(folder / "evaluation.json", assessment)
        print(f"{case_name}: actual ranks={assessment['actual_collaborator_best_team_rank']}; "
              f"hit@5={assessment['hit_at_5']}; output={folder}", flush=True)
        return assessment
    finally:
        FAST_LOO_ACTIVE = False



# FAST_LOO_EXISTING_CACHE_FIX_V2

def _locate_existing_ncut(base_data):
    """Find an existing compatible full-corpus NCUT cache; never recompute."""
    configured = Path(PRECOMPUTED_TOPIC_CLUSTERS_DIR).expanduser()
    required = ("manifest.json", "paper_clusters.jsonl", "centroids.npy")

    # Compare with the original corpus, before removing the evaluation paper.
    # This is exactly cluster_ncut_abstracts.fingerprint_documents's format.
    papers = {str(paper["id"]): paper for professor in base_data["professors"]
              for paper in professor["papers"]}
    digest = hashlib.sha256()
    for pid in sorted(papers):
        paper = papers[pid]
        content = f"{paper.get('title') or ''}. {paper.get('abstract') or ''}".strip(" .")
        row = [pid, hashlib.sha256(content.encode("utf-8")).hexdigest()]
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    full_fingerprint = digest.hexdigest()

    def compatible(folder):
        if not all((folder / name).is_file() for name in required):
            return False
        try:
            manifest = load_json(folder / "manifest.json")
        except (OSError, ValueError):
            return False
        return (manifest.get("status") == "complete"
                and manifest.get("model") == QWEN_MODEL
                and manifest.get("document_count") == len(papers)
                and manifest.get("document_fingerprint_sha256") == full_fingerprint)

    if compatible(configured):
        return configured

    # Search the project's existing caches, not the wider filesystem.
    # Prefer exactly one compatible cache; don't guess among multiple versions.
    candidates = []
    root = BASE_DIR / "embedding_cache"
    if root.is_dir():
        for manifest_file in root.rglob("manifest.json"):
            folder = manifest_file.parent
            if folder != configured and compatible(folder):
                candidates.append(folder)
    matches = sorted(set(candidates))
    if len(matches) == 1:
        print(f"Using EXISTING NCUT clusters: {matches[0]}", flush=True)
        return matches[0]
    if len(matches) > 1:
        paths = "\n  ".join(str(p) for p in matches)
        raise RuntimeError(
            "Multiple existing, compatible NCUT caches found. Set "
            "PRECOMPUTED_TOPIC_CLUSTERS_DIR to the one you previously used:\n  " + paths)
    raise FileNotFoundError(
        "Couldn't locate a compatible EXISTING NCUT cache. Nothing was clustered "
        "or changed. Configured path: " + str(configured) +
        "\nCheck where you saved paper_clusters.jsonl, centroids.npy, and manifest.json. "
        "Set PRECOMPUTED_TOPIC_CLUSTERS_DIR to that folder."
    )



def _cache_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary names also make same-content cache writes safe when
    # independent paper workers happen to share a decomposed query.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name+".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_historical_cases(path):
    """Read data assignments without executing the supplied Python file."""
    assignments = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                        "HISTORICAL_CASES", "PREVIOUS_SIZE_TWO_CASES"):
                    assignments[target.id] = ast.literal_eval(node.value)
    cases = assignments.get("HISTORICAL_CASES", {})
    if not cases:
        raise ValueError(f"No HISTORICAL_CASES in {path}")
    for pid, case in assignments.get("PREVIOUS_SIZE_TWO_CASES", {}).items():
        if pid in cases and cases[pid] != case:
            raise ValueError(f"Conflicting pair definitions for {pid} in {path}")
        cases[pid] = case
    for pid, case in cases.items():
        if len(case.get("authors", [])) != 2:
            raise ValueError(f"{pid}: expected two target faculty")
    return cases


def prepare_requirement_cache(projects, device):
    """One generative-model lifetime, batched missing abstracts, atomic resume."""
    import torch
    from qwen_requirements import SYSTEM_PROMPT, validate_model_output, validate_with_narrow_repair
    config = {"version": 1, "model": QWEN_GENERATIVE_MODEL, "prompt": SYSTEM_PROMPT,
              "max_new_tokens": 1500, "temperatures": [0.4, 0.55, 0.7], "top_p": 0.8,
              "seed": SEED}
    results, missing, failures = {}, [], {}
    for pid, project in projects.items():
        key = _cache_key({**config, "abstract": project["abstract"].strip()})
        path = FAST_CACHE_DIR / "requirements" / f"{key}.json"
        if path.is_file():
            cached = load_json(path)
            if cached.get("key") != key:
                raise ValueError(f"Invalid requirement cache {path}")
            reqs = validate_model_output(json.dumps({"requirements": cached["requirements"]}))
            results[pid] = {"requirements": reqs, "key": key}
        else:
            missing.append((pid, project, key, path))
    print(f"Requirements: {len(results)} cached, {len(missing)} to generate", flush=True)
    if not missing:
        return results, failures
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(QWEN_GENERATIVE_MODEL, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_GENERATIVE_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    torch.manual_seed(SEED)

    def generate_group(items, attempt=0):
        prompts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": item[1]["abstract"].strip()}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for item in items]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit and inputs["input_ids"].shape[1] + 1500 > limit:
            if len(items) > 1:
                del inputs
                for item in items:
                    generate_group([item], attempt)
                return
            failures[items[0][0]] = "Abstract exceeds model context; no truncation applied"
            return
        out_of_memory = False
        try:
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=1500, do_sample=True,
                                           temperature=(0.4, 0.55, 0.7)[attempt], top_p=0.8,
                                           pad_token_id=tokenizer.pad_token_id, use_cache=True)
            raws = tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True
        # Leave the exception handler before retrying so its traceback no
        # longer holds activations from the failed generate() call.
        if out_of_memory:
            del inputs
            gc.collect()
            torch.cuda.empty_cache()
            if len(items) == 1:
                raise RuntimeError("Qwen generation OOM even at batch size 1; free GPU memory") from None
            midpoint = len(items)//2
            print(f"Generation OOM: retrying batch {len(items)} as smaller batches", flush=True)
            generate_group(items[:midpoint], attempt)
            generate_group(items[midpoint:], attempt)
            return
        del generated, inputs
        retry = []
        for item, raw in zip(items, raws):
            pid, project, key, path = item
            try:
                requirements, repair = validate_with_narrow_repair(raw.strip())
            except ValueError as exc:
                if attempt < 2:
                    retry.append(item)
                else:
                    failures[pid] = str(exc)
                continue
            _atomic_json(path, {"key": key, "model": QWEN_GENERATIVE_MODEL,
                                "abstract_sha256": _cache_key(project["abstract"].strip()),
                                "requirements": requirements, "repair": repair})
            results[pid] = {"requirements": requirements, "key": key}
        if retry:
            generate_group(retry, attempt+1)

    # Similar lengths reduce padding and generation stragglers.
    missing.sort(key=lambda x: len(x[1]["abstract"]))
    for start in range(0, len(missing), GENERATION_BATCH_SIZE):
        generate_group(missing[start:start+GENERATION_BATCH_SIZE])
        print(f"Requirements: {len(results)}/{len(projects)} ready; {len(failures)} failed", flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return results, failures


def prepare_query_cache(projects, requirements, device):
    """Encode all missing query texts together; reuse vectors on subsequent runs."""
    import torch
    output, missing, texts = {}, [], []
    for pid, req in requirements.items():
        queries = [r["description"] for r in req["requirements"]] + [projects[pid]["abstract"].strip()]
        key = _cache_key({"version": 1, "model": QWEN_MODEL, "role": "query", "texts": queries})
        path = FAST_CACHE_DIR / "queries" / f"{key}.npy"
        if path.is_file():
            vectors = np.load(path, allow_pickle=False)
            if (vectors.ndim != 2 or vectors.shape[0] != len(queries)
                    or not np.isfinite(vectors).all()
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-2, rtol=0)):
                raise ValueError(f"Invalid query cache {path}")
            output[pid] = vectors
        else:
            missing.append((pid, path, len(texts), len(queries)))
            texts.extend(queries)
    if texts:
        encoder = TextEncoder(model=QWEN_MODEL, batch_size=QUERY_BATCH_SIZE, device=str(device))
        encoder._load().eval()
        batch_size = QUERY_BATCH_SIZE
        arrays = []
        start = 0
        while start < len(texts):
            try:
                encoder.batch_size = batch_size
                arrays.append(encoder.encode_queries(texts[start:start+batch_size]))
                start += batch_size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size//2)
                print(f"Query embedding OOM: reducing batch to {batch_size}", flush=True)
        all_vectors = np.concatenate(arrays)
        for pid, path, offset, count in missing:
            vectors = all_vectors[offset:offset+count]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, vectors, allow_pickle=False)
            os.replace(path.with_suffix(".tmp"), path)
            output[pid] = vectors
        del encoder, arrays, all_vectors
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Query vectors ready for {len(output)} projects", flush=True)
    return output


class FastCorpus:
    """Read/validate the full corpus once; retain retrieval vectors on the GPU."""
    def __init__(self, data, device):
        import torch
        self.device = device
        self.profs = {p["id"]: p for p in data["professors"]}
        self.prof_ids = sorted(self.profs)
        self.prof_index = {p: i for i, p in enumerate(self.prof_ids)}
        self.papers = {d["id"]: d for p in data["professors"] for d in p["papers"]}
        self.paper_ids = sorted(self.papers)
        self.paper_index = {p: i for i, p in enumerate(self.paper_ids)}
        self.authors = defaultdict(set)
        for p in data["professors"]:
            for d in p["papers"]:
                self.authors[d["id"]].add(p["id"])
        full_texts = [f"{self.papers[p].get('title') or ''}. {self.papers[p].get('abstract') or ''}".strip(" .")
                      for p in self.paper_ids]

        def passages(pid):
            d = self.papers[pid]
            return [(pid, s, "abstract") for s in split_sentences(d["abstract"])] if d.get("abstract") else [(pid, d["title"], "title")]
        with ThreadPoolExecutor(max_workers=CPU_WORKERS) as pool:
            self.passages = [row for rows in pool.map(passages, self.paper_ids) for row in rows]
        cached = read_retrieval_embedding_cache(EMBEDDING_CACHE_DIR, QWEN_MODEL,
                                                self.paper_ids, full_texts, self.passages)
        if cached is None:
            raise FileNotFoundError("Fast workflow requires the existing paper embedding cache")
        full, sentences = cached
        self.labels, centers, self.manifest = load_precomputed_topic_clusters(
            PRECOMPUTED_TOPIC_CLUSTERS_DIR, data, self.paper_ids, full.shape[1], QWEN_MODEL)
        self.full = torch.as_tensor(full, device=device)
        self.sentences = torch.as_tensor(sentences, device=device)
        self.centers = torch.as_tensor(centers, device=device, dtype=torch.float64)
        self.label_tensor = torch.as_tensor(self.labels, device=device, dtype=torch.long)
        self.passage_paper = torch.tensor([self.paper_index[p] for p, _, _ in self.passages], device=device)
        pairs = [(self.prof_index[p], self.paper_index[pid]) for pid in self.paper_ids for p in sorted(self.authors[pid])]
        self.author_prof = torch.tensor([a for a, _ in pairs], device=device)
        self.author_paper = torch.tensor([b for _, b in pairs], device=device)
        # Compute representative papers once instead of sorting with a dot
        # product inside a Python key function for every case and direction.
        normalized = torch.nn.functional.normalize(self.full.double(), dim=1)
        centroid_sim = (normalized*self.centers[self.label_tensor]).sum(1)
        self.representatives = {}
        for c in range(len(centers)):
            indices = torch.where(self.label_tensor == c)[0]
            order = torch.argsort(centroid_sim[indices], descending=True, stable=True)
            self.representatives[c] = indices[order[:4]].cpu().tolist()
        self.fingerprint = _cache_key({"embedding": load_json(EMBEDDING_CACHE_DIR/"manifest.json"),
                                      "clusters": self.manifest,
                                      "faculty": data["professors"], "edges": data["coauthorship_edges"]})
        del cached, full, sentences, normalized, centroid_sim
        print(f"Corpus resident on {device}: {len(self.paper_ids):,} papers, "
              f"{len(self.passages):,} passages", flush=True)

    def _retrieve_chunk(self, queries):
        import torch
        docs = (queries @ self.full.T).clamp(-1, 1)
        sim = (queries @ self.sentences.T).clamp(-1, 1)
        group = self.passage_paper.unsqueeze(0).expand(len(queries), -1)
        best = torch.full((len(queries), len(self.paper_ids)), -torch.inf, device=self.device)
        best.scatter_reduce_(1, group, sim, reduce="amax", include_self=True)
        positions = torch.arange(len(self.passages), device=self.device).expand(len(queries), -1)
        chosen = torch.where(sim == best.gather(1, group), positions, len(self.passages))
        indices = torch.full(best.shape, len(self.passages), device=self.device, dtype=torch.long)
        indices.scatter_reduce_(1, group, chosen, reduce="amin", include_self=True)
        return docs, best, indices

    def retrieve(self, vectors, held_out):
        """Float32 cosines; float64 transforms/reductions match legacy precision."""
        import torch
        if SIMILARITY_TRANSFORM != "rbf" or THRESHOLD_LOW is not None or THRESHOLD_HIGH is not None:
            raise ValueError("Fast workflow currently requires the configured RBF similarity transform")
        q = torch.as_tensor(vectors, device=self.device, dtype=torch.float32)
        nr, n = len(vectors)-1, len(self.paper_ids)
        full_parts, sentence_parts, index_parts = [], [], []
        batch = RETRIEVAL_BATCH_SIZE
        start = 0
        while start < nr:
            try:
                end = min(nr, start+batch)
                docs, best, indices = self._retrieve_chunk(q[start:end])
                full_parts.append(docs)
                sentence_parts.append(best)
                index_parts.append(indices)
                start = end
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch//2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Retrieval OOM: retry batch {batch}", flush=True)
        full_sim = torch.cat(full_parts).double()
        sent_sim = torch.cat(sentence_parts).double()
        best_indices = torch.cat(index_parts)
        raw = .5*(full_sim+sent_sim)
        calibrated = torch.exp(-RBF_BETA*(1-raw))
        project = (q[-1:] @ self.full.T).clamp(-1, 1)[0].double()
        active = torch.ones(n, device=self.device, dtype=torch.bool)
        if held_out is not None:
            active[self.paper_index[held_out]] = False
        threshold = EVIDENCE_LABEL_THRESHOLD
        if threshold is None:
            threshold = math.exp(-RBF_BETA*(1-EVIDENCE_LABEL_RAW_COSINE))
        quantiles = torch.quantile(raw[:, active].reshape(-1), torch.tensor([.1,.5,.9], device=self.device, dtype=torch.float64)).cpu().tolist()
        proj_quantiles = torch.quantile(project[active], torch.tensor([.5,.75], device=self.device, dtype=torch.float64)).cpu().tolist()
        sentence_high = torch.quantile(sent_sim[:, active], .75, dim=1).cpu().tolist()
        calibration = {"method": "rbf_on_combined_cosine", "low": None, "high": None,
                       "rbf_beta": RBF_BETA, "raw_cosine_label_cutoff": EVIDENCE_LABEL_RAW_COSINE,
                       "raw_combined_cosine_p10_p50_p90": quantiles,
                       "label_score_threshold": threshold,
                       "label_project_high_p75": proj_quantiles[1], "label_project_low_p50": proj_quantiles[0],
                       "label_sentence_high_p75_per_requirement": sentence_high}
        return {"full": full_sim, "sentence": sent_sim, "best_indices": best_indices,
                "raw": raw, "calibrated": calibrated, "project": project,
                "active": active, "calibration": calibration, "query": q}

    def aggregate(self, retrieval, outside_cluster=None, rounded=False):
        """Professor maxima and best-paper indices, excluding held-out evidence."""
        import torch
        values = retrieval["calibrated"]
        if rounded:
            # Original brokerage consumes paper evidence rounded to 7 decimals.
            values = torch.round(values*1e7)/1e7
        mask = retrieval["active"].clone()
        if outside_cluster is not None:
            mask &= self.label_tensor != outside_cluster
        linked = values[:, self.author_paper].T
        linked = linked.masked_fill(~mask[self.author_paper, None], -torch.inf)
        nr = values.shape[0]
        groups = self.author_prof[:, None].expand(-1, nr)
        best = torch.full((len(self.prof_ids), nr), -torch.inf, device=self.device, dtype=torch.float64)
        best.scatter_reduce_(0, groups, linked, reduce="amax", include_self=True)
        paper_indices = self.author_paper[:, None].expand(-1, nr)
        chosen = torch.where((linked == best[self.author_prof]) & torch.isfinite(linked),
                             paper_indices, len(self.paper_ids))
        indices = torch.full(best.shape, len(self.paper_ids), device=self.device, dtype=torch.long)
        indices.scatter_reduce_(0, groups, chosen, reduce="amin", include_self=True)
        return best.clamp_min(0), indices

    def evidence(self, retrieval, reqs, paper_index, j):
        if paper_index >= len(self.paper_ids):
            return None
        pid = self.paper_ids[paper_index]
        d = self.papers[pid]
        passage, source = self.passages[int(retrieval["best_indices"][j, paper_index])][1:]
        cal = retrieval["calibration"]
        score = float(retrieval["calibrated"][j, paper_index])
        sentence = float(retrieval["sentence"][j, paper_index])
        project = float(retrieval["project"][paper_index])
        return {"requirement_id": reqs[j]["id"], "requirement": reqs[j]["description"],
                "paper_id": pid, "title": d.get("title", ""), "year": d.get("year"),
                "author_ids": sorted(self.authors[pid]), "text_source": source,
                "score": round(score, 7), "raw_combined_cosine": round(float(retrieval["raw"][j, paper_index]), 7),
                "document_cosine": round(float(retrieval["full"][j, paper_index]), 7),
                "sentence_cosine": round(sentence, 7), "project_document_cosine": round(project, 7),
                "supporting_passage": passage, "supporting_passage_source": source,
                "supporting_abstract_sentence": passage if source == "abstract" else None,
                "relationship_candidate": evidence_type(project, sentence, score,
                    strong_project_cutoff=cal["label_project_high_p75"], weak_project_cutoff=cal["label_project_low_p50"],
                    strong_sentence_cutoff=cal["label_sentence_high_p75_per_requirement"][j],
                    score_threshold=cal["label_score_threshold"])}

    def prepare(self, data, graph, query, retrieval):
        """Prepare one initiator's topic roles; reuse project retrieval both ways."""
        import torch
        reqs = resolve_requirements(query, set(self.prof_ids))
        scores_tensor, indices = self.aggregate(retrieval)
        scores_cpu = scores_tensor.cpu().numpy()
        best_cpu = indices.cpu().tolist()
        scores = {p: scores_cpu[i] for i, p in enumerate(self.prof_ids)}
        corpus = self

        class EvidenceLookup:
            def __getitem__(self, p):
                return [corpus.evidence(retrieval, reqs, d, j)
                        for j, d in enumerate(best_cpu[corpus.prof_index[p]])]

        k = len(self.centers)
        active_links = retrieval["active"][self.author_paper]
        flat = self.author_prof[active_links]*k + self.label_tensor[self.author_paper[active_links]]
        counts = torch.bincount(flat, minlength=len(self.prof_ids)*k).reshape(-1, k).double()
        profiles = counts/counts.sum(1, keepdim=True).clamp_min(1)
        primary = profiles.argmax(1).cpu().tolist()
        has_papers = (counts.sum(1)>0).cpu().tolist()
        primary = {p: primary[i] if has_papers[i] else None for i,p in enumerate(self.prof_ids)}
        u = query["initiator_id"]
        ui = self.prof_index[u]
        project_cos = self.centers @ torch.nn.functional.normalize(retrieval["query"][-1].double(), dim=0)
        source = None
        if has_papers[ui]:
            aligned = profiles[ui]*project_cos.clamp_min(0)
            source = int((aligned if aligned.sum()>EPS else profiles[ui]).argmax())
        weights = torch.tensor([r["weight"] for r in reqs], device=self.device, dtype=torch.float64)
        own = scores_tensor[ui]
        home = int((weights*own).argmax()) if float((weights*own).max())>EPS else None
        witnesses = {}
        own_neighbors = set(graph.neighbors(u))
        if source is not None and home is not None:
            outside, outside_idx = self.aggregate(retrieval, outside_cluster=source, rounded=True)
            relevance = own[home]*weights*(outside-own).clamp_min(0)
            relevance[:, home] = 0
            rel, req_index = relevance.max(1)
            rel_cpu, req_cpu, out_cpu, out_idx = rel.cpu().tolist(), req_index.cpu().tolist(), outside.cpu().numpy(), outside_idx.cpu().tolist()
            scientist_cache = {}
            for b in sorted(graph):
                if b == u or b in own_neighbors or primary[b] != source:
                    continue
                current = []
                for s in sorted(graph.neighbors(b)):
                    si = self.prof_index[s]
                    if s == u or s in own_neighbors or primary[s] is None or primary[s] == source or rel_cpu[si]<=EPS:
                        continue
                    if s not in scientist_cache:
                        j = req_cpu[si]
                        scientist_cache[s] = {"scientist_id": s, "scientist_name": self.profs[s]["name"],
                            "scientist_primary_cluster": primary[s], "requirement_id": reqs[j]["id"],
                            "requirement_description": reqs[j]["description"],
                            "initiator_requirement_score": float(scores_cpu[ui,j]),
                            "scientist_outside_paper_score": float(out_cpu[si,j]), "relevance": rel_cpu[si],
                            "supporting_paper": self.evidence(retrieval, reqs, out_idx[si][j], j)}
                    current.append(scientist_cache[s])
                if current:
                    witnesses[b] = tuple(current)
        relevant = {w["scientist_id"]: w for ws in witnesses.values() for w in ws}
        topics = []
        project_cpu = project_cos.cpu().tolist()
        label_counts = torch.bincount(self.label_tensor[retrieval["active"]], minlength=k).cpu().tolist()
        for c in range(k):
            examples = [i for i in self.representatives[c] if bool(retrieval["active"][i])][:3]
            topics.append({"id":c, "paper_count":label_counts[c], "source_cluster":c==source,
                           "project_cosine":round(project_cpu[c],7),
                           "representative_papers":[{"paper_id":self.paper_ids[i], "title":self.papers[self.paper_ids[i]].get("title","")} for i in examples],
                           "eligible_external_scientist_count":sum(w["scientist_primary_cluster"]==c for w in relevant.values())})
        topic_data = {"paper_cluster":dict(zip(self.paper_ids,map(int,self.labels))),
                      "witnesses_by_broker":witnesses, "relevant_scientists":relevant,
                      "topics":topics, "source_cluster":source, "primary_clusters":primary,
                      "settings":{"model":"requirement_relevant_new_open_wedges_harmonic_v1", "cluster_source":"precomputed_ncut",
                                  "actual_clusters":k, "source_cluster":source,
                                  "initiator_primary_requirement":reqs[home]["id"] if home is not None else None,
                                  "eligible_boundary_brokers":len(witnesses), "distinct_relevant_external_scientists":len(relevant),
                                  "direct_link_unit_alpha0":1.0,
                                  "intermediary_payoff":"2 * scientific_relevance / number_of_two_hop_intermediaries"}}
        active_indices = torch.where(retrieval["active"])[0].cpu().tolist()
        return (scores, EvidenceLookup(), [], retrieval["calibration"],
                {"paper_ids":[self.paper_ids[i] for i in active_indices]}, graph, topic_data)


class CudaObjective(Objective):
    """Batch the exact coverage, open-wedge and cost formulas on one GPU."""
    def __init__(self, *args, device=None, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self.device = torch.device(device or GPU_DEVICE)
        self.ids = sorted(self.g)
        self.index = {p:i for i,p in enumerate(self.ids)}
        self.coordinates = {}
        self.score_tensor = torch.tensor(np.stack([self.scores[p] for p in self.ids]), device=self.device, dtype=torch.float64)
        self.weight_tensor = torch.tensor(self.w, device=self.device, dtype=torch.float64)
        self.scientists = sorted(self.topic_brokerage["relevant_scientists"])
        si = {p:i for i,p in enumerate(self.scientists)}
        n, s = len(self.ids), len(si)
        # Extra row is padding for teams smaller than MAX_ADDITIONAL.
        adjacency = np.zeros((n+1,s), dtype=bool)
        witness = np.zeros((n+1,s), dtype=np.float64)
        for p in self.ids:
            for neighbor in self.original_neighbors[p]:
                if neighbor in si:
                    adjacency[self.index[p],si[neighbor]] = True
        for b, ws in self.witnesses.items():
            for w in ws:
                witness[self.index[b],si[w["scientist_id"]]] = w["relevance"]
        self.adjacency_tensor = torch.tensor(adjacency, device=self.device)
        self.witness_tensor = torch.tensor(witness, device=self.device)
        self.scientist_ids = torch.tensor([self.index[p] for p in self.scientists], device=self.device)
        self.base_paths = torch.tensor([len(self.initiator_neighbors & self.original_neighbors[p]) for p in self.scientists], device=self.device)
        self.new_member = torch.tensor([p not in self.initiator_neighbors for p in self.ids]+[False], device=self.device)
        self.padded_scores = torch.cat([self.score_tensor, torch.zeros((1,self.score_tensor.shape[1]), device=self.device, dtype=torch.float64)])

    def evaluate_many(self, teams):
        import torch
        missing = list(dict.fromkeys(frozenset(t) for t in teams if frozenset(t) not in self.coordinates))
        batch = TEAM_BATCH_SIZE
        # Bound the largest B x K x scientist temporaries to about 256 MiB.
        if self.scientists:
            batch = min(batch, max(1, 256*1024**2//(max(1,self.max_additional)*len(self.scientists)*8)))
        start = 0
        while start < len(missing):
            current = missing[start:start+batch]
            out_of_memory = False
            try:
                coords = self._evaluate_chunk(current)
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            if out_of_memory:
                gc.collect()
                torch.cuda.empty_cache()
                if batch == 1:
                    raise RuntimeError("GPU team scoring ran out of memory at batch size 1")
                batch = max(1,batch//2)
                print(f"Team scoring OOM: reducing batch to {batch}",flush=True)
                continue
            self.coordinates.update(zip(current, coords))
            start += len(current)

    def _evaluate_chunk(self, teams):
        import torch
        k = max(1,self.max_additional)
        padded = [[self.index[p] for p in sorted(t)]+[len(self.ids)]*(k-len(t)) for t in teams]
        ids = torch.tensor(padded, device=self.device, dtype=torch.long)
        with torch.inference_mode():
            coverage = torch.maximum(self.padded_scores[ids].amax(1),self.score_tensor[self.index[self.u]])
            science = (coverage*self.weight_tensor).sum(1)
            brokerage = torch.zeros(len(teams),device=self.device,dtype=torch.float64)
            if self.scientists and self.network_normalizer>EPS:
                paths = self.base_paths + (self.adjacency_tensor[ids] & self.new_member[ids,None]).sum(1)
                open_scientist = ~(ids[:,:,None] == self.scientist_ids).any(1)
                weights = self.witness_tensor[ids] * open_scientist[:,None,:]
                direct = (weights>0).any(2).sum(1)
                intermediary = (2*weights/paths.clamp_min(1)[:,None,:]).sum((1,2))
                brokerage = ((direct+intermediary)/self.network_normalizer).clamp(0,1)
            count = torch.tensor([len(t) for t in teams],device=self.device,dtype=torch.float64)
            cost = self.gamma_team_cost*count.pow(self.team_cost_exponent)
            combined = science+self.lambda_network*brokerage-cost
            value = (science-cost if self.objective_mode=="science" else
                     brokerage-cost if self.objective_mode=="brokerage" else combined)
            return torch.stack([science,brokerage,cost,combined,value],dim=1).cpu().tolist()

    def _coordinate(self, team, index):
        team=frozenset(team)
        self.evaluate_many([team])
        return self.coordinates[team][index]

    def science(self, team): return self._coordinate(team,0)
    def network(self, team): return self._coordinate(team,1)
    def cost(self, team): return self._coordinate(team,2)
    def combined(self, team): return self._coordinate(team,3)
    def value(self, team): return self._coordinate(team,4)


def batched_search(candidates, obj, *, seed, restarts, top_r, max_rounds, min_gain):
    """Score neighborhoods across all restarts in batches, then accept one edit.

    The objective and allowed moves are unchanged. Revision rounds choose an
    improving move from the entire neighborhood rather than the old sequential
    first-improvement scan, so discovery paths can differ from legacy search.
    """
    runs, teams, rngs = [], [], []
    for r in range(restarts+1):
        forced=candidates[r-1] if r>0 and r-1<len(candidates) and obj.max_additional>0 else None
        runs.append({"seed":seed+r,"search_type":"batched_greedy" if r==0 else "batched_randomized",
                     "forced_first":forced,"events":[],"rounds":[],"visited":{frozenset()}})
        teams.append(frozenset())
        rngs.append(random.Random(seed+r))
    obj.evaluate_many([frozenset()]+[frozenset({r["forced_first"]}) for r in runs if r["forced_first"]])
    for i,run in enumerate(runs):
        if run["forced_first"]:
            new=frozenset({run["forced_first"]})
            _event(obj,run,0,"construction","forced_first",teams[i],new,candidate=run["forced_first"])
            teams[i]=new
    for _ in range(obj.max_additional):
        proposals=[[t|{p} for p in candidates if p not in t] if len(t)<obj.max_additional else [] for t in teams]
        obj.evaluate_many(t for row in proposals for t in row)
        for i,row in enumerate(proposals):
            ranked=sorted(((obj.value(t)-obj.value(teams[i]),tuple(sorted(t)),t) for t in row),key=lambda x:(-x[0],x[1]))
            eligible=[x for x in ranked if x[0]>min_gain]
            if eligible:
                gain,_,new=eligible[0] if i==0 else rngs[i].choice(eligible[:top_r])
                chosen=next(iter(new-teams[i]))
                _event(obj,runs[i],0,"construction","add",teams[i],new,candidate=chosen,marginal_gain=round(gain,7))
                teams[i]=new
    for i,run in enumerate(runs):run["constructed_additional"]=sorted(teams[i])
    active=set(range(len(runs)))
    for round_index in range(1,max_rounds+1):
        proposals={}
        for i in sorted(active):
            t=teams[i]
            row={t-{removed} for removed in t}
            for p in candidates:
                if p not in t:
                    if len(t)<obj.max_additional:row.add(t|{p})
                    row.update((t-{removed})|{p} for removed in t)
            proposals[i]=row
        obj.evaluate_many(t for row in proposals.values() for t in row)
        for i,row in proposals.items():
            ranked=sorted(((obj.value(t)-obj.value(teams[i]),tuple(sorted(t)),t) for t in row),key=lambda x:(-x[0],x[1]))
            eligible=[x for x in ranked if x[0]>min_gain]
            if eligible:
                gain,_,new=eligible[0] if i==0 else rngs[i].choice(eligible[:top_r])
                added,removed=new-teams[i],teams[i]-new
                action="swap" if added and removed else "add" if added else "remove"
                _event(obj,runs[i],round_index,"revision",action,teams[i],new,
                       candidate=next(iter(added),None),removed=next(iter(removed),None))
                teams[i]=new
            else:active.discard(i)
            runs[i]["rounds"].append({"round":round_index,"attempted_edits":len(row),
                                      "accepted_edits":int(bool(eligible)),"team":sorted(teams[i]),
                                      "score":round(obj.value(teams[i]),7)})
        if not active:break
    for i,run in enumerate(runs):
        run["final_additional"]=sorted(teams[i]);run["final_score"]=round(obj.value(teams[i]),7)
    return runs


def _link_shared_file(destination, source):
    """Link immutable shared output; never write through an existing link."""
    destination, source = Path(destination), Path(source).resolve()
    if destination.exists() and destination.samefile(source):
        return
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(os.path.relpath(source, destination.parent))


def _completed_direction(folder, signature):
    required = ("recommended_teams.csv", "recommended_edges.csv", "selected_team.json",
                "run_metadata.json", "trace.json", "qwen_decomposed_query.json",
                "paper_topic_assignments.json")
    try:
        result = load_json(Path(folder)/"evaluation.json")
    except (OSError, ValueError):
        return None
    if (result.get("run_signature") == signature
            and all((Path(folder)/name).is_file() for name in required)):
        return result
    return None


_CASE_RUNTIME = None


def _initialize_case_worker(corpus, base, cases, projects, requirements, vectors, run_config,
                            runtime_options):
    """CUDA IPC shares parent-owned corpus tensors; models are already unloaded.

    The parent must remain alive until every worker exits. Spawn avoids forking
    a CUDA context. Only CPU summaries cross back to the parent process.
    """
    import torch
    global _CASE_RUNTIME
    # Snapshot parent settings rather than depending on a child re-import of
    # an editable script or the caller's in-memory configuration.
    globals().update({"GPU_DEVICE": str(corpus.device),
        "EVALUATION_OUTPUT_DIR": Path(runtime_options["output_dir"]),
        "FAST_CACHE_DIR": Path(runtime_options["cache_dir"]),
        "BASELINE_OUTPUT_DIR": Path(runtime_options["baseline_dir"]),
        "MAX_ADDITIONAL": run_config["max_additional"], "TEAM_COST_EXPONENT": run_config["exponent"],
        "OBJECTIVE_MODE": run_config["mode"], "SEED": run_config["seed"],
        "RESTARTS": run_config["restarts"], "TOP_R": run_config["top_r"],
        "MAX_ROUNDS": run_config["rounds"], "N_TEAMS": run_config["n_teams"],
        "REMOVE_TARGET_PAPER": run_config["remove_target"],
        "SIMILARITY_TRANSFORM": run_config["transform"], "RBF_BETA": run_config["beta"],
        "EVIDENCE_LABEL_THRESHOLD": run_config["label_threshold"],
        "EVIDENCE_LABEL_RAW_COSINE": run_config["label_cosine"],
        "EXACT_CHECK_MAX_CANDIDATES": run_config["exact_check_max_candidates"],
        "TEAM_BATCH_SIZE": runtime_options["team_batch"],
        "RETRIEVAL_BATCH_SIZE": runtime_options["retrieval_batch"],
        "RESUME_COMPLETED": runtime_options["resume"]})
    torch.cuda.set_device(corpus.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _CASE_RUNTIME = (corpus, base, cases, projects, requirements, vectors, run_config)


def _evaluate_paper_worker(pid, directions):
    corpus, base, cases, projects, requirements, vectors, run_config = _CASE_RUNTIME
    phase_start = time.perf_counter()
    data = None
    graph = None
    retrieval = None
    assessments = []
    # Use a compact namespace based on the already-validated corpus fingerprint.
    shared_root = FAST_CACHE_DIR / "shared_outputs" / corpus.fingerprint
    for direction in directions:
        initiator = cases[pid]["authors"][direction][0]
        partner = cases[pid]["authors"][1-direction][0]
        query = {**projects[pid], "initiator_id": initiator,
                 "requirements": requirements[pid]["requirements"]}
        folder = EVALUATION_OUTPUT_DIR / f"historical_{pid}_{direction+1}"
        signature = _cache_key({**run_config, "paper": pid, "initiator": initiator,
                               "partner": partner, "requirements_key": requirements[pid]["key"],
                               "requirements": requirements[pid]["requirements"],
                               "abstract": projects[pid]["abstract"]})
        previous = _completed_direction(folder, signature) if RESUME_COMPLETED else None
        if previous is None and RESUME_COMPLETED and folder.parent != BASELINE_OUTPUT_DIR:
            source = BASELINE_OUTPUT_DIR / folder.name
            baseline = _completed_direction(source, signature)
            if baseline is not None and not folder.exists() and not folder.is_symlink():
                folder.symlink_to(os.path.relpath(source, folder.parent), target_is_directory=True)
                previous = baseline
        if previous is not None:
            assessments.append(previous)
            print(f"{pid} direction {direction+1}: cached", flush=True)
            continue
        # A linked baseline from a different configuration must never be edited.
        if folder.is_symlink():
            folder.unlink()
        if data is None:
            data = _fast_loo_filter(base, pid) if REMOVE_TARGET_PAPER else base
            graph = make_collaboration_graph(data)
            retrieval = corpus.retrieve(vectors[pid], pid if REMOVE_TARGET_PAPER else None)
        prepared = corpus.prepare(data, graph, query, retrieval)
        artifacts = recommend(data, query,
            encoder=TextEncoder(model=QWEN_MODEL, device=str(corpus.device)),
            max_additional=MAX_ADDITIONAL, lambda_network=run_config["lambda"],
            gamma_team_cost=run_config["gamma"], team_cost_exponent=TEAM_COST_EXPONENT,
            objective_mode=OBJECTIVE_MODE, restarts=RESTARTS, top_r=TOP_R,
            max_rounds=MAX_ROUNDS, n_teams=N_TEAMS, seed=SEED,
            exact_check_max_candidates=EXACT_CHECK_MAX_CANDIDATES, _prepared=prepared)
        if REMOVE_TARGET_PAPER:
            assert all(p["paper_id"] != pid for p in artifacts["topic_papers"])
        folder.mkdir(parents=True, exist_ok=True)
        # Invalidate an older completion marker before replacing its outputs.
        # An interrupted rewrite must not appear to be a completed old run.
        (folder/"evaluation.json").unlink(missing_ok=True)
        query_source = FAST_CACHE_DIR / "shared_queries" / f"{_cache_key(query)}.json"
        if not query_source.is_file():
            _atomic_json(query_source, query)
        _link_shared_file(folder/"qwen_decomposed_query.json", query_source)
        topic_source = shared_root / (pid if REMOVE_TARGET_PAPER else "full_corpus") / "paper_topic_assignments.json"
        if not topic_source.is_file():
            _atomic_json(topic_source, artifacts["topic_papers"])
        export_results(folder, artifacts,
                       shared_files={"paper_topic_assignments.json": topic_source})
        assessment = _evaluate(artifacts, [partner])
        assessment.update({"case": folder.name, "held_out_paper_id": pid,
            "paper_removed": REMOVE_TARGET_PAPER, "run_signature": signature,
            "cluster_policy": "fixed_full_corpus_ncut_centroids_and_assignments",
            "cluster_leakage_caveat": "Fixed full-corpus NCUT includes held-out paper influence; approximate LOO.",
            "source_files_untouched": True, "search_engine": "batched_neighborhood_gpu_v1",
            "lambda_network": run_config["lambda"], "gamma_team_cost": run_config["gamma"],
            "team_cost_exponent": TEAM_COST_EXPONENT, "gpu_device": str(corpus.device),
            "default_team_size": artifacts["result"]["selected_default_team"]["additional_count"]+1,
            "elapsed_project_seconds": round(time.perf_counter()-phase_start, 2)})
        _atomic_json(folder/"evaluation.json", assessment)  # completion marker last
        assessments.append(assessment)
        print(f"{pid} direction {direction+1}: {len(artifacts['result']['recommended_teams'])} teams, "
              f"default size={assessment['default_team_size']}, hit@5={assessment['hit_at_5']}, "
              f"elapsed={time.perf_counter()-phase_start:.1f}s", flush=True)
        del prepared, artifacts
        for method in (Objective.science, Objective.network, Objective.cost, Objective.combined, Objective.value):
            method.cache_clear()
    del retrieval, data, graph
    gc.collect()
    return assessments


def fast_historical_main():
    """Lock the destination so two launches cannot race on the same cases."""
    EVALUATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (EVALUATION_OUTPUT_DIR/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another evaluation owns {EVALUATION_OUTPUT_DIR}; stop it before relaunching") from None
        return _fast_historical_main_locked()


def _fast_historical_main_locked():
    import torch
    import torch.multiprocessing  # registers CUDA IPC reducers for spawn
    if min(GENERATION_BATCH_SIZE,QUERY_BATCH_SIZE,RETRIEVAL_BATCH_SIZE,TEAM_BATCH_SIZE,CPU_WORKERS,CASE_WORKERS)<1:
        raise ValueError("Batch sizes and worker counts must be positive")
    if not all(math.isfinite(v) and v >= 0 for v in (LAMBDA_NETWORK, GAMMA_TEAM_COST)):
        raise ValueError("Lambda and gamma must be finite and nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script in a CUDA-enabled PyTorch environment on the GPU host.")
    device=torch.device(GPU_DEVICE)
    if device.type!="cuda":raise ValueError("Fast historical workflow requires a CUDA device")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    # Full FP32 matmul avoids TF32-induced changes in close semantic rankings.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    print(f"GPU {device}: {torch.cuda.get_device_name(device)}; concurrent papers={CASE_WORKERS}; CPU prep workers={CPU_WORKERS}; "
          f"batches generation/query/retrieval/team={GENERATION_BATCH_SIZE}/{QUERY_BATCH_SIZE}/{RETRIEVAL_BATCH_SIZE}/{TEAM_BATCH_SIZE}",flush=True)
    started=time.perf_counter()
    base=_load_configured_data()
    global PRECOMPUTED_TOPIC_CLUSTERS_DIR
    PRECOMPUTED_TOPIC_CLUSTERS_DIR=_locate_existing_ncut(base)
    cases=load_historical_cases(HISTORICAL_CASES_FILE)
    chosen=list(cases) if HISTORICAL_PAPER_ID=="all" else [HISTORICAL_PAPER_ID]
    directions=range(2) if HISTORICAL_DIRECTIONS=="both" else [0] if HISTORICAL_DIRECTIONS=="first" else [1] if HISTORICAL_DIRECTIONS=="second" else None
    if directions is None:raise ValueError("Invalid HISTORICAL_DIRECTIONS")
    papers={d["id"]:d for p in base["professors"] for d in p["papers"]}
    faculty={p["id"] for p in base["professors"]}
    projects,skipped={},[]
    for pid in chosen:
        case=cases[pid]
        if any(a[0] not in faculty for a in case["authors"]):
            skipped.append({"paper_id":pid,"reason":"Target faculty missing from roster"});continue
        abstract=HISTORICAL_ABSTRACT_OVERRIDES.get(pid) or papers.get(pid,{}).get("abstract")
        if not isinstance(abstract,str) or not abstract.strip():
            skipped.append({"paper_id":pid,"reason":"No project abstract; supply HISTORICAL_ABSTRACT_OVERRIDES to include"});continue
        if pid not in papers:
            skipped.append({"paper_id":pid,"reason":"Paper absent from active faculty corpus"});continue
        projects[pid]={"title":case["title"],"abstract":abstract.strip()}
    EVALUATION_OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    _atomic_json(EVALUATION_OUTPUT_DIR/"skipped_cases.json",skipped)
    print(f"Input: {len(chosen)} papers, {len(projects)} usable, {len(skipped)} skipped; "
          f"up to {len(projects)*len(directions)} directional tests",flush=True)
    if not projects:return
    requirements,failures=prepare_requirement_cache(projects,device)
    _atomic_json(EVALUATION_OUTPUT_DIR/"generation_failures.json",failures)
    vectors=prepare_query_cache(projects,requirements,device)
    corpus=FastCorpus(base,device)
    ready=[pid for pid in projects if pid in requirements]
    summaries=[]
    run_config={"engine_version":3,"corpus":corpus.fingerprint,"model":QWEN_MODEL,
                "lambda":LAMBDA_NETWORK,"gamma":GAMMA_TEAM_COST,"exponent":TEAM_COST_EXPONENT,
                "max_additional":MAX_ADDITIONAL,"mode":OBJECTIVE_MODE,"seed":SEED,
                "restarts":RESTARTS,"top_r":TOP_R,"rounds":MAX_ROUNDS,"n_teams":N_TEAMS,
                "remove_target":REMOVE_TARGET_PAPER,"transform":SIMILARITY_TRANSFORM,"beta":RBF_BETA,
                "label_threshold":EVIDENCE_LABEL_THRESHOLD,"label_cosine":EVIDENCE_LABEL_RAW_COSINE,
                "exact_check_max_candidates":EXACT_CHECK_MAX_CANDIDATES}
    # Scheduling is not part of the result signature: four workers perform
    # exactly the same per-case seeded search as the former serial driver.
    pool = ProcessPoolExecutor(max_workers=CASE_WORKERS,
        mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_case_worker,
        initargs=(corpus,base,cases,projects,requirements,vectors,run_config,
                  {"output_dir":str(EVALUATION_OUTPUT_DIR),"cache_dir":str(FAST_CACHE_DIR),
                   "baseline_dir":str(BASELINE_OUTPUT_DIR),"team_batch":TEAM_BATCH_SIZE,
                   "retrieval_batch":RETRIEVAL_BATCH_SIZE,"resume":RESUME_COMPLETED}))
    iterator = iter(ready)
    pending = {}
    evaluation_start = time.perf_counter()
    completed = 0
    try:
        for _ in range(CASE_WORKERS):
            pid = next(iterator, None)
            if pid is not None:
                pending[pool.submit(_evaluate_paper_worker,pid,list(directions))] = pid
        while pending:
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not done:
                print(f"Progress: {completed}/{len(ready)} papers complete; {len(pending)} in flight",flush=True)
                continue
            for future in done:
                pid = pending.pop(future)
                summaries.extend(future.result())
                completed += 1
                summaries.sort(key=lambda row: row["case"])
                _atomic_json(EVALUATION_OUTPUT_DIR/"evaluation_summary.json",summaries)
                elapsed = time.perf_counter()-evaluation_start
                eta = elapsed/completed*(len(ready)-completed)
                print(f"Progress: {completed}/{len(ready)} papers, {len(summaries)} directions; "
                      f"evaluation elapsed={elapsed/60:.1f} min, ETA≈{eta/60:.1f} min",flush=True)
                next_pid = next(iterator, None)
                if next_pid is not None:
                    pending[pool.submit(_evaluate_paper_worker,next_pid,list(directions))] = next_pid
    except BaseException:
        # At most four papers are submitted. Let only those finish to release
        # CUDA IPC safely; their completed outputs will be reused on restart.
        for future in pending:
            future.cancel()
        print("Stopping: waiting for in-flight papers to release shared CUDA tensors safely",flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    _atomic_json(EVALUATION_OUTPUT_DIR/"evaluation_summary.json",summaries)
    print(f"Finished {len(summaries)} directions in {(time.perf_counter()-started)/60:.1f} min; "
          f"{len(skipped)} papers skipped, {len(failures)} requirement failures. Output: {EVALUATION_OUTPUT_DIR}",flush=True)


def summarize_sweep(root):
    """Small cross-setting CSV; inspect completed direction files, including links."""
    root = Path(root).expanduser().resolve()
    rows = []
    for folder in sorted(root.glob("lambda_*_gamma_*")):
        evaluations = []
        teams = []
        for path in sorted(folder.glob("historical_*/evaluation.json")):
            selected_file = path.parent/"selected_team.json"
            metadata_file = path.parent/"run_metadata.json"
            if not selected_file.is_file() or not metadata_file.is_file():
                continue
            assessment = load_json(path)
            metadata = load_json(metadata_file)
            evaluations.append(assessment)
            teams.append(load_json(selected_file))
        if not evaluations:
            continue
        with_truth = [r for r in evaluations if r.get("ground_truth_available")]
        def mean(key):
            values = [float(r[key]) for r in with_truth if r.get(key) is not None]
            return sum(values)/len(values) if values else None
        rows.append({"lambda_network":metadata["lambda_network"],
                     "gamma_team_cost":metadata["gamma_team_cost"],
                     "completed_directions":len(evaluations),
                     "hit_at_1":mean("hit_at_1"),"hit_at_5":mean("hit_at_5"),
                     "hit_at_10":mean("hit_at_10"),
                     "mean_reciprocal_rank":mean("first_hit_reciprocal_rank"),
                     "mean_team_size":sum(t["additional_count"]+1 for t in teams)/len(teams),
                     "mean_scientific_score":sum(t["scientific_score"] for t in teams)/len(teams),
                     "mean_brokerage_score":sum(t["brokerage_score"] for t in teams)/len(teams),
                     "mean_team_cost":sum(t["team_cost"] for t in teams)/len(teams),
                     "mean_objective_score":sum(t["objective_score"] for t in teams)/len(teams),
                     "output_directory":str(folder)})
    if rows:
        rows.sort(key=lambda r:(r["lambda_network"],r["gamma_team_cost"]))
        destination = root/"sweep_summary.csv"
        with destination.with_suffix(".csv.tmp").open("w",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(destination.with_suffix(".csv.tmp"),destination)
        print(f"Sweep summary: {destination} ({len(rows)} settings)",flush=True)
    return rows


def main():
    if len(sys.argv)>1:
        if len(sys.argv)==3 and sys.argv[1]=="--summarize-sweep":
            return summarize_sweep(sys.argv[2])
        raise SystemExit("Usage: sherlocking_leave_one_out_final.py [--summarize-sweep DIRECTORY]")
    if FAST_HISTORICAL and EVALUATION_MODE == "historical" and ACTION == "recommend":
        return fast_historical_main()
    if EVALUATION_MODE == "normal" or ACTION != "recommend":
        return _original_main()
    if EVALUATION_MODE not in ("historical", "ongoing"):
        raise ValueError("EVALUATION_MODE must be normal, historical, or ongoing")
    global PRECOMPUTED_TOPIC_CLUSTERS_DIR
    base = _load_configured_data()
    PRECOMPUTED_TOPIC_CLUSTERS_DIR = _locate_existing_ncut(base)
    print(f"Reusing precomputed NCUT: {PRECOMPUTED_TOPIC_CLUSTERS_DIR}", flush=True)
    faculty_ids = {p["id"] for p in base["professors"]}
    summaries = []
    if EVALUATION_MODE == "historical":
        chosen = list(HISTORICAL_CASES) if HISTORICAL_PAPER_ID == "all" else [HISTORICAL_PAPER_ID]
        for pid in chosen:
            if pid not in HISTORICAL_CASES:
                raise ValueError(f"Unknown historical paper ID {pid!r}")
            case = HISTORICAL_CASES[pid]
            abstract = _historical_abstract(base, pid)
            pairs = case["authors"]
            directions = (range(2) if HISTORICAL_DIRECTIONS == "both"
                          else [0] if HISTORICAL_DIRECTIONS == "first"
                          else [1] if HISTORICAL_DIRECTIONS == "second" else None)
            if directions is None:
                raise ValueError("HISTORICAL_DIRECTIONS must be both, first, or second")
            for i in directions:
                initiator, partner = pairs[i][0], pairs[1-i][0]
                if initiator not in faculty_ids or partner not in faculty_ids:
                    raise ValueError(f"{pid}: missing faculty IDs from data: {initiator}, {partner}")
                query = {"title": case["title"], "abstract": abstract, "initiator_id": initiator}
                summaries.append(_run_evaluation_case(base, query, f"historical_{pid}_{i+1}",
                                                       [partner], held_out=pid))
    else:
        if not ONGOING_PROPOSAL_JSONS:
            raise ValueError("ONGOING_PROPOSAL_JSONS is empty")
        for n, path in enumerate(ONGOING_PROPOSAL_JSONS, 1):
            path = Path(path)
            raw = load_json(path)
            if raw.get("initiator_id") not in faculty_ids:
                raise ValueError(f"{path}: unknown initiator_id")
            summaries.append(_run_evaluation_case(base, raw,
                                                   f"ongoing_{n:02d}_{re.sub(r'[^A-Za-z0-9_-]', '_', path.stem)}",
                                                   _actual_ids(raw)))
    EVALUATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(EVALUATION_OUTPUT_DIR / "evaluation_summary.json", summaries)
    print(f"Finished {len(summaries)} evaluation runs: {EVALUATION_OUTPUT_DIR}")

if __name__ == "__main__":
    main()
