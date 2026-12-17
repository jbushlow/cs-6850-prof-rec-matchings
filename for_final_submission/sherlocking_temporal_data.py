"""Date-based Sherlocking inputs and reproducible collaboration inventories.

No model or GPU imports. Unknown-date papers are excluded from the snapshot;
their pair support is reported so uncertain novelty is visible.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path

from faculty_data import _paper_rows, load_faculty_files

BASE_DIR = Path(__file__).resolve().parent
QUERY_COHORTS = ("new-collaboration-abstracts", "collaborative-abstracts", "all-abstracts")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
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


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False)
                             if isinstance(row.get(key), (list, dict)) else row.get(key, "")
                             for key in fields})


def read_inputs(folder):
    folder = Path(folder)
    papers_path = folder / "papers.jsonl.gz"
    if not papers_path.exists():
        papers_path = folder / "papers.jsonl"
    data = load_faculty_files(folder / "nodes.csv", folder / "authorships.csv",
                              papers_path, folder / "faculty_edges.csv",
                              missing_abstract="title")
    papers = {row["openalex_id"]: row for row in _paper_rows(papers_path)}
    return data, papers


def publication_date(paper):
    value = paper.get("date") or paper.get("publication_date")
    if value:
        return date.fromisoformat(value)
    # Year-only records cannot be assigned safely to one side of arbitrary
    # intra-year cutoffs. Annual boundaries are handled in partition_papers.
    return None


def partition_papers(papers, cutoff, until):
    if cutoff >= until:
        raise ValueError("Require cutoff < until (exclusive)")
    groups = {key: set() for key in ("before", "period", "after", "unknown")}
    for pid, paper in papers.items():
        day = publication_date(paper)
        if day is None and paper.get("year"):
            year = int(paper["year"])
            if cutoff.month == cutoff.day == until.month == until.day == 1:
                day = date(year, 1, 1)
            else:
                raise ValueError(f"{pid}: year-only date requires January 1 boundaries")
        key = ("unknown" if day is None else "before" if day < cutoff
               else "period" if day < until else "after")
        groups[key].add(pid)
    return groups


def pair_key(a, b):
    return tuple(sorted((a, b)))


def build_experiment(data, papers, cutoff, until, cohort="all-abstracts"):
    if cohort not in QUERY_COHORTS:
        raise ValueError(f"Unknown cohort {cohort}")
    groups = partition_papers(papers, cutoff, until)
    historical = groups["before"]
    snapshot = {**data, "professors": [
        {**prof, "papers": [p for p in prof["papers"] if p["id"] in historical]}
        for prof in data["professors"]]}
    edges, new_pairs, baseline_pairs, unknown_pairs = [], {}, set(), set()
    for edge in data["coauthorship_edges"]:
        pair = pair_key(edge["source"], edge["target"])
        ids = set(edge["paper_ids"])
        if any(pid not in papers for pid in ids):
            raise ValueError(f"Edge {pair} references missing papers")
        support = sorted(ids & historical)
        period_support = sorted(ids & groups["period"])
        if ids & groups["unknown"]:
            unknown_pairs.add(pair)
        if support:
            years = [publication_date(papers[p]).year if publication_date(papers[p])
                     else int(papers[p]["year"]) for p in support]
            edges.append({**edge, "paper_ids": support, "weight": len(support),
                          "last_year": max(years)})
            baseline_pairs.add(pair)
        elif period_support:
            abstract_support = [p for p in period_support
                                if str(papers[p].get("abstract") or "").strip()]
            new_pairs[pair] = {"paper_ids": period_support,
                               "abstract_paper_ids": abstract_support,
                               "unknown_date_support": bool(ids & groups["unknown"])}
    snapshot["coauthorship_edges"] = edges
    authors = defaultdict(set)
    for prof in data["professors"]:
        for paper in prof["papers"]:
            authors[paper["id"]].add(prof["id"])
    # Include textless papers for the complete observed collaboration count.
    for edge in data["coauthorship_edges"]:
        for pid in edge["paper_ids"]:
            authors[pid].update((edge["source"], edge["target"]))
    period_abstracts = {pid for pid in groups["period"]
                        if str(papers[pid].get("abstract") or "").strip()}
    collaborative = {p for p in groups["period"] if len(authors[p]) >= 2}
    novel_abstract_papers = {pid for support in new_pairs.values()
                             for pid in support["abstract_paper_ids"]}
    projects = {}
    for pid in sorted(period_abstracts):
        ids = sorted(authors[pid])
        if not ids or (cohort == "collaborative-abstracts" and len(ids) < 2):
            continue
        if cohort == "new-collaboration-abstracts" and pid not in novel_abstract_papers:
            continue
        projects[pid] = {"title": papers[pid].get("title") or "",
                         "abstract": papers[pid]["abstract"].strip(), "author_ids": ids}
    summary = {
        "cutoff": cutoff.isoformat(), "until_exclusive": until.isoformat(),
        "latest_available_publication_date": max((publication_date(p).isoformat()
            for p in papers.values() if publication_date(p)), default=None),
        "faculty_count": len(data["professors"]),
        "historical_papers": len(historical),
        "historical_scoring_papers": len({p["id"] for prof in snapshot["professors"]
                                           for p in prof["papers"]}),
        "baseline_pairs": len(baseline_pairs),
        "removed_papers_on_or_after_cutoff": len(groups["period"] | groups["after"]),
        "excluded_unknown_date_papers": len(groups["unknown"]),
        "unknown_date_supported_pairs": len(unknown_pairs),
        "year_only_date_papers": sum(not publication_date(p) and bool(p.get("year"))
                                     for p in papers.values()),
        "period_papers": len(groups["period"]),
        "period_papers_with_abstract": len(period_abstracts),
        "collaborative_papers": len(collaborative),
        "collaborative_papers_with_abstract": len(collaborative & period_abstracts),
        "abstract_papers_with_new_pairs": len(novel_abstract_papers),
        "actual_new_pairs": len(new_pairs),
        "actual_new_pairs_with_abstract": sum(bool(s["abstract_paper_ids"])
                                               for s in new_pairs.values()),
        "new_pairs_with_uncertain_prior_history": sum(s["unknown_date_support"]
                                                       for s in new_pairs.values()),
        "query_cohort": cohort, "query_papers": len(projects),
        "query_cohort_new_pairs": sum(any(pid in projects for pid in s["paper_ids"]) for s in new_pairs.values()),
        "directional_queries": sum(len(p["author_ids"]) for p in projects.values()),
    }
    snapshot["source_summary"] = summary
    return {"snapshot": snapshot, "projects": projects, "new_pairs": new_pairs,
            "baseline_pairs": baseline_pairs, "summary": summary,
            "novel_abstract_papers": novel_abstract_papers}


def faculty_metadata(data):
    return {p["id"]: {k: v for k, v in p.items() if k != "papers"}
            for p in data["professors"]}


def pair_rows(pairs, faculty):
    for a, b in sorted(pairs):
        yield {"source": a, "target": b, "source_name": faculty[a]["name"],
               "target_name": faculty[b]["name"],
               "source_departments": faculty[a].get("departments", ""),
               "target_departments": faculty[b].get("departments", "")}


PAIR_FIELDS = ["source", "target", "source_name", "target_name",
               "source_departments", "target_departments"]


def department_pair_counts(pairs, faculty):
    result = defaultdict(set)
    for a, b in pairs:
        left = {s.strip() for s in re.split(r"[;|]", faculty[a].get("departments", "")) if s.strip()} or {"Unknown"}
        right = {s.strip() for s in re.split(r"[;|]", faculty[b].get("departments", "")) if s.strip()} or {"Unknown"}
        for departments in itertools.product(left, right):
            result[tuple(sorted(departments))].add((a, b))
    return result


def export_inputs(output, experiment):
    output = Path(output)
    faculty = faculty_metadata(experiment["snapshot"])
    write_json(output / "inventory.json", experiment["summary"])
    write_json(output / "faculty.json", faculty)
    write_json(output / "baseline_edges.json", experiment["snapshot"]["coauthorship_edges"])
    ids = sorted({p["id"] for prof in experiment["snapshot"]["professors"] for p in prof["papers"]})
    write_json(output / "historical_scoring_paper_ids.json", ids)
    rows = []
    for row in pair_rows(experiment["new_pairs"], faculty):
        row.update(experiment["new_pairs"][(row["source"], row["target"])])
        rows.append(row)
    write_csv(output / "actual_new_pairs.csv", rows,
              PAIR_FIELDS + ["paper_ids", "abstract_paper_ids", "unknown_date_support"])
