"""Lossless compressed query-to-corpus retrieval cache, independent of lambda/NCUT.

Document/sentence cosines originate in FP32, so saving them as FP32 and restoring
FP64 preserves their exact values. Calibration scalars and passage positions are
also preserved. This avoids storing duplicate raw/calibrated score matrices.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from sherlocking_temporal_data import digest


def cached_retrieval(corpus, vectors, options=None):
    if options is None:
        return corpus.retrieve(vectors, None)

    import numpy as np
    import torch

    key = digest({"version": 1, "corpus": options["namespace"],
                  "queries_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
                  "shape": list(vectors.shape), "dtype": str(vectors.dtype)})
    path = Path(options["root"]) / key[:2] / f"{key}.npz"
    nr, n = len(vectors) - 1, len(corpus.paper_ids)
    arrays, metadata = None, None
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"].item()))
                arrays = {name: saved[name] for name in ("full", "sentence", "project", "best_indices")}
            if (metadata["key"] != key or metadata["version"] != 1
                    or any(arrays[name].shape != (nr, n) for name in ("full", "sentence", "best_indices"))
                    or arrays["project"].shape != (n,)
                    or any(arrays[name].dtype != np.float32 or not np.isfinite(arrays[name]).all()
                           for name in ("full", "sentence", "project"))
                    or not np.issubdtype(arrays["best_indices"].dtype, np.integer)
                    or arrays["best_indices"].min() < 0
                    or arrays["best_indices"].max() >= len(corpus.passages)):
                arrays = None
        except (OSError, ValueError, KeyError, EOFError):
            arrays = None
    if arrays is not None:
        def tensor(name, dtype):
            return torch.as_tensor(arrays[name], device=corpus.device, dtype=dtype)

        full, sentence = tensor("full", torch.float64), tensor("sentence", torch.float64)
        raw = .5 * (full + sentence)
        print(f"Retrieval cache hit: {key[:12]}", flush=True)
        return {"full": full, "sentence": sentence,
                "best_indices": tensor("best_indices", torch.long),
                "raw": raw, "calibrated": torch.exp(-options["rbf_beta"] * (1 - raw)),
                "project": tensor("project", torch.float64),
                "active": torch.ones(n, device=corpus.device, dtype=torch.bool),
                "calibration": metadata["calibration"],
                "query": torch.as_tensor(vectors, device=corpus.device, dtype=torch.float32)}

    result = corpus.retrieve(vectors, None)
    arrays = {name: result[name].detach().cpu().numpy().astype(np.float32)
              for name in ("full", "sentence", "project")}
    arrays["best_indices"] = result["best_indices"].detach().cpu().numpy().astype(np.int32)
    arrays["metadata"] = json.dumps({"key": key, "version": 1, "calibration": result["calibration"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Retrieval cache saved: {key[:12]}", flush=True)
    return result
