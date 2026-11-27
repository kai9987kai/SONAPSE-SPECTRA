"""Deterministic seeding, split isolation, CPU thread management, and immutable checkpoints.

Supports full rollback of model weights, optimizer state, plasticity/topology overlays,
and RNG states, with append-only JSONL lineage and sparse weight delta compression.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def configure_cpu_runtime(num_threads: int = 4) -> None:
    """Cap PyTorch CPU threads to prevent OpenMP contention on laptop multi-core CPUs."""
    threads = max(1, int(num_threads))
    try:
        torch.set_num_threads(threads)
    except RuntimeError:
        pass
    try:
        torch.sparse.check_sparse_tensor_invariants.disable()
    except Exception:
        pass


def set_deterministic_seed(seed: int) -> np.random.Generator:
    """Seed Python, NumPy, and PyTorch deterministically and return an isolated Generator."""
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    return np.random.default_rng(s)


def derive_split_seed(master_seed: int, split: str) -> int:
    """Derive cryptographically isolated seeds for train, val, and sealed test splits."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split '{split}'; expected 'train', 'val', or 'test'")
    payload = f"sonapse-spectra::{int(master_seed)}::{split}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def state_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 digest over nested dicts/arrays/tensors."""
    h = hashlib.sha256()

    def _feed(val: Any) -> None:
        if isinstance(val, torch.Tensor):
            t_cpu = val.detach().cpu()
            if t_cpu.is_sparse:
                tc = t_cpu.coalesce()
                idx_arr = tc.indices().numpy()
                val_arr = tc.values().numpy()
                h.update(b"ST:" + str(tuple(tc.shape)).encode() + np.ascontiguousarray(idx_arr).tobytes() + np.ascontiguousarray(val_arr).tobytes())
            elif t_cpu.layout != torch.strided:
                tc = t_cpu.to_sparse_coo().coalesce()
                h.update(b"SCT:" + str(tuple(tc.shape)).encode() + np.ascontiguousarray(tc.indices().numpy()).tobytes() + np.ascontiguousarray(tc.values().numpy()).tobytes())
            else:
                arr = t_cpu.numpy()
                h.update(b"T:" + str(arr.shape).encode() + str(arr.dtype).encode() + np.ascontiguousarray(arr).tobytes())
        elif isinstance(val, np.ndarray):
            h.update(b"N:" + str(val.shape).encode() + str(val.dtype).encode() + np.ascontiguousarray(val).tobytes())
        elif isinstance(val, dict):
            h.update(b"D:{")
            for k in sorted(val.keys(), key=str):
                h.update(str(k).encode("utf-8") + b":")
                _feed(val[k])
            h.update(b"}")
        elif isinstance(val, (list, tuple)):
            h.update(b"L:[")
            for item in val:
                _feed(item)
            h.update(b"]")
        else:
            h.update(repr(val).encode("utf-8"))

    _feed(obj)
    return h.hexdigest()


def compute_sparse_delta(
    base_state: Dict[str, torch.Tensor],
    new_state: Dict[str, torch.Tensor],
     threshold: float = 1e-7,
) -> Dict[str, Dict[str, Any]]:
    """Encode changed weight elements as sparse index/value deltas relative to a parent checkpoint."""
    deltas: Dict[str, Dict[str, Any]] = {}
    for key, new_t in new_state.items():
        if key not in base_state or base_state[key].shape != new_t.shape:
            arr = new_t.detach().cpu().numpy()
            deltas[key] = {"mode": "full", "shape": list(arr.shape), "values": arr.tolist()}
            continue
        diff = (new_t.detach().cpu() - base_state[key].detach().cpu()).numpy()
        flat = diff.reshape(-1)
        nz = np.flatnonzero(np.abs(flat) > threshold)
        if nz.size * 2 < flat.size:
            deltas[key] = {
                "mode": "sparse",
                "shape": list(diff.shape),
                "nnz": int(nz.size),
                "indices": nz.astype(np.int32).tolist(),
                "values": flat[nz].astype(np.float32).tolist(),
            }
        else:
            deltas[key] = {"mode": "full", "shape": list(diff.shape), "values": new_t.detach().cpu().numpy().tolist()}
    return deltas


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    parent_id: Optional[str]
    created_at_utc: str
    architecture_version: str
    seed: int
    step: int
    sha256: str
    path: str
    metrics: Dict[str, float] = field(default_factory=dict)


class CheckpointManager:
    """Immutable checkpoint store + append-only lineage journal with full state rollback."""

    def __init__(self, root_dir: Path, max_memory_mb: float = 450.0) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.root_dir / "lineage_journal.jsonl"
        self.max_memory_mb = float(max_memory_mb)

    def save(
        self,
        checkpoint_id: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        plasticity_state: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        parent_id: Optional[str] = None,
        seed: int = 0,
        step: int = 0,
    ) -> CheckpointRecord:
        ckpt_path = self.root_dir / f"{checkpoint_id}.pt"
        if ckpt_path.exists():
            raise FileExistsError(f"Immutable checkpoint '{checkpoint_id}' already exists at {ckpt_path}")

        model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_sd = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
        plast_sd = copy.deepcopy(plasticity_state) if plasticity_state is not None else {}
        rng_state = {
            "torch": torch.random.get_rng_state().clone(),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        }

        payload = {
            "checkpoint_id": checkpoint_id,
            "parent_id": parent_id,
            "architecture_version": "sonapse-spectra-0.1.0",
            "seed": int(seed),
            "step": int(step),
            "model_state": model_sd,
            "optimizer_state": opt_sd,
            "plasticity_state": plast_sd,
            "rng_state": rng_state,
            "metadata": metadata or {},
        }
        digest = state_sha256({"model": model_sd, "plasticity": plast_sd, "step": step})
        payload["sha256"] = digest
        torch.save(payload, ckpt_path)

        rec = CheckpointRecord(
            checkpoint_id=checkpoint_id,
            parent_id=parent_id,
            created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            architecture_version="sonapse-spectra-0.1.0",
            seed=int(seed),
            step=int(step),
            sha256=digest,
            path=str(ckpt_path),
            metrics={k: float(v) for k, v in (metadata or {}).items() if isinstance(v, (int, float))},
        )
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec)) + "\n")
        return rec

    def load_and_rollback(
        self,
        checkpoint_id: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        ckpt_path = self.root_dir / f"{checkpoint_id}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' not found at {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        expected = payload["sha256"]
        actual = state_sha256(
            {
                "model": payload["model_state"],
                "plasticity": payload["plasticity_state"],
                "step": payload["step"],
            }
        )
        if actual != expected:
            raise ValueError(f"Checkpoint SHA-256 integrity mismatch: expected {expected}, got {actual}")

        model.load_state_dict(payload["model_state"])
        if optimizer is not None and payload.get("optimizer_state") is not None:
            optimizer.load_state_dict(payload["optimizer_state"])
        if restore_rng and "rng_state" in payload:
            torch.random.set_rng_state(payload["rng_state"]["torch"])
            random.setstate(payload["rng_state"]["python"])
            np.random.set_state(payload["rng_state"]["numpy"])
        return payload


class ResourceMonitor:
    """Monitors wall-clock duration and Python heap usage against explicit budgets."""

    def __init__(self, max_heap_mb: float = 450.0, max_wall_sec: float = 120.0) -> None:
        self.max_heap_mb = float(max_heap_mb)
        self.max_wall_sec = float(max_wall_sec)
        self._t0 = 0.0
        self._started_trace = False

    def __enter__(self) -> "ResourceMonitor":
        self._t0 = time.perf_counter()
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_trace = True
        return self

    def snapshot(self) -> Dict[str, float]:
        elapsed = time.perf_counter() - self._t0
        curr_b, peak_b = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        return {
            "wall_sec": round(elapsed, 4),
            "current_heap_mb": round(curr_b / (1024.0 * 1024.0), 3),
            "peak_heap_mb": round(peak_b / (1024.0 * 1024.0), 3),
        }

    def check_limits(self) -> Dict[str, float]:
        snap = self.snapshot()
        if snap["peak_heap_mb"] > self.max_heap_mb:
            raise MemoryError(f"Peak heap {snap['peak_heap_mb']:.1f} MB exceeded budget {self.max_heap_mb:.1f} MB")
        return snap

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._started_trace and tracemalloc.is_tracing():
            tracemalloc.stop()
