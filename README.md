# SONAPSE-SPECTRA

**Multidimensional Neuronal Communication, Sparse Magnetic Signed Spectral Mixing, and Spatiotemporal Perception Laboratory**

`SONAPSE-SPECTRA` (`v0.1.0`, Apache-2.0) is a standalone, CPU-first experimental research platform built cleanly alongside verified interfaces from `kai9987kai/Sonapse-LAB` (`NeuroWave-X2`, `AetherGraftBridge`), `Supermix-Aether`, `Graft-brain`, `SONAPSE-MORPHOGENESIS`, and `SYNAPSE-ATLAS` without modifying any upstream repository. It investigates when richer-than-scalar neuronal signalling, sparse directed/signed graph Laplacians, adaptive signal mixers, compartmented geometric representations, and bandwidth-penalized protocol selection genuinely improve performance or efficiency — and when simpler baselines win.

> [!IMPORTANT]
> **Scientific & Claims Discipline:**
> 1. All complex-valued phasors ($z = A e^{i\phi}$), Hermitian Magnetic Signed Laplacians ($L_{\text{mag}}$), and damped graph wave solvers (`CLASSICAL_WAVE_SIM`) are **classical mathematical simulations** with exact real-valued isomorphisms — never physical quantum computation or claims of quantum advantage.
> 2. Synthetic $\mathbb{R}^4$ perception (`T3B`) evaluates geometric inference from 3D slices/projections of mathematical 4-polytopes; no claim is made that biological brains naturally sense a fourth spatial dimension.
> 3. Greater signal dimensionality does **not** automatically produce higher intelligence: all positive, null, and negative findings across **315 primary seed runs** are reported transparently in [research/RESULTS.md](research/RESULTS.md) and [research/LIMITATIONS.md](research/LIMITATIONS.md).

---

## Architecture Overview

```mermaid
flowchart TD
    P["Typed SignalPacket + ProvenanceRecord"] --> S["PacketScheduler (Delays, Refractory, Clock Skew, STE Quantization)"]
    S --> A["CrossGraftAdapterRegistry (Dale's Law Sign & Current Conservation + Aether/X2 Bridges)"]
    A --> M["SpectralConnectomeMixer (Scalar | Vector | Temporal | Magnetic Spectral | Gated | Attention | Learned Routing)"]
    M --> G["NeuromodulatoryPulseGate (Lyapunov Norm Clamp) + DevelopmentalTopologyManager (Frozen Anatomy + Plastic Overlays)"]
    G --> B1["T1: Multi-Graft Signal Separation"]
    G --> B2["T2: Full Larval Drosophila EM Connectome (N=3,013, E=111,243)"]
    G --> B3["T3A (3D+Time) & T3B (R^4 Polytope Slice/Projection)"]
    G --> B4["T4: Causal Rewiring & Counterfactual Replay"]
    G --> B5["T5A (CC0 PDB Proteins 1TEN, 1A2P) & T5B (3D Surface Meshes)"]
```

---

## Repository Structure

```text
sonapse-spectra/
├── configs/experiment_manifest.json   # Preregistered budgets, regimes, channel energy schema
├── src/sonapse_spectra/
│   ├── core/runtime.py                # Deterministic split seeding, SHA-256 checkpoints & full rollback
│   ├── protocol/packet.py             # Typed SignalPacket, SignSemantics, ProvenanceRecord, PacketScheduler
│   ├── adapters/cross_graft.py        # Cross-graft conversion registry + Aether wire & X2 zero-gain bridges
│   ├── spectral/magnetic_laplacian.py # Sparse Hermitian Magnetic Signed Laplacian, Chebyshev & Maslov-Sneppen
│   ├── mixers/signal_mixer.py         # 7 mixer modes, learned protocol selector, pulse gate, inter-graft adapter
│   ├── perception/benchmark_4d.py     # Sense A (3D+Time) & Sense B (R^4 SO(4) polytopes, slices/projections)
│   ├── topology/adaptive_causal.py    # Frozen anatomy + causal overlay rewiring & 5 counterfactual perturbations
│   ├── benchmarks/                    # T1 separation, T2 3,013-neuron fly connectome, T5 PDB & 3D meshes
│   ├── supervision/event_batch.py     # Compact AI review batch exporter, executable validation & rollback
│   ├── experiments/                   # Paired t/Wilcoxon/Hedges' g/Holm stats & parallel resumable runner
│   └── cli.py                         # Unified CLI entrypoint
├── scripts/                           # Smoke, pilot, primary, resume, data verifier, figures & FastAPI server
├── tests/                             # 14 unit, stability, determinism, regression & rollback pytest checks
├── dashboard/                         # Offline-capable 6-panel HTML5/Canvas observatory + measured_data.js
├── checkpoints/                       # Immutable SHA-256 checkpoints & append-only lineage_journal.jsonl
├── results/                           # Raw JSONL runs, statistical summaries, AI supervision receipts & PNG plots
└── research/                          # PROTOCOL.md, PROVENANCE.md, LEDGER.md, RESULTS.md, LIMITATIONS.md, PAPER.md
```

---

## Reproducible Commands

```powershell
# 1. Run full unit, numerical stability, determinism, upstream regression & rollback test suite
$env:PYTHONPATH="src"
python -m pytest -v

# 2. Quick offline zero-network smoke test (< 30s)
python scripts/run_smoke.py

# 3. Verify SHA-256 digests of cached external larval connectome & CC0 PDB structures (or --download)
python scripts/acquire_external_data.py

# 4. Run 2-seed bounded pilot study & export high-priority AI supervision batch
python scripts/run_pilot.py

# 5. Validate & apply reviewed AI supervision batch with automatic rollback protection
python -m sonapse_spectra.cli apply-review --batch results/supervision/pilot_batch_01_reviewed.json

# 6. Execute full preregistered 5-seed primary experiment matrix (315 runs, resumable!)
python scripts/run_primary.py

# 7. Resume an interrupted pilot or primary campaign cleanly from JSONL journals
python scripts/run_resume.py --mode primary

# 8. Regenerate publication PNG figures from measured primary outputs
python scripts/generate_figures.py

# 9. Export static observatory data bundle or launch live local FastAPI server (http://127.0.0.1:8765)
python scripts/serve_dashboard.py --export-static
python scripts/serve_dashboard.py --port 8765
```

---

## Truthful Completion Checklist

| Status | Component / Experiment | Verification Artifact |
| :---: | :--- | :--- |
| `[COMPLETED]` | Upstream source, licence & commit audit (`Sonapse-LAB`, `Supermix-Aether`, `SONAPSE-MORPHOGENESIS`, `Graft-brain`, `NEUROGRAFT`, `SYNAPSE-ATLAS`, `CORTEX-ECCNR`) | `research/PROVENANCE.md` |
| `[COMPLETED]` | Unified `SignalPacket` protocol, `PacketScheduler` (delays, refractory, clock skew, STE quant, noise) & `CrossGraftAdapterRegistry` | `src/sonapse_spectra/protocol/`, `tests/test_protocol_and_adapters.py` |
| `[COMPLETED]` | Sparse Hermitian Magnetic Signed Graph Laplacian (`L_mag`), Chebyshev filtering, Maslov-Sneppen rewiring & 7 signal/connectome mixers | `src/sonapse_spectra/spectral/`, `src/sonapse_spectra/mixers/` |
| `[COMPLETED]` | Synthetic 4D perception in both `3D + Time` (`T3A`) and mathematical $\mathbb{R}^4$ polytope slice/projection (`T3B`) with compartmented encoders | `src/sonapse_spectra/perception/benchmark_4d.py` |
| `[COMPLETED]` | Adaptive causal overlay topology (preserving immutable anatomy) & 5 live dynamical counterfactual perturbations (`T4`) | `src/sonapse_spectra/topology/adaptive_causal.py` |
| `[COMPLETED]` | Full verified 3,013-neuron, 111,243-edge larval *Drosophila* EM connectome arm (`T2`) + held-out CC0 PDB proteins (`1TEN`, `1A2P`) & 3D meshes (`T5`) | `results/raw/primary_runs.jsonl`, `results/primary_summary.json` |
| `[COMPLETED]` | Direct in-session Antigravity AI supervision batch (`8` events) with executable validation & post-teacher-removal transfer check | `results/supervision/ai_supervision_evaluation.json` |
| `[COMPLETED]` | 6-panel interactive observatory (`dashboard/index.html`), 5 measured PNG figures, immutable SHA-256 checkpoints & full research paper | `dashboard/`, `results/figures/`, `research/PAPER.md` |
| `[OPTIONAL / DEFERRED]` | In-memory execution of adult female FlyWire FAFB v783 (`139,255` neurons, `16.8M` edges, `> 2 GB` download) | Deferred due to host `1.83 GB` free RAM budget; documented in `research/LIMITATIONS.md` |

---

## Recommended Next Research Experiment

Run a **native ARM64 or GPU-accelerated 30-seed, 150-epoch study (`~25 minutes` on 1 GPU or native ARM64 PyTorch, `< 4 GB` VRAM)** testing **local three-factor neuromodulatory eligibility traces (e-prop / BTSP) + variance-normalized Magnetic CTC bridges** on the full 3,013-neuron larval *Drosophila* connectome and 50+ non-redundant CC0 PDB domains (`CATH` S40 split), to determine whether local synaptic eligibility resolves the frozen-connectome gradient attenuation identified in `T2` and confirms the medium-effect 4D compartmented (`H4b`, $g=0.80$) and protein dihedral (`H7a`, $R^2=0.209$) advantages at $p_{\text{Holm}} < 0.01$.
