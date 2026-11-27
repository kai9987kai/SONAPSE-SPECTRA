# SONAPSE-SPECTRA — Model Cards & Checkpoint Registry

All checkpoints are persisted immutably under `checkpoints/` with deterministic SHA-256 verification digests logged in `checkpoints/lineage_journal.jsonl` and full rollback support for weights, AdamW optimizer moments, plasticity/topology overlays, and RNG states.

---

## 1. `pilot_c6_seed101_base` & `pilot_c6_seed101_post_ai_review`
- **Architecture:** `MultiGraftSeparatorModel` (`16` recurrent connectome nodes, `16` channels, `C6_learned_routing` Gumbel-Softmax protocol selector across `[scalar, temporal, phase_spectral, vector, hybrid]` + `InterConnectomeAdapter` + `NeuromodulatoryPulseGate`).
- **Task & Regime:** `T1_signal_separation` under `R1_matched_bandwidth` (`8`-bit STE wire quantization, `128` bits/step budget).
- **Supervision Lineage:**
  - `pilot_c6_seed101_base`: Pre-review pilot checkpoint at epoch 14.
  - `pilot_c6_seed101_post_ai_review`: Child checkpoint after direct in-session Antigravity review of 8 validation events (`results/supervision/pilot_batch_01_reviewed.json`), passing executable validation (`0.2756 -> 0.2420` validation MSE; zero rollback triggered) and retaining gains after teacher removal on sealed held-out test (`0.2765 -> 0.2164`) and unseen aliased/clock-skewed transfer (`0.3220 -> 0.2385`).
- **Intended Scope & Non-Claims:** Experimental multi-graft source-separation research model. All complex phase/spectral operations are classical floating-point linear algebra; no physical quantum hardware or biological clinical application is claimed.

---

## 2. `primary_c5_adaptive_seed101`
- **Architecture:** `MultiGraftSeparatorModel` (`C5_adaptive_mixer` combining content-keyed cross-protocol attention, context-gated Magnetic Signed Chebyshev spectral filtering, and bounded neuromodulatory phase-coordination gate).
- **Task:** `T1_signal_separation` primary reference checkpoint (`seed=101`, `step=20`).
- **Verification:** Reloadable via `CheckpointManager.load_and_rollback("primary_c5_adaptive_seed101", model, optimizer)` with strict SHA-256 verification.
