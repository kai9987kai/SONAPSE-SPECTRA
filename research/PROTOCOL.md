# SONAPSE-SPECTRA — Preregistered Research Protocol & Resource Contract

**Protocol Version:** `1.0.0-prereg`  
**Preregistration Timestamp:** `2026-11-27T06:50:00Z` (locked prior to primary experimental runs)

---

## 1. Hardware Audit & Measured Resource Budgets

### 1.1 Measured Host Environment
- **CPU:** Qualcomm Snapdragon X Plus (8 physical / 8 logical cores @ 3.30 GHz, Windows 11 ARM64)
- **RAM:** `15.61 GB` total physical RAM, `1.83 GB` free at baseline audit
- **Disk:** `19.43 GB` free on `C:\`
- **Accelerator:** Integrated Qualcomm Adreno X1-45 GPU (`0 MB` dedicated CUDA VRAM; `torch 2.11.0+cpu` execution)
- **Measured Micro-Benchmark Baseline (`data/external/provenance_manifest.json`):**
  - Full 3,013-neuron, 111,243-edge larval *Drosophila* sparse CSR footprint: `880.86 KB`
  - Sparse 8-channel SpMV step on full larval connectome: `0.912 ms`
  - Sparse Hermitian Magnetic Graph Laplacian `eigsh(k=16)` on full larval connectome: `249.89 ms`
  - Peak Python heap during profiling: `69.38 MB`

### 1.2 Hard Per-Run & Campaign Resource Budgets
To prevent swapping or OOM on `1.83 GB` free RAM while achieving statistically valid multi-seed replication:
- **Peak Process Memory Cap:** `<= 450 MB` RSS per experiment process (`tracemalloc` monitored; dense $N \times N$ matrices forbidden for $N > 256$).
- **PyTorch CPU Thread Cap:** `torch.set_num_threads(4)` to eliminate OpenMP thread-contention overhead on small/medium graph tensors.
- **Per-Seed Single-Benchmark Time Budget:** `<= 12 s` wall-clock on synthetic/biological benchmarks; `<= 20 s` on real 3D PDB protein graph runs.
- **Total Campaign Wall-Clock Budget:** Smoke test `<= 15 s`; Pilot study `<= 60 s`; Primary 5-seed multi-benchmark suite `<= 360 s` (6 minutes); Storage footprint `<= 50 MB` total (`results/` + `checkpoints/`).
- **Direct Antigravity AI Supervision Budget:** Strictly bounded to **1 pilot review batch (`<= 12` high-uncertainty/disagreement events)** exported as compact JSON summaries (`<= 8 KB`), genuinely inspected and rated in-session with explicit hold-out evaluation after teacher removal. Zero paid external API calls; zero scripted heuristics mislabelled as AI supervision.

---

## 2. Core Research Questions & Preregistered Hypotheses

We test whether multidimensional neuronal communication, adaptive signal mixing, and compartmented geometric representations improve task performance, prediction accuracy, coordination, and noise robustness **under matched wire bandwidth and matched compute/parameters** — explicitly testing the null hypothesis that richer-than-scalar signalling merely adds overhead without genuine representational benefit.

| ID | Hypothesis Statement | Primary Task Suite | Falsification / Null Criterion |
| :---: | :--- | :--- | :--- |
| **H1 (Matched-Bandwidth Multiplexing)** | Under equal effective wire bits/step (`B = 128` payload bits/step), `phase_spectral` and `adaptive_mixer` achieve lower MSE / higher accuracy than `scalar_only` and `matched_vector` when multiple oscillatory/temporal sources share a bottlenecked inter-graft bus. | T1: Cocktail-Party Multi-Graft Signal-Source Separation & Phase Interference | Null retained if paired mean improvement over `matched_vector` has Holm-adjusted $p \ge 0.05$ or CIs cross zero. |
| **H2 (Directed/Signed Magnetic Spectral Advantage)** | Sparse Hermitian Magnetic Signed Graph Laplacian filtering (`L_mag`, preserving edge direction and Dale's Law signs) outperforms undirected positive symmetrized Laplacian (`L_sym`, upstream NeuroWave-X2 baseline) on directed causal cascade & connectome propagation tasks. | T2: Full Larval *Drosophila* Connectome (`N=3,013`) Sensory-to-Motor Propagation + Directed Motif Benchmark | Null retained if `L_mag` fails to improve held-out prediction MSE over `L_sym` across $n=5$ seeds. |
| **H3 (Biological Connectome Topology vs Rewired Null)** | On sensory-to-output spatiotemporal integration, the authentic larval *Drosophila* connectome (`N=3,013`, `E=111,243`) outperforms its Maslov-Sneppen degree-preserving directed rewired null graph when paired with topology-aware spectral/phase signalling. | T2: Biological Connectome Arm vs Degree-Preserving Rewired vs Conventional GRU/MPNN | Report exact effect size (positive or negative!) honestly; do not assume biological topology always wins on arbitrary tasks. |
| **H4 (4D Perception — Sense A & Sense B)** | Compartmented geometric representations (`location`, `direction`, `time/phase`, `uncertainty`, `relational_geometry`) combined with phase/temporal signalling reduce hidden-$w$ inference error, $SO(4)$ trajectory prediction error, and 4D tesseract-bypass navigation cost compared to flat scalar representations receiving identical 3D slice/projection observations. | T3A (3D+Time Occlusion & Multimodal Ordering) & T3B ($\mathbb{R}^4$ Spatial Polytope Slice/Projection & Navigation) | Null retained if flat `matched_vector` matches or beats compartmented representation at equal parameter budget. |
| **H5 (Bandwidth-Penalized Learned Protocol Selection)** | Under an explicit metabolic energy + wire-bit penalty $\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_{\text{bw}} C_{\text{bits}} + \lambda_{\text{E}} C_{\text{energy}}$, neurons with `learned_routing` dynamically allocate high-cost vector/hybrid packets to high-surprise intervals and cheap scalar/sparse packets to quiescent intervals, dominating fixed protocols on the Pareto frontier (Task Loss vs Bits/Step). | T1 + T4: Adaptive Topology & Protocol Selection | Null retained if `learned_routing` does not Pareto-dominate or improve net penalized utility over fixed protocols. |
| **H6 (Causal vs Random Structural Rewiring)** | Bounded developmental rewiring guided by counterfactual do-calculus contribution and prediction-error bottlenecks (`causal_rewire`, preserving frozen anatomical edges) outperforms `fixed_topology` and `random_rewire` under channel lesions and timing jitter. | T4: Developmental Rewiring & Counterfactual Perturbation Suite | Null retained if `random_rewire` achieves comparable post-lesion recovery. |
| **H7 (Real Non-Toy Modality Transfer)** | On real experimental 3D protein structures (`RCSB PDB` CC0) and held-out 3D manifold meshes, directional/phase-aware graph signalling improves held-out backbone dihedral $(\phi, \psi)$ circular MAE and discrete curvature prediction without inflating parameter count. | T5: Real 3D Protein Structure Graph (`PDB`) & 3D Surface Mesh Curvature | Evaluated exclusively on sealed held-out structures (`1TEN`, `1A2P`) using native domain metrics (`circular_mae_rad`, `r2`, `rmse`). |

---

## 3. Experimental Matrix & Resource Regimes

### 3.1 Seven Canonical Communication Arms (`C1`–`C7`)
1. `C1_scalar_only`: Weighted scalar rate/spike packets (`1` float/message, ordinary point-to-point baseline).
2. `C2_matched_vector`: Multi-channel real vector messages matched in width/parameters (`D` channels).
3. `C3_phase_spectral`: Complex-valued / real-isomorphic phase-coded oscillators (CTC gating) + sparse directed/signed Magnetic Laplacian spectral carriers (`L_mag`).
4. `C4_temporal_pattern`: Multi-timescale temporal spike/burst kernel + conduction-delay tapped lines.
5. `C5_adaptive_mixer`: Trainable multi-compartment mixer combining gated, attention, phase-sync, and Chebyshev spectral filtering with bounded neuromodulatory reset pulses.
6. `C6_learned_routing`: Coexisting protocols with bandwidth/energy-penalized Gumbel-Softmax protocol selector per cluster/graft + cross-graft provenance adapters.
7. `C7_structural_adaptive`: `C6_learned_routing` + bounded causal developmental overlay rewiring (preserving frozen anatomical reference connectivity).

*(Plus targeted controls: `ctrl_undirected_laplacian` [upstream regression reproduction], `ctrl_classical_wave_sim` [damped graph wave equation vs classical vector], `ctrl_naive_concat_fusion` [concatenation without timing/provenance adapter], `ctrl_ordinary_no_pulse` [without shock/pulse neuromodulator], `ctrl_random_rewire`, `ctrl_gru`, and `ctrl_mpnn`.)*

### 3.2 Three Resource-Matching Regimes
- **Regime R1 (Matched Bandwidth):** Strict wire cap (`128` payload bits/step via precision quantization `2/4/8/16/32`-bit and sparsity scheduling; headers accounted separately and jointly).
- **Regime R2 (Matched Compute / Parameters):** Hidden widths adjusted so trainable parameter counts lie within $\pm 5\%$ across arms and MACs/step are explicitly logged.
- **Regime R3 (Unrestricted Reference):** Full native representation width (`32`-bit floats, all protocol channels active) to measure upper-bound expressivity vs efficiency cost.

---

## 4. Replication, Sealed Splits & Statistical Analysis Plan

1. **Unit of Replication:** Each **independent training + evaluation run** initialized with a distinct deterministic master seed (`seeds = [101, 202, 303, 404, 505]`, $n = 5$ independent replicates per primary arm) is a single observation. Time steps or episodes within a run are **never** treated as independent samples.
2. **Data Splits & Sealed Final Test:**
   - Every task defines disjoint `train`, `val` (used during pilot & hyperparameter/teacher review), and **sealed `test`** splits (generated with an isolated cryptographic hash offset `seed + 99991` or held-out PDB structures `1TEN`, `1A2P`).
   - The sealed `test` split is **never** accessed during training, hyperparameter selection, causal edge nomination, or Antigravity AI supervision review.
3. **Statistical Estimators:**
   - Paired mean difference $\Delta$, sample standard deviation, nonparametric percentile/BCa bootstrap 95% confidence intervals (`2,000` resamples), paired $t$-test & Wilcoxon signed-rank $p$-values (noting explicitly that for $n=5$, minimum two-sided Wilcoxon $p = 0.0625$, so paired $t$-tests with Shapiro normality checks and Hedges' $g$ small-sample corrected effect sizes are reported alongside exact Wilcoxon statistics), and Holm-Bonferroni family-wise error correction across primary comparisons.
4. **Honest Reporting & Stopping Criteria:**
   - Execute `smoke` $\to$ `pilot` ($n=2$ seeds, lock hyperparameters & run 1 bounded AI supervision batch) $\to$ `primary` ($n=5$ seeds across locked protocol).
   - Report all negative results, overhead penalties, interference failures, and underpowered comparisons transparently.
