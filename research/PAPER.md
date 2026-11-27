# Multidimensional Neuronal Communication, Sparse Magnetic Spectral Mixing, and Spatiotemporal Perception on Graph Networks: An Empirical Study in SONAPSE-SPECTRA

**Authors:** SONAPSE-SPECTRA Research Engineering (with disclosed in-session Antigravity AI engineering and bounded pilot event review)  
**Date:** November 27, 2026  
**Repository:** Standalone `SONAPSE-SPECTRA` Laboratory (`v0.1.0`, Apache-2.0)

---

## Abstract

Artificial and connectome-inspired graph networks commonly restrict inter-neuronal signalling to scalar weighted rates or unstructured dense vectors, and existing spectral communication layers in upstream `Sonapse-LAB` (`NeuroWave-X2`) and `Supermix-Aether` silently clamp negative inhibitory weights and symmetrize directed adjacencies before dense eigendecomposition. We present **SONAPSE-SPECTRA**, a standalone, CPU-reproducible experimental laboratory testing whether typed multidimensional neuronal packets, sparse directed/signed spectral operators, trainable multi-stream mixers, compartmented geometric encodings, and bandwidth-penalized protocol selection improve source separation, spatiotemporal perception, and structural prediction under matched resource budgets. Across **315 independent primary runs** ($n=5$ paired seeds per arm, sealed held-out test splits, `< 59 MB` peak Python heap), we evaluate seven communication paradigms (`C1`–`C7`) across three resource regimes (matched wire bandwidth, matched compute, unrestricted), the cryptographically verified **full 3,013-neuron, 111,243-edge larval *Drosophila* brain connectome**, two distinct 4D perception benchmarks (`3D + Time` occlusion/ordering and mathematical $\mathbb{R}^4$ polytope slice/projection inference), developmental causal rewiring with live counterfactual perturbations, and two non-toy structural modalities (**held-out CC0 experimental PDB proteins `1TEN` and `1A2P`** and **3D manifold meshes**).

Our findings refute any blanket claim that higher signal dimensionality automatically creates superior intelligence, while isolating three robust mechanisms with clear domain utility: (1) **bandwidth-penalized learned protocol routing (`C6`)** cuts wire bandwidth and communication energy by **50.8%** ($63.0 \pm 6.6$ vs $128.0$ bits/step, Holm-adjusted $p = 2.5 \times 10^{-4}$, Hedges' $g = 7.87$) while outperforming scalar signalling; (2) **sparse Hermitian Magnetic Signed Graph Laplacians (`L_mag`)** preserve synaptic directionality and Dale's Law polarity without dense matrices, achieving the lowest Ramachandran dihedral circular MAE ($0.3944\text{ rad}$) and **2.5$\times$ higher 3D burial $R^2$ ($0.2086$ vs $0.0843$)** than upstream undirected Laplacians (`L_sym`) on held-out experimental proteins; and (3) **5-compartment geometric representations** (`location`, `direction`, `time/phase`, `uncertainty`, `relational_geometry`) yield the lowest prediction error on both occluded `3D + Time` trajectories ($-17.7\%$ vs flat scalar) and partial-slice $\mathbb{R}^4$ polytope inference ($-6.6\%$ vs parameter-matched flat mixer, 95% bootstrap CI $[+0.006, +0.052]$). Conversely, compact `GRU`/`MPNN` baselines outperform 12-epoch backpropagation through frozen 3,013-neuron insect connectomes on generic low-dimensional sensorimotor tasks, and classical damped graph wave solvers offer no accuracy or energy advantage over classical phase/spectral channels.

---

## 1. Introduction

Biological and neuromorphic circuits communicate through heterogeneous physical degrees of freedom: spike timing, oscillatory phase coherence (Fries, 2015), burst multiplexes, neuromodulatory broadcast pulses, and anatomically structured axonal delays. Yet when translating these ideas into computational graph networks, two opposing failure modes frequently arise:
1. **Silent Reductionism:** Rich inter-module states are flattened prematurely into unsigned or symmetrized scalar/vector streams, discarding conduction delays, inhibitory signs, uncertainty, and cross-graft provenance.
2. **Uncontrolled Complexity Inflation:** Extra oscillatory, wave-like, or attention layers add parameters, wire bits, and FLOPs without matched-bandwidth or matched-compute baselines, confounding genuine representational gains with raw capacity increases.

`SONAPSE-SPECTRA` resolves both failure modes by pairing a unified, wire-accounted neuronal packet protocol with strict preregistered controls (`research/PROTOCOL.md`), upstream regression audits (`research/PROVENANCE.md`), and full multi-seed statistical testing across synthetic, connectomic, geometric, and real biomolecular benchmarks.

---

## 2. Related Work & Upstream Source Audit

Prior to designing `SONAPSE-SPECTRA`, we audited exact `HEAD` source files across eight repositories in the `kai9987kai` research ecosystem (`Sonapse-LAB` `363681d`, `Supermix-Aether` `d0c8411`, `SONAPSE-MORPHOGENESIS` `3c1975b`, `Graft-brain` `0c00b3c`, `NEUROGRAFT` `8c2444b`, `SYNAPSE-ATLAS` `8d82b52`, `CORTEX-ECCNR` `529d5f5`, and `SONAPSE-ORIGIN` `888b4ea`):

- **Graph Spectral Filtering & Directed Signed Networks:** Defferrard et al. (2016) introduced $O(K|E|)$ Chebyshev polynomial graph filtering on undirected Laplacians. Zhang et al. (2021, *MagNet*) and Fanuel et al. (2018) generalized spectral graph theory to directed graphs via Hermitian Magnetic Laplacians, while Kunegis et al. (2010) analyzed signed Laplacians. Our source inspection revealed that `Sonapse-LAB/synapse/neurowave_x2/spectral_basis.py` and `aether_graft_bridge.py` execute `A = np.maximum(adjacency, 0.0); A = 0.5 * (A + A.T)` followed by dense `eigh(L)`, erasing both feedforward synaptic orientation and Dale's Law inhibitory polarity.
- **Oscillatory Coherence & Classical Simulation Discipline:** Kuramoto (1984) coupled oscillators and Communication-Through-Coherence (CTC; Fries, 2015) provide classical dynamical mechanisms for selective routing. Upstream `synapse/quantum_kuramoto.py` used "quantum-inspired" terminology for a classical $\cos^2((\theta_i - \psi)/2)$ gate; in `SONAPSE-SPECTRA`, all complex phasors $z = A e^{i\phi}$, Hermitian operators, and damped graph wave solvers are strictly formulated and labelled as **classical simulations** with exact real-block isomorphisms.
- **Cross-Graft & Connectome Computing:** Winding et al. (2023, *Science*) mapped the complete L1 larval *Drosophila* brain connectome (`3,016` neurons), processed by Pedigo et al. (2023, *eLife*; `3,013` neurons, `111,243` directed weighted edges in `SYNAPSE-ATLAS`). Maslov & Sneppen (2002, *Science*) established directed degree-preserving edge swapping as the rigorous null control for motif and topological specificity.

---

## 3. Preregistered Hypotheses

Locked in [PROTOCOL.md](file:///c:/Users/kai99/Desktop/hj/research/PROTOCOL.md) (`L-004`) prior to primary execution:
- **`H1` / `H1b`:** Under matched wire bandwidth (`R1`), `C5_adaptive_mixer` and `C3_phase_spectral` improve multi-graft source separation over `C2_matched_vector` and `C1_scalar_only`.
- **`H2`:** Sparse Hermitian Magnetic Signed Laplacian carriers (`L_mag`) outperform upstream symmetrized positive Laplacians (`L_sym`) on directed signed graphs.
- **`H3`:** Authentic whole-brain larval *Drosophila* EM connectivity outperforms a Maslov-Sneppen degree-preserving directed rewired null graph.
- **`H4a` / `H4b`:** 5-compartment geometric representations outperform flat representations on `3D + Time` occlusion/ordering (`T3A`) and $\mathbb{R}^4$ polytope slice/projection perception (`T3B`).
- **`H5`:** Bandwidth/energy-penalized learned protocol selection (`C6`) significantly reduces wire bits/step vs `C2_matched_vector` under matched compute (`R2`).
- **`H6`:** Counterfactual do-calculus developmental rewiring (`causal_rewire`) outperforms `random_rewire` while preserving immutable anatomical edges.
- **`H7a` / `H7b`:** Phase/Magnetic-spectral signalling improves held-out 3D PDB protein backbone dihedral prediction (`T5A`) and 3D manifold mesh curvature (`T5B`) over scalar message passing.

---

## 4. Mathematical Methods & System Architecture

```mermaid
flowchart LR
    subgraph Protocol["1. Unified Typed Signal Protocol"]
        PKT["SignalPacket (src, dst, ts, delay, chan, amp, vec, phase, freq, uncert, sign, prov)"]
        SCHED["PacketScheduler (Delay Ring Queue, Refractory, Clock Skew, STE Quant, Noise)"]
        ADAPT["CrossGraftAdapterRegistry (Dale Sign & Energy Conservation + Aether/X2 Compat)"]
        PKT --> SCHED --> ADAPT
    end

    subgraph Mixers["2. Sparse Spectral & Trainable Mixers"]
        LMAG["Sparse Hermitian Magnetic Signed Laplacian L_mag (2N x 2N Real Isomorphism)"]
        MIX["SpectralConnectomeMixer (Scalar | Vector | Temporal | Mag-Spec | Gated | Attn | Wave)"]
        SEL["Bandwidth/Energy-Penalized Gumbel-Softmax Protocol Selector (C6/C7)"]
        PULSE["NeuromodulatoryPulseGate (Lyapunov Clamp ||h|| <= 3.5)"]
        ADAPT --> MIX
        LMAG --> MIX
        SEL --> MIX --> PULSE
    end

    subgraph Tasks["3. Benchmarks & Causal Validation"]
        T1["T1: Multi-Graft Cocktail-Party Separation"]
        T2["T2: Larval Drosophila EM Connectome (N=3,013)"]
        T3["T3A (3D+Time) & T3B (R^4 Polytope Slices)"]
        T4["T4: Developmental Overlay & Counterfactuals"]
        T5["T5A (CC0 PDB Proteins) & T5B (3D Meshes)"]
        PULSE --> T1 & T2 & T3 & T4 & T5
    end
```

### 4.1 Unified Signal Protocol & Cross-Graft Adapters
Each immutable `SignalPacket` (`src/sonapse_spectra/protocol/packet.py`) validates finite bounds ($|A| \le 100$), precision $b \in \{2, 4, 8, 16, 32\}$, explicit Dale's Law sign semantics (`UNSIGNED_NONNEG`, `EXCITATORY_PLUS`, `INHIBITORY_MINUS`, `SIGNED_BIPOLAR`), wire cost $B_{\text{wire}} = B_{\text{payload}} + B_{\text{header}}$, metabolic cost in picojoules, and SHA-256 integrity digests. `CrossGraftAdapterRegistry` maps across all 8 channel types through an energy-calibrated latent space that raises a hard `SignalProtocolError` on any silent loss of non-zero cross-graft current while preserving presynaptic sign polarity and appending hop provenance.

### 4.2 Sparse Hermitian Magnetic Signed Graph Laplacian (`L_mag`)
For a sparse directed signed weight matrix $W \in \mathbb{R}^{N \times N}$, let $A^{(s)}_{ij} = \frac{1}{2}(|W_{ij}| + |W_{ji}|)$, directional skew $\Delta_{ij} = |W_{ij}| - |W_{ji}|$, and net symmetric sign $S_{ij} = W_{ij} + W_{ji}$. We define the sparse complex adjacency:
$$H^{(q, \eta)}_{ij} = A^{(s)}_{ij} \big((1 - \eta) + \eta\,\text{sgn}_{\pm}(S_{ij})\big) \exp\!\left(i\,2\pi q \frac{\Delta_{ij}}{2 A^{(s)}_{ij} + \epsilon}\right)$$
Because $\text{sgn}_{\pm}(S_{ij}) = \text{sgn}_{\pm}(S_{ji}) \in \{-1, +1\}$ is symmetric and $\Delta_{ji} = -\Delta_{ij}$ is skew-symmetric, $H^{(q,\eta)}$ is strictly **Hermitian** ($H^* = H$), and the normalized operator
$$L^{(q,\eta)}_{\text{mag}} = I - (D^{(s)})^{-1/2} H^{(q,\eta)} (D^{(s)})^{-1/2}$$
possesses strictly real eigenvalues $\lambda_k \in [0, 2]$. Using the exact real block isomorphism $\mathcal{R}(L_{\text{mag}}) = \begin{bmatrix} \text{Re}(L_{\text{mag}}) & -\text{Im}(L_{\text{mag}}) \\ \text{Im}(L_{\text{mag}}) & \text{Re}(L_{\text{mag}}) \end{bmatrix} \in \mathbb{R}^{2N \times 2N}$, we execute $O(K|E|)$ Chebyshev recurrence $T_k(L_{\text{mag}} - I)$ (`T1`, `T3`, `T4`, `T5`) and $O(|E|)$ sparse Lanczos `eigsh` carrier projection (`T2`, $N=3,013$) without constructing dense $N \times N$ biological matrices.

### 4.3 Synthetic 4D Perception (`3D + Time` vs $\mathbb{R}^4$ Spatial Polytopes)
In `T3A` (`3D + Time`), two 3D bodies traverse an occlusion zone ($|x_1| < 0.35$) where visual coordinates vanish alongside asynchronous delayed audio/visual event pulses. In `T3B` ($\mathbb{R}^4$), regular 4-polytopes (`16-cell` orthoplex in training/eval; `8-cell` tesseract and `24-cell` in geometry tests/explorer) undergo exact $SO(4)$ Givens rotations across all six planes $(xy, xz, xw, yz, yw, zw)$. All models receive **identical lower-dimensional observations** — perspective projections $\mathbf{p}_{3\text{D}} = (x, y, z) / (3.2 - w)$ with $w < -0.35$ occlusion plus thin 3D hyperplane slice intensities $\exp(-\frac{1}{2}((w - w_0)/\sigma)^2)$ — with raw $w$ strictly withheld.

---

## 5. Datasets, Controls & Statistical Protocol

- **Independent Replicates & Sealed Splits:** Every primary condition was run across $n = 5$ independent master seeds (`101, 202, 303, 404, 505`), using SHA-256-isolated seeds for `train`, `val`, and sealed `test` splits (`derive_split_seed`).
- **Biological Connectome (`T2`):** Verified `larva-full.json` (`SHA-256: 99757188...`, `3,013` neurons, `111,243` directed edges; Winding et al., 2023; Pedigo et al., 2023, MIT/CC-BY-4.0), compared against Maslov-Sneppen directed degree-preserving rewired nulls, upstream `L_sym`, `GRU`, and `MPNN` under identical observations and targets.
- **Non-Toy Structural Modalities (`T5A` & `T5B`):** 12 experimental CC0 protein structures from RCSB PDB (`8` train: `1CRN, 1UBQ, 1L2Y, 1VII, 5PTI, 1SHG, 1PGA, 1ENH`; `2` val: `2CI2, 1CSP`; `2` sealed held-out test: Tenascin `1TEN` and Barnase `1A2P`) evaluated in native circular dihedral MAE (radians) and burial $R^2$, plus held-out bumpy 3D manifold meshes evaluated in mean-curvature RMSE.
- **Statistical Analysis:** Paired $t$-tests, exact two-sided Wilcoxon signed-rank tests, small-sample corrected Hedges' $g_z$, 2,000-resample bootstrap 95% CIs, and step-down Holm-Bonferroni correction across all 10 preregistered primary comparisons.

---

## 6. Measured Experimental Results

Complete numerical tables are archived in [RESULTS.md](file:///c:/Users/kai99/Desktop/hj/research/RESULTS.md) and [primary_summary.json](file:///c:/Users/kai99/Desktop/hj/results/primary_summary.json), with measured figures in `results/figures/fig1`–`fig5.png`:

1. **50.8% Wire-Bandwidth Savings via Learned Protocol Selection (`H5` Confirmed):** In `T1` (`R2` matched compute), `C6_learned_routing` reduced payload traffic from `128.0` to `63.02 ± 6.61` bits/step ($\Delta = +64.98$ bits/step, 95% CI `[59.54, 69.86]`, $t = 21.99$, $p_{\text{Holm}} = 0.00025$, $g_z = 7.87$) and energy from `83.2` to `42.3` pJ/step while beating `C1_scalar_only` MSE (`0.2913` vs `0.3115`).
2. **Multi-Source Unmixing Across Regimes (`T1`):** `C3_phase_spectral` achieved the lowest MSE in `R1` (`0.2742 ± 0.0113`, noisy `0.2766 ± 0.0075`) and `R3` (`0.2666 ± 0.0192` at half the bits of `C2_matched_vector` `0.2854`), while `C4_temporal_pattern` led `R2` (`0.2616 ± 0.0358`).
3. **Directed/Signed `L_mag` Advantage on Real 3D Proteins (`T5A`):** On sealed held-out `1TEN` and `1A2P` (`17,577` params across all arms), `C3_phase_spectral` (`L_mag`) achieved the best dihedral circular MAE (`0.3944 ± 0.0149 rad`) and improved 3D coordination $R^2$ to **`0.2086 ± 0.0760`** vs `0.0843 ± 0.0564` for upstream undirected `L_sym`, `0.0115` for `C2_matched_vector`, and `0.0044` for `C1_scalar_only`.
4. **Compartmented Geometric Advantage in `3D + Time` & $\mathbb{R}^4$ (`T3A`/`T3B`):** Compartmented `C5_adaptive_mixer` achieved the best MSE on both `T3A` (`0.6363` vs `0.7734` flat scalar) and `T3B` (`0.4142` vs `0.4433` flat `C5`, 95% Boot CI `[+0.0060, +0.0521]`, $g_z = 0.80$, hidden-$w$ MAE `0.7820`).
5. **Counterfactual Causal Sensitivity (`T4`):** Live dynamical `alter_phase` degraded `T4` MSE by `+48.0%` (`0.2492 -> 0.3688`) and `remove_channel` by `+34.7%` (`0.3357`), confirming genuine reliance on phase alignment and multi-channel diversity while preserving 100% of anatomical edges.

---

## 7. Negative Results & Falsifications

- **Coarse `4`-Bit Quantization Penalizes Wide Attention Mixers (`H1`):** Under `R1` `4`-bit STE quantization, `C5_adaptive_mixer` (`0.2979`) lagged simpler `8`-bit `C3_phase_spectral` (`0.2742`) and `gated_mixture` (`0.2751`).
- **Frozen Whole-Brain Connectomes vs Compact `GRU`/`MPNN` (`T2`, `H2`, `H3`):** On 12-epoch generic 12D$\to$6D sensorimotor regression, `GRU` (`0.2180`) and `MPNN` (`0.2294`) beat all frozen 3,013-neuron connectome arms (`0.2660`–`0.2685`), and authentic EM wiring did not beat its Maslov-Sneppen degree-preserving null (`0.26641` vs `0.26632`). Biological topology is not a universal inductive prior for arbitrary tasks without local synaptic plasticity or neuromodulatory credit assignment.
- **Multiplicative Constraint Damping & Classical Wave Control:** Uncalibrated `softplus * Dale * sigmoid * CTC` cross-graft gating converged more slowly (`0.2979`) than unconstrained concatenation (`0.1957`) under constant lag, and `classical_wave_sim` (`0.2891`, `25.6` pJ/step) offered no gain over `C2_matched_vector` (`0.2773`, `20.8` pJ/step).

---

## 8. Active AI Supervision & Post-Teacher Persistence

During the pilot phase, 8 high-uncertainty/disagreement validation events from `pilot_c6_seed101_base` were exported to `pilot_batch_01_pending.json` and directly inspected by Antigravity (`pilot_batch_01_reviewed.json`), keeping programmatic `auto_rating` strictly separate from `ai_rating`. Whereas the scripted heuristic recommended `"keep_current"` on all 8 events, AI inspection identified severe under-allocation of `phase_spectral` (`~11%` vs `46%` `temporal`) on high-RMS inputs and applied bounded edits (`bw_penalty_weight: 0.03 -> 0.015`, `prefer_spectral_bias_delta: +0.05..+0.18`). Validation MSE improved (`0.2756 -> 0.2420`), and after **complete teacher removal** and 4 autonomous steps, gains persisted on both sealed held-out test (`0.2765 -> 0.2164`, `-21.7%`) and an unseen aliased/clock-skewed task (`0.3220 -> 0.2385`, `-25.9%`).

---

## 9. Limitations, Reproducibility & AI Assistance Disclosure

- **Limitations:** Detailed in [LIMITATIONS.md](file:///c:/Users/kai99/Desktop/hj/research/LIMITATIONS.md), including x86-on-ARM64 PyTorch emulation step latency (`12`–`15` full-batch epochs), $n=5$ statistical power for medium effect sizes ($g \approx 0.4$–$0.8$), modelled local-interneuron inhibitory signs in `larva-full.json`, and deferral of multi-GB adult FlyWire FAFB v783 execution on a `1.83 GB` free RAM host.
- **Reproducibility:** Full deterministic code, pinned `requirements.lock.txt`, SHA-256 dataset verifier (`scripts/acquire_external_data.py`), `14/14` automated tests (`pytest`), immutable checkpoints (`checkpoints/`), and CLI commands (`smoke`, `pilot`, `apply-review`, `primary`, `resume`) are provided in this repository.
- **AI Assistance Disclosure:** Antigravity (Google DeepMind agentic engineering assistant) authored the standalone codebase, audited upstream `kai9987kai` repositories, executed all automated tests and experiments locally, performed the bounded 8-event pilot review logged in `results/supervision/`, and drafted the research documentation strictly from measured outputs.

---

## References

1. Defferrard, M., Bresson, X., & Vandergheynst, P. (2016). Convolutional neural networks on graphs with fast localized spectral filtering. *NeurIPS 29*, arXiv:`1606.09375`.
2. Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*, 634, 124–138. DOI: `10.1038/s41586-024-07558-y`.
3. Fanuel, M., Alaíz, C. M., & Suykens, J. A. K. (2018). Magnetic eigenmaps for the visualization of directed networks. *Appl. Comput. Harmon. Anal.*, 44(1), 139–153. DOI: `10.1016/j.acha.2016.03.005`.
4. Fries, P. (2015). Rhythms for cognition: Communication through coherence. *Neuron*, 88(1), 220–235. DOI: `10.1016/j.neuron.2015.09.034`.
5. Kunegis, J. et al. (2010). Spectral analysis of signed graphs for clustering, prediction and visualization. *SDM 2010*, DOI: `10.1137/1.9781611972801.49`.
6. Kuramoto, Y. (1984). *Chemical Oscillations, Waves, and Turbulence*. Springer. DOI: `10.1007/978-3-642-69689-3`.
7. Maslov, S., & Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science*, 296(5569), 910–913. DOI: `10.1126/science.1065103`.
8. Pedigo, B. D. et al. (2023). Generative network modeling reveals quantitative definitions of bilateral symmetry exhibited by a whole insect brain connectome. *eLife*, 12, e83739. DOI: `10.7554/eLife.83739`.
9. Tishby, N., Pereira, F. C., & Bialek, W. (2000). The information bottleneck method. arXiv:`physics/0004057`.
10. Winding, M. et al. (2023). The connectome of an insect brain. *Science*, 379(6636), eadd9330. DOI: `10.1126/science.add9330`.
11. Zhang, X., He, Y., Brugnone, N., Perlmutter, M., & Hirn, M. (2021). MagNet: A neural network for directed graphs. *NeurIPS 34*, 27003–27015, arXiv:`2102.11391`.
