# SONAPSE-SPECTRA — Limitations, Negative Results & Threats to Validity

Scientific integrity requires giving negative findings, resource constraints, and methodological limitations equal prominence with positive results.

---

## 1. Summary of Negative & Null Findings

1. **Higher Signal Dimensionality & Mixer Complexity Did Not Automatically Improve Accuracy (`H1` Falsified under `4`-bit Quantization):**
   - Under `R1_matched_bandwidth` (`128`-bit wire budget), forcing `4`-bit STE quantization onto the 4-stream `C5_adaptive_mixer` (`0.2979 ± 0.0101` MSE) degraded accuracy relative to `8`-bit `C3_phase_spectral` (`0.2742 ± 0.0113` MSE) and `gated_mixture` (`0.2751 ± 0.0117` MSE). Adding cross-channel attention parameters increases optimization stiffness under coarse quantization and short epoch budgets.
2. **Whole-Brain Biological Topology (`N=3,013`) Underperformed Compact `GRU`/`MPNN` on Generic Low-Dimensional Sensorimotor Readout (`T2`, `H2`, `H3`):**
   - While executing the verified 3,013-neuron, 111,243-edge larval *Drosophila* connectome succeeded in `< 2.2 MB` working heap, its 12-epoch test MSE (`0.2660`–`0.2685`) lagged behind a parameter-matched 64-unit `GRU` (`0.2180`) and 32-node `MPNN` (`0.2294`), and the Maslov-Sneppen degree-preserving rewired null (`0.26632`) slightly edged out the authentic EM graph (`0.26641`, $\Delta = -9.1 \times 10^{-5}$). Freezing 111,243 sparse biological weights without cell-type-specific neuromodulatory curriculum or evolutionary pre-adaptation creates a severe credit-assignment bottleneck.
3. **Multiplicative Dale's Law + CTC Provenance Adapter Gradient Damping:**
   - In `T1`, enforcing `softplus(W) * dale_signs` multiplied by `sigmoid(uncertainty) * CTC_coherence` (`[0,1]^2` shrinkage) caused slower 15-epoch convergence (`0.2979` MSE) than an unconstrained linear concatenation baseline (`0.1957` MSE) when inter-graft lag was constant. Biological sign and coherence constraints trade raw unconstrained linear regression speed for sign preservation and out-of-phase rejection.
4. **No Advantage of Magnetic Laplacians on Undirected Geometric Meshes (`T5B`, `H7b`):**
   - On symmetric 3D manifold meshes ($W_{ij} = W_{ji} > 0$), magnetic directional phase $\Theta^{(q)}_{ij} \equiv 0$ and sign polarity is uniformly positive, so `L_mag` collapses algebraically to `L_sym` (`0.1443` RMSE), and simple `C1_scalar_only` neighborhood smoothing (`0.1409` RMSE) is slightly better regularized.
5. **Conservative Causal Rewiring Threshold (`T4`, `H6`):**
   - With `min_gain` plus bandwidth/energy penalties evaluated mid-training, pure `causal_rewire` rejected marginal single-edge additions on `T4` (`overlay_count = 0.0`, `0.2493` MSE), whereas `learned_protocol_overlay` accepted `1.2 ± 0.8` edges (`0.2492` MSE) and `random_rewire` accepted `2.0` edges (`0.2489` MSE). Single-edge greedy do-calculus screening misses synergistic multi-edge bridge motifs unless paired with multi-step fine-tuning after edge insertion.

---

## 2. Hardware, Statistical & Methodological Limitations

1. **x86_64-on-ARM64 Emulation Latency Ceiling:**
   - The host machine runs x86_64 Python 3.12 (`MSC v.1943 AMD64`) and AVX2 PyTorch CPU wheels under Windows 11 ARM64 Prism translation on an 8-core Snapdragon X Plus with `1.83 GB` free physical RAM. While SciPy sparse SpMV ran in `0.91 ms`, PyTorch backward autograd incurred ~`65 ms` per step, restricting primary runs to `12`–`15` full-batch cosine-scheduled AdamW epochs per seed across 315 runs (`843.4 s` wall-clock). Longer training horizons (`100`–`500` epochs) on native ARM64/CUDA PyTorch could narrow optimization-limited gaps (especially for `C5_adaptive_mixer` and `T2` whole-brain backpropagation).
2. **Statistical Power at $n = 5$ Independent Replicates:**
   - Although $n = 5$ independent seeds meet the preregistered target and avoid pseudoreplication, medium effect sizes ($g \approx 0.4$–$0.8$, such as `H1b` [$g = 0.59$], `H4b` [$g = 0.80$, 95% Boot CI excluding zero], and `H7a` [$g = 0.41$]) require $n \approx 15$–$30$ independent seeds to survive 10-way Holm-Bonferroni correction at $\alpha = 0.05$. Furthermore, exact two-sided Wilcoxon signed-rank tests have a mathematical floor of $p = 0.0625$ at $n = 5$.
3. **Neurotransmitter Sign Assumption in Larval *Drosophila* Table:**
   - As documented in `SYNAPSE-ATLAS` (`larva-full.json`), the Pedigo et al. (2023) / Winding et al. (2023) processed whole-brain table provides measured EM synapse counts and anatomical `simple_group` classes without per-neuron neurotransmitter immunohistochemistry; assigning `-1` polarity to local interneurons (`ln`) and `+1` to sensory/projection/Kenyon classes is an explicit modelling assumption rather than measured receptor reversal potentials.
4. **Adult FlyWire FAFB v783 Not Executed In-Memory:**
   - Full adult female *Drosophila* whole-brain simulation (`139,255` neurons, `16.8M` edges, `> 2 GB` raw download) was intentionally deferred to protect the host's `1.83 GB` free RAM budget; only the verified complete 3,013-neuron L1 larval brain connectome was executed end-to-end.
5. **Synthetic Nature of $\mathbb{R}^4$ Spatial Perception (`T3B`):**
   - `T3B` tests mathematical inference over projected/sliced $\mathbb{R}^4$ Euclidean polytopes (`8-cell`, `16-cell`, `24-cell`). It demonstrates geometric representation capacity in artificial networks and carries zero implication regarding biological sensory perception of four spatial dimensions.
