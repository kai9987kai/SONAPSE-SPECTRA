# SONAPSE-SPECTRA — Provenance, Upstream Source Audit & Licensing

**Audit Timestamp:** `2026-11-27T06:47:00Z`  
**Isolated Project Workspace:** `c:\Users\kai99\Desktop\hj` (new standalone Git repository; zero existing repositories or trained checkpoints were modified).

---

## 1. Inspected Upstream `kai9987kai` Repositories

Per the mandatory execution contract, actual source trees, commit hashes, licences, test suites, and design documents from `https://github.com/kai9987kai` were inspected directly via read-only GitHub API/raw inspection prior to designing `SONAPSE-SPECTRA`. **No code was copied blindly or claimed imported without execution.** Instead, `SONAPSE-SPECTRA` implements a clean, standalone package (`src/sonapse_spectra/`) with explicit backward-compatibility adapters (`src/sonapse_spectra/adapters/upstream_compat.py`) tested against exact wire/interface schemas of `Sonapse-LAB`, `NeuroWave-X2`, `Supermix-Aether`, `GraftBridge`, and `SONAPSE-MORPHOGENESIS`.

| Upstream Repository | Branch | Verified `HEAD` Commit SHA | Commit Date | Licence | Inspected Modules & Artifacts |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `kai9987kai/Sonapse-LAB` | `main` | `363681de1942d3fd86bfe1d6bc4d35144b8a3a83` | `2026-11-24T20:24:58Z` | Apache-2.0 (`LICENSE`, 7,605 B) | `synapse/neurowave_x2/{packets,phase_channel,spectral_basis,protocol_selector,causal_rewiring}.py`, `synapse/aether_graft_bridge.py`, `synapse/graft_bus.py`, `synapse/cross_graft.py`, `synapse/multi_connectome_fusion.py`, `synapse/world4d.py`, `synapse/quantum_kuramoto.py`, `synapse/neural_pulses/graph_wave_solver.py`, `docs/connectome-data.md`, `docs/research/neurowave-x2-*.md`, `tests/test_antigravity_contract_regressions.py` |
| `kai9987kai/Supermix-Aether` | `main` | `d0c8411ddcdeced5fc5a60b3738ab36903d5ba7d` | `2026-11-07T20:48:26Z` | MIT (`LICENSE`) | `aether/neurowave/protocol.py`, `aether/neurowave/graph_modes.py`, `aether/neurowave/channel_simulator.py`, `aether/neurofabric/{topology,plasticity}.py`, `tests/test_{protocol,modes,conformance}.py` |
| `kai9987kai/SONAPSE-MORPHOGENESIS` | `main` | `3c1975baac0b2dc44a40d5be3e561885cb518bf2` | `2026-11-26T08:44:21Z` | Apache-2.0 (`LICENSE`, 7,605 B) | `sonapse_morphogenesis/core/{bridge,compiled_engine,compartment_engine,interchange}.py`, `sonapse_morphogenesis/foundry/graft_neurons.py`, `sonapse_morphogenesis/chimera/fusion_lab.py` |
| `kai9987kai/Graft-brain` | `main` | `0c00b3c08f8389a4073a28238c4beaf4bca39e3c` | `2026-11-03T05:43:14Z` | MIT (`LICENSE`) | `graftbrain/graft.py`, `graftbrain/connectomes.py`, `tests/test_tasks.py` |
| `kai9987kai/NEUROGRAFT` | `main` | `8c2444bc037e9c7eecd8c5177605bd0f70ca0edd` | `2026-10-29T10:17:14Z` | Custom matrix (`LICENSE_MATRIX.md`) | `neurograft/{graphs,byte_bridge,dynamics,dales_law,replay}.py` |
| `kai9987kai/SYNAPSE-ATLAS` | `main` | `8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d` | `2026-10-28T10:42:04Z` | MIT (`LICENSE` + `data/larva-LICENSE.txt`) | `data/larva-full.json`, `data/larva-LICENSE.txt`, `data/linked-larva/README-linked.md` |
| `kai9987kai/CORTEX-ECCNR` | `main` | `529d5f5b1fa8db77b5d97c4956110d0eea534508` | `2026-11-26T22:01:32Z` | Custom / CC-BY-NC-4.0 data (`src/eccnr/connectome.py`) | `scripts/acquire_flywire.py`, `src/eccnr/connectome.py`, `tests/test_eccnr.py` |
| `kai9987kai/SONAPSE-ORIGIN` | `main` | `888b4ea187e9081efc307ecf30f5a2f8d2bab829` | `2026-11-08T15:01:46Z` | MIT (`LICENSE`) | `sonapse_origin/adapters/{aether_adapter,sonapse_adapter}.py`, `sonapse_origin/experiments/exp_{d_oscillatory_communication,l_phase_amplitude_coupling}.py` |

---

## 2. Verified Gaps, Missing Features & Regressions Identified in Upstream Source

Direct source inspection revealed concrete limitations that `SONAPSE-SPECTRA` explicitly resolves:

1. **Silent Undirected & Unsigned Graph Symmetrization in Upstream Spectral Modules:**
   - In `Sonapse-LAB/synapse/neurowave_x2/spectral_basis.py` (lines 232–234), `compute_normalized_laplacian` executes `A = np.maximum(adjacency, 0.0); A = 0.5 * (A + A.T)` and calls dense `scipy.linalg.eigh(L)`.
   - In `Sonapse-LAB/synapse/aether_graft_bridge.py` (lines 589–592 & 609–612), `compute_graph_modes` symmetrizes `(raw + raw.T) * 0.5` and takes `np.abs(sym)` for degree normalization.
   - In `Supermix-Aether/aether/neurowave/graph_modes.py`, `symmetric = (scaled + scaled.T) * .5` similarly discards edge orientation and inhibitory sign.
   - **Impact:** Feedforward sensory-to-motor directionality and Dale's Law inhibitory polarity ($-1$) are silently erased during spectral carrier construction, and `scipy.linalg.eigh` requires $O(N^3)$ compute and $O(N^2)$ dense memory.
   - **`SONAPSE-SPECTRA` Resolution:** Implements sparse **Hermitian Magnetic Signed Graph Laplacians** $L^{(q,\eta)}_{\text{mag}} \in \mathbb{C}^{N \times N}$ (and exact $2N \times 2N$ real block isomorphism) plus **Chebyshev sparse polynomial filtering** $O(K |E|)$ and sparse Lanczos `eigsh` — preserving both synaptic directionality and excitatory/inhibitory sign structure without dense matrices.

2. **Scalar Current Flattening & Cross-Graft Metadata Loss in `graft_bus.py`:**
   - `Sonapse-LAB/synapse/graft_bus.py` (`NeuralGraftProtocol.compute_current`) reduces every graft channel's output immediately to a flat scalar current vector `r -> Tensor[N]`, discarding packet arrival timestamps, conduction delays, complex phase/frequency components, epistemic uncertainty, and cross-graft semantic provenance.
   - `Supermix-Aether/aether/neurowave/protocol.py` (`NeuralPacket`) omits header wire cost, conduction delay, uncertainty, refractory state, and low-bit (`2/4/8`-bit) quantization, whereas `Sonapse-LAB/synapse/neurowave_x2/packets.py` includes `metadata_bits` and `sha256` checksums but lacks explicit `delay`, `uncertainty`, `sign_semantics`, and cross-protocol conversion adapters.
   - **`SONAPSE-SPECTRA` Resolution:** Defines a unified `SignalPacket` & vectorized `PacketStream` with explicit `CrossGraftAdapterRegistry`, preventing silent loss of cross-graft currents, enforcing Dale's Law sign preservation, and tracking conversion error bounds and provenance chains.

3. **Quantum Terminology Hazard in `quantum_kuramoto.py`:**
   - `Sonapse-LAB/synapse/quantum_kuramoto.py` names its classical $\cos^2((\theta_i - \psi)/2)$ Kuramoto phase-coherence gate `QuantumKuramotoEngine`.
   - **`SONAPSE-SPECTRA` Resolution:** Strictly labels all complex-valued phase oscillators, magnetic Laplacians, and damped graph wave solvers (`GraphWaveSolver`) as **classical mathematical simulations**, compares them head-to-head against matched real-valued classical equivalents, and never claims physical quantum computation or quantum advantage.

4. **Point-Particle Direct-Coordinate Observation in `world4d.py`:**
   - `Sonapse-LAB/synapse/world4d.py` implements a 4D point-particle wall bypass (`world4d_tesseract_bypass`) using padded 155D coordinate vectors rather than true $SO(4)$ rigid-body polytopes, occlusion, and lower-dimensional 3D slicing / perspective projections.
   - **`SONAPSE-SPECTRA` Resolution:** Implements both **Sense A (3D + Time)** with occlusion & asynchronous multimodal temporal ordering and **Sense B ($\mathbb{R}^4$ Four Spatial Coordinates)** with deterministic 4D polytopes (8-cell tesseract, 16-cell orthoplex, 24-cell), $SO(4)$ Givens-plane single & Clifford double rotations, 4D occlusion, and equivalent lower-dimensional 3D slice/projection observations across all compared models.

---

## 3. External Datasets & Cryptographic Verification

All external datasets are **opt-in, cached locally under `data/external/` (gitignored for large raw files), and verified via SHA-256** in [provenance_manifest.json](file:///c:/Users/kai99/Desktop/hj/data/external/provenance_manifest.json). Core synthetic benchmarks require **zero network access**.

### 3.1 Biological Connectome Arm (`larva-pedigo-elife-v5` / Winding et al. 2023)
- **Dataset:** Complete research-processed *Drosophila melanogaster* L1 larval brain connectome (`3,013` neurons, `111,243` directed weighted edges, `353,859` summed synapses).
- **Primary Sources:**
  1. Winding, M., Pedigo, B. D., Barnes, C. L., Patsolic, H. G., Park, Y., Kazimiers, T., Fushiki, A., Andrade, I. V., Khandelwal, A., Valdes-Aleman, J., Li, F., Randel, N., Barsotti, E., Correia, A., Fetter, R. D., Hartenstein, V., Priebe, C. E., Vogelstein, J. T., Cardona, A., & Zlatic, M. (2023). *The connectome of an insect brain*. **Science**, 379(6636), eadd9330. DOI: `10.1126/science.add9330` (CC-BY-4.0).
  2. Pedigo, B. D., Powell, M., Bridgeford, E. W., Winding, M., Priebe, C. E., & Vogelstein, J. T. (2023). *Generative network modeling reveals quantitative definitions of bilateral symmetry exhibited by a whole insect brain connectome*. **eLife**, 12, e83739. DOI: `10.7554/eLife.83739` (MIT licence for processed tables in `neurodata/bilateral-connectome` commit `4482b9022f27d361011c9c7442e32ca51d607d08`).
- **Cached Files & SHA-256:**
  - `larva-full.json` (`3,196,472` bytes): `99757188cd2a85c34e9175ec5de6db66173cc8a147ef5fe1067d38eb02126c3d`
  - `larva-LICENSE.txt` (`1,120` bytes): `eafa6585c8e7a3f99fc62ce108d069ecf422c769a78fb980009505bafd14ddb9`
- **Adult FlyWire Note:** `CORTEX-ECCNR` (`529d5f5b1fa8db77b5d97c4956110d0eea534508`) documents FlyWire FAFB v783 (`139,255` neurons, `16,847,997` edges, Dorkenwald et al., 2024, *Nature*, DOI: `10.1038/s41586-024-07558-y`, CC-BY-NC-4.0), requiring $\ge 2.0\text{ GB}$ raw download and multi-hundred-MB working arrays. Because our host machine currently has `1.83 GB` free physical RAM, executing the verified **full 3,013-neuron larval insect brain connectome** (`880.86 KB` sparse CSR) provides an authentic whole-brain EM connectome within safe memory bounds without downsampling or proxy substitution.

### 3.2 Real Non-Toy Modality Arm (Experimental 3D Protein Structures from RCSB PDB)
- **Dataset:** 12 experimentally determined high-resolution protein structures from the Worldwide Protein Data Bank (wwPDB / RCSB PDB): `1CRN`, `1UBQ`, `1L2Y`, `1VII`, `5PTI`, `1SHG`, `1PGA`, `1ENH`, `2CI2`, `1CSP`, `1TEN`, `1A2P` (split into 8 training, 2 validation, and 2 sealed held-out test proteins `1TEN` and `1A2P`).
- **Licence:** **CC0 1.0 Universal Public Domain Dedication** (wwPDB Charter; Berman et al., 2000, *Nucleic Acids Research*, 28(1), 235–242, DOI: `10.1093/nar/28.1.235`).
- **Verification:** Exact byte sizes and SHA-256 digests recorded in `data/external/provenance_manifest.json`. Offline deterministic backbone fixture (`data/fixtures/protein_offline_fixture.json`) is bundled for `--offline` smoke testing.

---

## 4. Primary Scientific Literature References

1. **Communication Through Coherence (CTC):** Fries, P. (2015). *Rhythms for Cognition: Communication through Coherence*. **Neuron**, 88(1), 220–235. DOI: `10.1016/j.neuron.2015.09.034`.
2. **Kuramoto Coupled Oscillators:** Kuramoto, Y. (1984). *Chemical Oscillations, Waves, and Turbulence*. Springer Berlin Heidelberg. DOI: `10.1007/978-3-642-69689-3`.
3. **Chebyshev Sparse Spectral Graph Filtering:** Defferrard, M., Bresson, X., & Vandergheynst, P. (2016). *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering*. **Advances in Neural Information Processing Systems (NeurIPS)**, 29, arXiv:`1606.09375`.
4. **Magnetic Laplacian for Directed Graphs (MagNet):** Zhang, X., He, Y., Brugnone, N., Perlmutter, M., & Hirn, M. (2021). *MagNet: A Neural Network for Directed Graphs*. **Advances in Neural Information Processing Systems (NeurIPS)**, 34, 27003–27015, arXiv:`2102.11391`.
5. **Signed & Directed Spectral Clustering / Magnetic Eigenmaps:** Fanuel, M., Alaíz, C. M., & Suykens, J. A. K. (2018). *Magnetic Eigenmaps for the Visualization of Directed Networks*. **Applied and Computational Harmonic Analysis**, 44(1), 139–153. DOI: `10.1016/j.acha.2016.03.005`; Kunegis, J. et al. (2010). *Spectral Analysis of Signed Graphs for Clustering, Prediction and Visualization*. **SDM 2010**, DOI: `10.1137/1.9781611972801.49`.
6. **Degree-Preserving Directed Graph Rewiring:** Maslov, S., & Sneppen, K. (2002). *Specificity and Stability in Topology of Protein Networks*. **Science**, 296(5569), 910–913. DOI: `10.1126/science.1065103`.
7. **Larval *Drosophila* Whole-Brain Connectome:** Winding, M. et al. (2023). *The connectome of an insect brain*. **Science**, 379(6636), eadd9330. DOI: `10.1126/science.add9330`.
8. **Information Bottleneck Principle:** Tishby, N., Pereira, F. C., & Bialek, W. (2000). *The information bottleneck method*. arXiv:`physics/0004057`.
