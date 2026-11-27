/* SONAPSE-SPECTRA Interactive Research Observatory — Renders 100% Real Measured Data */
(function () {
  "use strict";

  let DATA = window.SONAPSE_SPECTRA_DATA || null;
  let animRunning = true;
  let tick = 0;

  async function init() {
    if (!DATA || !DATA.primary_summary || !DATA.primary_summary.aggregates) {
      try {
        const [sResp, tResp] = await Promise.all([fetch("/api/summary"), fetch("/api/traces")]);
        if (sResp.ok && tResp.ok) {
          DATA = { primary_summary: await sResp.json(), live_traces: await tResp.json() };
        }
      } catch (_) {}
    }

    if (!DATA || !DATA.primary_summary || !DATA.primary_summary.aggregates) {
      document.getElementById("badge-runs").textContent = "Awaiting primary_summary.json";
      return;
    }

    const ps = DATA.primary_summary;
    document.getElementById("badge-runs").textContent =
      `Measured Runs: ${ps.total_seed_runs} | Peak Heap: ${ps.max_observed_heap_mb} MB`;

    populateHypothesisTable(ps.primary_hypothesis_tests || []);
    drawOscilloscope();
    drawTimeline();
    drawResultsChart();
    drawMixer();
    draw4DExplorer();

    document.getElementById("osc-arm-select").addEventListener("change", drawOscilloscope);
    document.getElementById("select-benchmark-chart").addEventListener("change", drawResultsChart);
    document.getElementById("slider-phase").addEventListener("input", drawMixer);
    document.getElementById("slider-rot4d").addEventListener("input", draw4DExplorer);
    document.getElementById("slider-slicew").addEventListener("input", draw4DExplorer);
    document.getElementById("btn-toggle-anim").addEventListener("click", function () {
      animRunning = !animRunning;
      this.textContent = animRunning ? "Pause Traffic" : "Resume Traffic";
    });

    requestAnimationFrame(loopConnectome);
  }

  function drawOscilloscope() {
    const canvas = document.getElementById("canvas-osc");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const arm = document.getElementById("osc-arm-select").value;
    const armsObj = (DATA.live_traces && DATA.live_traces.arms) || {};
    const tr = armsObj[arm] || Object.values(armsObj)[0];
    if (!tr) return;

    const w = canvas.width;
    const h = canvas.height;

    // Left half: mixed waveform + recovered vs true sources; Right half: FFT spectrum bars
    ctx.strokeStyle = "#1e293b";
    ctx.beginPath();
    ctx.moveTo(w * 0.56, 10);
    ctx.lineTo(w * 0.56, h - 10);
    ctx.stroke();

    // Mixed input waveform
    const wave = tr.mixed_input_waveform || [];
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("Mixed Graft-1 Input & Recovered Sources", 12, 18);

    if (wave.length > 1) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      wave.forEach((v, i) => {
        const px = 16 + (i / (wave.length - 1)) * (w * 0.50);
        const py = 75 - v * 22;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // Recovered vs ground truth 12-element vector
    const gt = tr.ground_truth_sources || [];
    const pr = tr.predicted_sources || [];
    if (gt.length > 0) {
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      gt.forEach((v, i) => {
        const px = 16 + (i / (gt.length - 1)) * (w * 0.50);
        const py = 185 - v * 32;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.strokeStyle = "#f59e0b";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      pr.forEach((v, i) => {
        const px = 16 + (i / (pr.length - 1)) * (w * 0.50);
        const py = 185 - v * 32;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#10b981";
      ctx.fillText("— Clean Target", 16, h - 10);
      ctx.fillStyle = "#f59e0b";
      ctx.fillText("-- Model Decoded", 135, h - 10);
    }

    // FFT Spectrum
    const fft = tr.fft_power_spectrum || [];
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Discrete FFT Magnitude Spectrum", w * 0.59, 18);
    const maxF = Math.max(1e-4, ...fft);
    const barW = Math.min(28, (w * 0.36) / Math.max(1, fft.length));
    fft.forEach((mag, idx) => {
      const bh = (mag / maxF) * (h - 65);
      const bx = w * 0.59 + idx * (barW + 6);
      const by = h - 28 - bh;
      ctx.fillStyle = "#8b5cf6";
      ctx.fillRect(bx, by, barW, bh);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`f${idx}`, bx + 3, h - 12);
    });

    const aggRec = DATA.primary_summary.aggregates[`T1::R1_matched_bandwidth::${arm}`];
    if (aggRec) {
      document.getElementById("osc-metrics").textContent =
        `R1 Test MSE: ${aggRec.test_mse_mean.toFixed(4)} ± ${aggRec.test_mse_sd.toFixed(4)} | Payload Bits/Step: ${aggRec.bits_per_step_mean.toFixed(1)} | Sync R: ${aggRec.sync_order_r_mean.toFixed(3)}`;
    }
  }

  function loopConnectome() {
    if (animRunning) {
      tick += 0.025;
      drawConnectome();
    }
    requestAnimationFrame(loopConnectome);
  }

  function drawConnectome() {
    const canvas = document.getElementById("canvas-connectome");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const armsObj = (DATA.live_traces && DATA.live_traces.arms) || {};
    const tr = armsObj["C5_adaptive_mixer"] || Object.values(armsObj)[0];
    if (!tr || !tr.anatomical_adjacency) return;

    const adj = tr.anatomical_adjacency;
    const n = adj.length;
    const cx = canvas.width * 0.5;
    const cy = canvas.height * 0.5;
    const rx = canvas.width * 0.36;
    const ry = canvas.height * 0.38;

    const coords = [];
    for (let i = 0; i < n; i++) {
      const ang = (2 * Math.PI * i) / n - Math.PI / 2;
      coords.push([cx + rx * Math.cos(ang), cy + ry * Math.sin(ang)]);
    }

    // Draw anatomical directed signed edges
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const w = adj[i][j];
        if (Math.abs(w) < 1e-4) continue;
        const [x1, y1] = coords[i];
        const [x2, y2] = coords[j];
        ctx.strokeStyle = w > 0 ? "rgba(16, 185, 129, 0.38)" : "rgba(244, 63, 94, 0.45)";
        ctx.lineWidth = Math.min(2.5, Math.abs(w) * 2.2);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Animated packet dot
        const frac = (tick + (i * 0.13 + j * 0.07)) % 1.0;
        const px = x1 + (x2 - x1) * frac;
        const py = y1 + (y2 - y1) * frac;
        ctx.fillStyle = w > 0 ? "#38bdf8" : "#fb7185";
        ctx.beginPath();
        ctx.arc(px, py, 2.3, 0, 2 * Math.PI);
        ctx.fill();
      }
    }

    // Draw nodes colored by measured activity
    const heat = (tr.node_activity_heatmap && tr.node_activity_heatmap[tr.node_activity_heatmap.length - 1]) || [];
    for (let i = 0; i < n; i++) {
      const [nx, ny] = coords[i];
      const act = heat[i] || 0;
      ctx.fillStyle = act >= 0 ? "#0ea5e9" : "#f43f5e";
      ctx.beginPath();
      ctx.arc(nx, ny, 7 + Math.min(5, Math.abs(act) * 8), 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "9px monospace";
      ctx.fillText(`N${i}`, nx - 7, ny + 3);
    }
  }

  function drawMixer() {
    const canvas = document.getElementById("canvas-mixer");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const dTheta = parseFloat(document.getElementById("slider-phase").value);
    const gate = 0.5 * (1.0 + Math.cos(dTheta));
    document.getElementById("phase-readout").textContent = `${dTheta.toFixed(2)} rad (g=${gate.toFixed(3)})`;

    const w = canvas.width;
    const h = canvas.height;

    // Plot CTC curve g(theta) = (1 + cos(theta))/2
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {
      const th = -Math.PI + (2 * Math.PI * i) / 100;
      const g = 0.5 * (1 + Math.cos(th));
      const px = 28 + (i / 100) * (w - 50);
      const py = h - 35 - g * (h - 70);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Marker at current dTheta
    const mx = 28 + ((dTheta + Math.PI) / (2 * Math.PI)) * (w - 50);
    const my = h - 35 - gate * (h - 70);
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(mx, my, 6, 0, 2 * Math.PI);
    ctx.fill();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("Non-negative CTC Gate (Preserves Dale's Law Sign)", 16, 18);
    ctx.fillText("-π (Destructive)", 20, h - 12);
    ctx.fillText("0 (In-Phase)", w * 0.42, h - 12);
    ctx.fillText("+π", w - 35, h - 12);
  }

  function draw4DExplorer() {
    const canvas = document.getElementById("canvas-4d");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const angle = parseFloat(document.getElementById("slider-rot4d").value);
    const sliceW0 = parseFloat(document.getElementById("slider-slicew").value);

    // Construct exact 16-vertex tesseract in R^4 & apply Clifford SO(4) rotation in (xw, zw, xy)
    const verts = [];
    for (let mask = 0; mask < 16; mask++) {
      verts.push([
        mask & 1 ? 0.8 : -0.8,
        mask & 2 ? 0.8 : -0.8,
        mask & 4 ? 0.8 : -0.8,
        mask & 8 ? 0.8 : -0.8,
      ]);
    }

    const c1 = Math.cos(angle), s1 = Math.sin(angle);
    const c2 = Math.cos(angle * 0.6), s2 = Math.sin(angle * 0.6);

    const projected = verts.map(([x, y, z, w4]) => {
      // Rotate in xw plane
      const xr = x * c1 - w4 * s1;
      let wr = x * s1 + w4 * c1;
      // Rotate in yz plane
      const yr = y * c2 - z * s2;
      const zr = y * s2 + z * c2;
      const denom = Math.max(0.8, 3.2 - wr);
      const px = canvas.width * 0.5 + (xr / denom) * 240;
      const py = canvas.height * 0.52 - (yr / denom) * 210;
      const sliceInt = Math.exp(-0.5 * Math.pow((wr - sliceW0) / 0.35, 2));
      return { px, py, wr, zr, sliceInt };
    });

    // Draw 32 tesseract edges
    for (let i = 0; i < 16; i++) {
      for (let j = i + 1; j < 16; j++) {
        const diff = i ^ j;
        if ((diff & (diff - 1)) === 0) {
          ctx.strokeStyle = "rgba(148, 163, 184, 0.42)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(projected[i].px, projected[i].py);
          ctx.lineTo(projected[j].px, projected[j].py);
          ctx.stroke();
        }
      }
    }

    // Draw vertices: size = hyperplane slice intersection, color = hidden spatial coordinate w
    projected.forEach((v) => {
      const r = 3.5 + v.sliceInt * 6.5;
      ctx.fillStyle = v.wr >= 0 ? "#38bdf8" : "#f43f5e";
      ctx.beginPath();
      ctx.arc(v.px, v.py, r, 0, 2 * Math.PI);
      ctx.fill();
      if (v.sliceInt > 0.65) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    });

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10.5px monospace";
    ctx.fillText(`Cyan: w>0 | Rose: w<0 | Gold Ring: Slice w≈${sliceW0.toFixed(2)}`, 12, canvas.height - 10);
  }

  function drawTimeline() {
    const canvas = document.getElementById("canvas-timeline");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const armsObj = (DATA.live_traces && DATA.live_traces.arms) || {};
    const tr = armsObj["C6_learned_routing"];
    if (!tr || !tr.protocol_timeline || tr.protocol_timeline.length === 0) return;

    const ptl = tr.protocol_timeline;
    const colors = ["#94a3b8", "#f59e0b", "#10b981", "#38bdf8", "#8b5cf6"];
    const names = ["Scalar", "Temporal", "Phase/Spec", "Vector", "Hybrid"];
    const w = canvas.width;
    const h = canvas.height;

    names.forEach((nm, pIdx) => {
      ctx.strokeStyle = colors[pIdx];
      ctx.lineWidth = 2;
      ctx.beginPath();
      ptl.forEach((row, i) => {
        const px = 28 + (i / Math.max(1, ptl.length - 1)) * (w - 44);
        const py = h - 32 - row.probs[pIdx] * (h - 65);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.fillStyle = colors[pIdx];
      ctx.font = "10px monospace";
      ctx.fillText(nm, 14 + pIdx * 78, 16);
    });

    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Epoch 0", 24, h - 10);
    ctx.fillText(`Epoch ${ptl.length - 1}`, w - 72, h - 10);
  }

  function drawResultsChart() {
    const canvas = document.getElementById("canvas-results");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const agg = DATA.primary_summary.aggregates;
    const mode = document.getElementById("select-benchmark-chart").value;
    let items = [];
    let yLabel = "Sealed Test MSE (Lower = Better)";

    if (mode === "T1_R1" || mode === "T1_R2") {
      const reg = mode === "T1_R1" ? "R1_matched_bandwidth" : "R2_matched_compute";
      const keys = [
        ["C1_scalar_only", "C1 Scalar"],
        ["C2_matched_vector", "C2 Vector"],
        ["C3_phase_spectral", "C3 Phase/Spec"],
        ["C4_temporal_pattern", "C4 Temporal"],
        ["C5_adaptive_mixer", "C5 Mixer"],
        ["C6_learned_routing", "C6 Routing"],
        ["C7_structural_adaptive", "C7 Struct"],
      ];
      keys.forEach(([k, lbl]) => {
        const r = agg[`T1::${reg}::${k}`];
        if (r) items.push({ label: lbl, mean: r.test_mse_mean, sd: r.test_mse_sd, sub: `${r.bits_per_step_mean.toFixed(0)}b` });
      });
    } else if (mode === "T2_BIO") {
      const keys = [
        ["C1_scalar_only", "Bio Scalar"],
        ["C2_matched_vector", "Bio Vector"],
        ["bio_undirected_laplacian", "Bio Undir L_sym"],
        ["bio_rewired_phase_spectral", "Rewired Null"],
        ["C3_phase_spectral", "Bio Mag L_mag"],
        ["C5_adaptive_mixer", "Bio Mixer"],
        ["C6_learned_routing", "Bio Routing"],
        ["ctrl_gru", "GRU Baseline"],
        ["ctrl_mpnn", "MPNN Baseline"],
      ];
      keys.forEach(([k, lbl]) => {
        const r = agg[`T2::${k}`];
        if (r) items.push({ label: lbl, mean: r.test_mse_mean, sd: r.test_mse_sd, sub: `${r.trainable_params_mean.toFixed(0)}p` });
      });
    } else if (mode === "T3B_4D") {
      const keys = [
        ["flat", "C1_scalar_only", "Flat Scalar"],
        ["flat", "C2_matched_vector", "Flat Vector"],
        ["compartmented", "C2_matched_vector", "Comp Vector"],
        ["compartmented", "C3_phase_spectral", "Comp Phase/Spec"],
        ["compartmented", "C4_temporal_pattern", "Comp Temporal"],
        ["flat", "C5_adaptive_mixer", "Flat Mixer"],
        ["compartmented", "C5_adaptive_mixer", "Comp Mixer"],
        ["compartmented", "C6_learned_routing", "Comp Routing"],
      ];
      keys.forEach(([rep, k, lbl]) => {
        const r = agg[`T3B_4d_spatial::${rep}::${k}`];
        if (r) items.push({ label: lbl, mean: r.test_mse_mean, sd: r.test_mse_sd, sub: `wMAE:${r.hidden_w_mae_mean.toFixed(2)}` });
      });
    } else if (mode === "T4_TOPO") {
      ["fixed_topology", "random_rewire", "causal_rewire", "learned_protocol_overlay"].forEach((k) => {
        const r = agg[`T4::${k}`];
        if (r) items.push({ label: k, mean: r.test_mse_mean, sd: r.test_mse_sd, sub: `+${r.overlay_count_mean.toFixed(1)} edges` });
      });
    } else if (mode === "T5_PDB") {
      yLabel = "Circular Dihedral MAE (rad, Lower = Better)";
      ["C1_scalar_only", "C2_matched_vector", "ctrl_undirected_laplacian", "C3_phase_spectral", "C5_adaptive_mixer"].forEach((k) => {
        const r = agg[`T5::${k}`];
        if (r) items.push({ label: k, mean: r.protein_test_dihedral_mae_rad_mean, sd: r.protein_test_dihedral_mae_rad_sd, sub: `mesh:${r.mesh_test_curvature_rmse_mean.toFixed(3)}` });
      });
    }

    if (items.length === 0) return;
    const w = canvas.width;
    const h = canvas.height;
    const maxV = Math.max(...items.map((d) => d.mean + d.sd)) * 1.18;
    const slotW = (w - 90) / items.length;
    const barW = Math.min(82, slotW * 0.58);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText(yLabel, 18, 18);

    items.forEach((d, idx) => {
      const bx = 60 + idx * slotW + (slotW - barW) * 0.5;
      const bh = (d.mean / maxV) * (h - 75);
      const by = h - 42 - bh;

      ctx.fillStyle = "#0ea5e9";
      ctx.fillRect(bx, by, barW, bh);

      // SD error bar
      const errH = (d.sd / maxV) * (h - 75);
      const cx = bx + barW * 0.5;
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, by - errH);
      ctx.lineTo(cx, by + errH);
      ctx.moveTo(cx - 6, by - errH);
      ctx.lineTo(cx + 6, by - errH);
      ctx.moveTo(cx - 6, by + errH);
      ctx.lineTo(cx + 6, by + errH);
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.fillText(d.mean.toFixed(4), bx + 2, by - errH - 6);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(d.label, bx - 4, h - 24);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(d.sub, bx, h - 9);
    });
  }

  function populateHypothesisTable(tests) {
    const tbody = document.querySelector("#table-hypotheses tbody");
    tbody.innerHTML = "";
    tests.forEach((t) => {
      const tr = document.createElement("tr");
      const ci = t.ci95_improvement ? `[${t.ci95_improvement[0].toFixed(4)}, ${t.ci95_improvement[1].toFixed(4)}]` : "N/A";
      const sig = t.significant_alpha_05;
      tr.innerHTML = `
        <td>${t.hypothesis_id}</td>
        <td>${t.description}</td>
        <td>${(t.arm_mean ?? 0).toFixed(4)} ± ${(t.arm_sd ?? 0).toFixed(4)}</td>
        <td>${(t.baseline_mean ?? 0).toFixed(4)} ± ${(t.baseline_sd ?? 0).toFixed(4)}</td>
        <td>${(t.mean_improvement ?? 0).toFixed(4)} ${ci}</td>
        <td>${(t.hedges_g_paired ?? 0).toFixed(2)}</td>
        <td>${(t.p_ttest ?? 1).toFixed(4)}</td>
        <td>${(t.p_holm_adjusted ?? 1).toFixed(4)}</td>
        <td class="${sig ? "sig-yes" : "sig-no"}">${sig ? "SIGNIFICANT" : "NULL RETAINED"}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  window.addEventListener("DOMContentLoaded", init);
})();
