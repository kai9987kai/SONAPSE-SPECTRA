"""Unit, numerical-limit, scheduling, cross-graft conservation, and upstream regression tests."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from sonapse_spectra.adapters.cross_graft import (
    CrossGraftAdapterRegistry,
    apply_zero_gain_residual_bridge,
    from_aether_wire_snapshot,
    to_aether_wire_snapshot,
)
from sonapse_spectra.protocol.packet import (
    ChannelType,
    PacketScheduler,
    ProvenanceRecord,
    SignSemantics,
    SignalPacket,
    SignalProtocolError,
    complex_to_real_pairs,
    quantize_array,
    real_pairs_to_complex,
)


def test_signal_packet_validation_and_numerical_limits():
    pkt = SignalPacket(
        source_id=1,
        dest_id=4,
        emission_ts=2.0,
        delay_steps=3,
        channel_type=ChannelType.PHASE_OSCILLATOR,
        amplitude=1.25,
        vector_payload=(0.8, 0.9),
        phase_rad=(0.5, -0.5),
        uncertainty=0.05,
        sign_semantics=SignSemantics.EXCITATORY_PLUS,
        precision_bits=16,
        provenance=ProvenanceRecord("graft_alpha"),
    )
    assert pkt.arrival_ts == 5.0
    assert pkt.payload_bits == (1 + 2 + 2) * 16
    assert pkt.header_bits == 64
    assert pkt.classical_simulation_only is True

    # Reject NaN, Inf, out-of-range amplitudes, and Dale's Law sign violations
    with pytest.raises(SignalProtocolError):
        SignalPacket(0, 1, 0.0, 0, ChannelType.SCALAR_SPIKE_RATE, float("nan"))
    with pytest.raises(SignalProtocolError):
        SignalPacket(0, 1, 0.0, 0, ChannelType.SCALAR_SPIKE_RATE, float("inf"))
    with pytest.raises(SignalProtocolError):
        SignalPacket(0, 1, 0.0, 0, ChannelType.SCALAR_SPIKE_RATE, 500.0)
    with pytest.raises(SignalProtocolError):
        SignalPacket(0, 1, 0.0, 0, ChannelType.SCALAR_SPIKE_RATE, -0.4, sign_semantics=SignSemantics.EXCITATORY_PLUS)
    with pytest.raises(SignalProtocolError):
        SignalPacket(0, 1, 0.0, 0, ChannelType.SCALAR_SPIKE_RATE, 0.4, sign_semantics=SignSemantics.INHIBITORY_MINUS)


def test_complex_real_isomorphism_and_quantization():
    z = np.array([1.2 * np.exp(1j * 0.7), 0.5 * np.exp(-1j * 1.4)], dtype=np.complex64)
    pairs = complex_to_real_pairs(z)
    assert pairs.shape == (2, 2)
    z_rec = real_pairs_to_complex(pairs)
    assert np.allclose(z, z_rec, atol=1e-6)

    vals = np.linspace(-5.0, 5.0, 21, dtype=np.float32)
    for bits in (2, 4, 8, 16, 32):
        q = quantize_array(vals, bits=bits, limit=4.0)
        assert np.all(np.isfinite(q))
        assert float(np.max(np.abs(q))) <= 4.0 + 1e-5


def test_scheduler_delays_refractory_and_bandwidth_budget():
    sched = PacketScheduler(
        num_nodes=8,
        max_delay_steps=8,
        refractory_steps=2,
        wire_budget_bits_per_step=64,
        noise_std=0.01,
        clock_skew_std=0.0,
        seed=11,
    )
    p1 = SignalPacket(0, 1, 0.0, delay_steps=2, channel_type=ChannelType.SCALAR_SPIKE_RATE, amplitude=1.5, precision_bits=16)
    p2_same_src = SignalPacket(0, 2, 0.0, delay_steps=1, channel_type=ChannelType.SCALAR_SPIKE_RATE, amplitude=0.8, precision_bits=16)
    p3_over_bw = SignalPacket(3, 4, 0.0, delay_steps=1, channel_type=ChannelType.VECTOR_MULTICHANNEL, amplitude=0.5, vector_payload=(0.2, 0.3, 0.4), precision_bits=32)

    stats = sched.enqueue([p1, p2_same_src, p3_over_bw])
    assert stats["accepted"] == 1
    assert stats["refractory_blocked"] == 1
    assert stats["bandwidth_dropped"] == 1

    assert len(sched.pop_arriving()) == 0  # step 0
    assert len(sched.pop_arriving()) == 0  # step 1
    arrived = sched.pop_arriving()         # step 2
    assert len(arrived) == 1
    assert arrived[0].dest_id == 1


def test_cross_graft_adapters_prevent_silent_loss_and_preserve_sign():
    reg = CrossGraftAdapterRegistry(canonical_dim=8)
    src = SignalPacket(
        source_id=2,
        dest_id=5,
        emission_ts=1.0,
        delay_steps=2,
        channel_type=ChannelType.PHASE_OSCILLATOR,
        amplitude=-1.1,
        vector_payload=(0.8, 0.6),
        phase_rad=(0.4, -0.9),
        sign_semantics=SignSemantics.INHIBITORY_MINUS,
        precision_bits=16,
        provenance=ProvenanceRecord("donor_a"),
    )
    for target_type in ChannelType:
        if target_type == ChannelType.PHASE_OSCILLATOR:
            continue
        conv = reg.convert(src, target_type, target_graft_id="recipient_b")
        assert conv.channel_type == target_type
        assert conv.sign_semantics == SignSemantics.INHIBITORY_MINUS
        assert conv.amplitude < 0.0  # Dale's Law inhibitory sign strictly preserved!
        assert conv.delay_steps == src.delay_steps
        assert len(conv.provenance.adapter_chain) == 1
        assert conv.provenance.origin_graft_id == "donor_a"


def test_upstream_aether_wire_and_neurowave_zero_gain_regression():
    pkt = SignalPacket(
        source_id=3,
        dest_id=7,
        emission_ts=4.0,
        delay_steps=0,
        channel_type=ChannelType.PHASE_OSCILLATOR,
        amplitude=1.0,
        vector_payload=(0.75, 0.5, 0.25, 0.9),
        phase_rad=(0.2, -0.4, 1.1, -1.2),
        precision_bits=32,
    )
    snap = to_aether_wire_snapshot(pkt, mode_count=2)
    assert snap.payload.shape == (2, 2, 2)
    assert not snap.payload.flags.writeable
    restored = from_aether_wire_snapshot(snap)
    assert np.allclose(pkt.as_complex_phasor(), restored.as_complex_phasor(), atol=1e-5)

    # Bit-for-bit zero-gain identity regression test (Sonapse-LAB / NeuroWave-X2 contract)
    base = torch.randn(4, 16)
    aux = torch.randn(4, 16) * 10.0
    out_zero = apply_zero_gain_residual_bridge(base, aux, gamma=0.0, enabled=True)
    out_disabled = apply_zero_gain_residual_bridge(base, aux, gamma=0.5, enabled=False)
    assert torch.equal(base, out_zero)
    assert torch.equal(base, out_disabled)
