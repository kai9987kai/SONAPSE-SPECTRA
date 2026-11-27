"""Unified Neuronal Signal Protocol, Quantization, Refractory/Delay Scheduling & Wire Accounting.

Strictly classical mathematical formulations:
- Phase-coded signals z = A * exp(i * phi) and real-isomorphic pairs [A*cos(phi), A*sin(phi)]
  are classical dynamical oscillator encodings — NEVER physical quantum computation.
- Optional wave-equation carriers ('CLASSICAL_WAVE_SIM') are classical discrete second-order
  damped graph wave simulations benchmarked directly against ordinary vector/rate baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ChannelType(str, Enum):
    SCALAR_SPIKE_RATE = "SCALAR_SPIKE_RATE"
    VECTOR_MULTICHANNEL = "VECTOR_MULTICHANNEL"
    PHASE_OSCILLATOR = "PHASE_OSCILLATOR"
    FREQUENCY_CODED = "FREQUENCY_CODED"
    TEMPORAL_PATTERN = "TEMPORAL_PATTERN"
    GRAPH_SPECTRAL_MODE = "GRAPH_SPECTRAL_MODE"
    HYBRID_MULTIPLEX = "HYBRID_MULTIPLEX"
    CLASSICAL_WAVE_SIM = "CLASSICAL_WAVE_SIM"


class SignSemantics(str, Enum):
    UNSIGNED_NONNEG = "UNSIGNED_NONNEG"
    EXCITATORY_PLUS = "EXCITATORY_PLUS"
    INHIBITORY_MINUS = "INHIBITORY_MINUS"
    SIGNED_BIPOLAR = "SIGNED_BIPOLAR"


VALID_PRECISION_BITS = (2, 4, 8, 16, 32)
AMPLITUDE_HARD_LIMIT = 100.0
ENERGY_PER_BIT_PJ: Dict[ChannelType, float] = {
    ChannelType.SCALAR_SPIKE_RATE: 0.50,
    ChannelType.VECTOR_MULTICHANNEL: 0.65,
    ChannelType.PHASE_OSCILLATOR: 0.60,
    ChannelType.FREQUENCY_CODED: 0.65,
    ChannelType.TEMPORAL_PATTERN: 0.55,
    ChannelType.GRAPH_SPECTRAL_MODE: 0.70,
    ChannelType.HYBRID_MULTIPLEX: 0.75,
    ChannelType.CLASSICAL_WAVE_SIM: 0.80,
}


class SignalProtocolError(ValueError):
    """Raised when a packet violates numerical, sign, or schema invariants."""


@dataclass(frozen=True)
class ProvenanceRecord:
    """Immutable semantic & structural provenance attached to every signal packet."""
    origin_graft_id: str
    edge_kind: str = "anatomical"  # 'anatomical' or 'experimental_overlay' or 'inter_graft_bridge'
    adapter_chain: Tuple[str, ...] = ()
    hop_count: int = 0
    clock_domain: str = "sync_main"
    conversion_distortion_bound: float = 0.0

    def __post_init__(self) -> None:
        if not self.origin_graft_id or not isinstance(self.origin_graft_id, str):
            raise SignalProtocolError("origin_graft_id must be a non-empty string")
        if self.edge_kind not in ("anatomical", "experimental_overlay", "inter_graft_bridge"):
            raise SignalProtocolError(f"Invalid edge_kind: {self.edge_kind}")
        if self.hop_count < 0:
            raise SignalProtocolError("hop_count must be >= 0")
        if not math.isfinite(self.conversion_distortion_bound) or self.conversion_distortion_bound < 0.0:
            raise SignalProtocolError("conversion_distortion_bound must be finite and >= 0")

    def with_adapter(self, adapter_name: str, added_distortion: float = 0.0) -> "ProvenanceRecord":
        return ProvenanceRecord(
            origin_graft_id=self.origin_graft_id,
            edge_kind=self.edge_kind,
            adapter_chain=self.adapter_chain + (str(adapter_name),),
            hop_count=self.hop_count + 1,
            clock_domain=self.clock_domain,
            conversion_distortion_bound=float(self.conversion_distortion_bound + max(0.0, added_distortion)),
        )


def quantize_array(values: np.ndarray, bits: int, limit: float = 4.0) -> np.ndarray:
    """Uniform symmetric quantization to `bits` in {2, 4, 8, 16, 32} within [-limit, limit]."""
    if bits not in VALID_PRECISION_BITS:
        raise SignalProtocolError(f"precision_bits must be in {VALID_PRECISION_BITS}, got {bits}")
    arr = np.clip(np.asarray(values, dtype=np.float32), -limit, limit)
    if bits == 32:
        return arr
    if bits == 16:
        return arr.astype(np.float16).astype(np.float32)
    levels = (1 << bits) - 1
    half = levels / 2.0
    scaled = np.round((arr / max(limit, 1e-8)) * half)
    scaled = np.clip(scaled, -half, half)
    return (scaled / half * limit).astype(np.float32)


def complex_to_real_pairs(z: np.ndarray) -> np.ndarray:
    """Exact real isomorphism C^K -> R^(K, 2): [Re(z), Im(z)]."""
    zc = np.asarray(z, dtype=np.complex64)
    return np.stack([zc.real, zc.imag], axis=-1).astype(np.float32)


def real_pairs_to_complex(pairs: np.ndarray) -> np.ndarray:
    """Inverse isomorphism R^(..., 2) -> C^(...)."""
    arr = np.asarray(pairs, dtype=np.float32)
    if arr.shape[-1] != 2:
        raise SignalProtocolError(f"Expected trailing dimension 2 for real-complex pair, got {arr.shape}")
    return (arr[..., 0] + 1j * arr[..., 1]).astype(np.complex64)


@dataclass(frozen=True)
class SignalPacket:
    """Unified typed neuronal signal packet with full wire-bit and metabolic cost accounting."""
    source_id: int
    dest_id: int
    emission_ts: float
    delay_steps: int
    channel_type: ChannelType
    amplitude: float
    vector_payload: Tuple[float, ...] = ()
    phase_rad: Tuple[float, ...] = ()
    freq_hz: Tuple[float, ...] = ()
    uncertainty: float = 0.0
    sign_semantics: SignSemantics = SignSemantics.SIGNED_BIPOLAR
    precision_bits: int = 32
    provenance: ProvenanceRecord = field(default_factory=lambda: ProvenanceRecord("default_graft"))

    arrival_ts: float = field(init=False)
    payload_bits: int = field(init=False)
    header_bits: int = field(init=False)
    total_wire_bits: int = field(init=False)
    energy_cost_pj: float = field(init=False)
    classical_simulation_only: bool = field(init=False, default=True)
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        if int(self.source_id) < 0 or int(self.dest_id) < 0:
            raise SignalProtocolError("source_id and dest_id must be non-negative")
        if int(self.delay_steps) < 0:
            raise SignalProtocolError(f"delay_steps must be >= 0, got {self.delay_steps}")
        if not math.isfinite(self.emission_ts) or self.emission_ts < 0.0:
            raise SignalProtocolError(f"emission_ts must be finite and >= 0, got {self.emission_ts}")
        if not math.isfinite(self.amplitude) or abs(self.amplitude) > AMPLITUDE_HARD_LIMIT:
            raise SignalProtocolError(
                f"amplitude {self.amplitude} violates finite numerical bound [-{AMPLITUDE_HARD_LIMIT}, {AMPLITUDE_HARD_LIMIT}]"
            )
        if not math.isfinite(self.uncertainty) or self.uncertainty < 0.0:
            raise SignalProtocolError(f"uncertainty must be finite and >= 0, got {self.uncertainty}")
        if self.precision_bits not in VALID_PRECISION_BITS:
            raise SignalProtocolError(f"precision_bits must be in {VALID_PRECISION_BITS}")

        ctype = ChannelType(self.channel_type)
        ssem = SignSemantics(self.sign_semantics)
        object.__setattr__(self, "channel_type", ctype)
        object.__setattr__(self, "sign_semantics", ssem)

        # Enforce sign semantics strictly (Dale's Law & non-negative rate checks)
        if ssem == SignSemantics.UNSIGNED_NONNEG and self.amplitude < -1e-7:
            raise SignalProtocolError(f"UNSIGNED_NONNEG packet cannot carry negative amplitude {self.amplitude}")
        if ssem == SignSemantics.EXCITATORY_PLUS and self.amplitude < -1e-7:
            raise SignalProtocolError(f"EXCITATORY_PLUS packet cannot carry negative amplitude {self.amplitude}")
        if ssem == SignSemantics.INHIBITORY_MINUS and self.amplitude > 1e-7:
            raise SignalProtocolError(f"INHIBITORY_MINUS packet cannot carry positive amplitude {self.amplitude}")

        for tup_name in ("vector_payload", "phase_rad", "freq_hz"):
            tup = tuple(float(x) for x in getattr(self, tup_name))
            for idx, v in enumerate(tup):
                if not math.isfinite(v) or abs(v) > AMPLITUDE_HARD_LIMIT * 10.0:
                    raise SignalProtocolError(f"{tup_name}[{idx}]={v} out of finite numerical limits")
            object.__setattr__(self, tup_name, tup)

        if ssem == SignSemantics.UNSIGNED_NONNEG and any(v < -1e-7 for v in self.vector_payload):
            raise SignalProtocolError("UNSIGNED_NONNEG vector_payload contains negative entry")

        # Arrival timestamp (1 step = 1.0 time unit unless scaled externally)
        object.__setattr__(self, "arrival_ts", float(self.emission_ts + float(self.delay_steps)))

        # Effective scalar elements transmitted on wire
        n_scalars = 1 + len(self.vector_payload) + len(self.phase_rad) + len(self.freq_hz)
        p_bits = int(n_scalars * self.precision_bits)
        # Compact binary header: src(16b)+dst(16b)+delay(8b)+chan(4b)+sign(2b)+prec(3b)+uncert(8b)+hop(7b) = 64 bits
        h_bits = 64 + 8 * len(self.provenance.adapter_chain)
        tot_bits = p_bits + h_bits
        e_pj = float(p_bits * ENERGY_PER_BIT_PJ[ctype] + h_bits * 0.20)

        object.__setattr__(self, "payload_bits", p_bits)
        object.__setattr__(self, "header_bits", h_bits)
        object.__setattr__(self, "total_wire_bits", tot_bits)
        object.__setattr__(self, "energy_cost_pj", round(e_pj, 4))
        object.__setattr__(self, "classical_simulation_only", True)

        # Deterministic SHA-256 packet integrity digest
        h = hashlib.sha256()
        h.update(struct.pack(">IIfIf", int(self.source_id), int(self.dest_id), float(self.emission_ts), int(self.delay_steps), float(self.amplitude)))
        h.update(ctype.value.encode("utf-8") + b"|" + ssem.value.encode("utf-8"))
        for arr_tup in (self.vector_payload, self.phase_rad, self.freq_hz):
            if arr_tup:
                h.update(struct.pack(f">{len(arr_tup)}f", *arr_tup))
        object.__setattr__(self, "checksum", h.hexdigest()[:16])

    def as_complex_phasor(self) -> np.ndarray:
        """Return classical complex representation z_k = A_k * exp(i * phi_k)."""
        if not self.phase_rad:
            mag = np.asarray(self.vector_payload if self.vector_payload else (self.amplitude,), dtype=np.float32)
            return mag.astype(np.complex64)
        k = len(self.phase_rad)
        if self.vector_payload and len(self.vector_payload) >= k:
            mags = np.asarray(self.vector_payload[:k], dtype=np.float32)
        else:
            mags = np.full(k, abs(self.amplitude), dtype=np.float32)
        phases = np.asarray(self.phase_rad, dtype=np.float32)
        sign_factor = -1.0 if self.amplitude < 0 and not self.vector_payload else 1.0
        return (sign_factor * mags * np.exp(1j * phases)).astype(np.complex64)

    def normalize_l2(self, target_norm: float = 1.0) -> "SignalPacket":
        """Return an immutable L2-normalized packet preserving phase, sign semantics, and provenance."""
        if self.vector_payload:
            vec = np.asarray(self.vector_payload, dtype=np.float32)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                vec = (vec / nrm) * float(target_norm)
            new_amp = float(np.sign(self.amplitude) * min(abs(self.amplitude), target_norm)) if self.amplitude != 0 else 0.0
            return SignalPacket(
                source_id=self.source_id,
                dest_id=self.dest_id,
                emission_ts=self.emission_ts,
                delay_steps=self.delay_steps,
                channel_type=self.channel_type,
                amplitude=new_amp,
                vector_payload=tuple(float(x) for x in vec),
                phase_rad=self.phase_rad,
                freq_hz=self.freq_hz,
                uncertainty=self.uncertainty,
                sign_semantics=self.sign_semantics,
                precision_bits=self.precision_bits,
                provenance=self.provenance,
            )
        new_amp = float(np.sign(self.amplitude) * target_norm) if abs(self.amplitude) > 1e-8 else 0.0
        return SignalPacket(
            source_id=self.source_id,
            dest_id=self.dest_id,
            emission_ts=self.emission_ts,
            delay_steps=self.delay_steps,
            channel_type=self.channel_type,
            amplitude=new_amp,
            vector_payload=(),
            phase_rad=self.phase_rad,
            freq_hz=self.freq_hz,
            uncertainty=self.uncertainty,
            sign_semantics=self.sign_semantics,
            precision_bits=self.precision_bits,
            provenance=self.provenance,
        )


class PacketScheduler:
    """Event-driven conduction-delay queue with refractory periods, bandwidth caps, noise & clock skew."""

    def __init__(
        self,
        num_nodes: int,
        max_delay_steps: int = 16,
        refractory_steps: int = 1,
        wire_budget_bits_per_step: int = 4096,
        saturation_limit: float = 4.0,
        noise_std: float = 0.0,
        clock_skew_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.num_nodes = max(1, int(num_nodes))
        self.max_delay_steps = max(1, int(max_delay_steps))
        self.refractory_steps = max(0, int(refractory_steps))
        self.wire_budget_bits_per_step = max(8, int(wire_budget_bits_per_step))
        self.saturation_limit = float(saturation_limit)
        self.noise_std = float(noise_std)
        self.clock_skew_std = float(clock_skew_std)
        self.rng = np.random.default_rng(seed)

        self.current_step: int = 0
        self._last_spike_step = np.full(self.num_nodes, -999999, dtype=np.int32)
        self._clock_rates = 1.0 + self.rng.normal(0.0, self.clock_skew_std, size=self.num_nodes).clip(-0.25, 0.25)
        self._queue: Dict[int, List[SignalPacket]] = {}

        # Accounting ledger
        self.total_emitted_packets: int = 0
        self.total_refractory_blocked: int = 0
        self.total_bandwidth_dropped: int = 0
        self.total_payload_bits: int = 0
        self.total_header_bits: int = 0
        self.total_energy_pj: float = 0.0

    def reset(self) -> None:
        self.current_step = 0
        self._last_spike_step.fill(-999999)
        self._queue.clear()
        self.total_emitted_packets = 0
        self.total_refractory_blocked = 0
        self.total_bandwidth_dropped = 0
        self.total_payload_bits = 0
        self.total_header_bits = 0
        self.total_energy_pj = 0.0

    def enqueue(self, packets: Sequence[SignalPacket]) -> Dict[str, int]:
        """Schedule outgoing packets subject to refractory period, quantization, noise, and wire cap."""
        used_bits = 0
        accepted = 0
        refractory_blocked = 0
        bw_dropped = 0

        # Prioritize lower-uncertainty / higher-amplitude packets when wire budget is tight
        ordered = sorted(packets, key=lambda p: abs(p.amplitude) / (1.0 + p.uncertainty), reverse=True)

        for pkt in ordered:
            src = min(max(0, pkt.source_id), self.num_nodes - 1)
            if self.refractory_steps > 0 and (self.current_step - int(self._last_spike_step[src])) < self.refractory_steps:
                refractory_blocked += 1
                self.total_refractory_blocked += 1
                continue

            if used_bits + pkt.payload_bits > self.wire_budget_bits_per_step:
                bw_dropped += 1
                self.total_bandwidth_dropped += 1
                continue

            # Apply asynchronous clock skew to effective delay & channel quantization/noise
            skewed_delay = int(round(pkt.delay_steps * float(self._clock_rates[src])))
            eff_delay = min(max(0, skewed_delay), self.max_delay_steps)

            q_amp = float(quantize_array(np.array([pkt.amplitude], dtype=np.float32), pkt.precision_bits, self.saturation_limit)[0])
            q_vec = quantize_array(np.array(pkt.vector_payload, dtype=np.float32), pkt.precision_bits, self.saturation_limit) if pkt.vector_payload else np.empty(0, dtype=np.float32)
            q_phase = np.array(pkt.phase_rad, dtype=np.float32)

            if self.noise_std > 0.0:
                q_amp = float(np.clip(q_amp + self.rng.normal(0.0, self.noise_std), -self.saturation_limit, self.saturation_limit))
                if q_vec.size > 0:
                    q_vec = np.clip(q_vec + self.rng.normal(0.0, self.noise_std, size=q_vec.shape), -self.saturation_limit, self.saturation_limit).astype(np.float32)
                if q_phase.size > 0:
                    q_phase = ((q_phase + self.rng.normal(0.0, self.noise_std, size=q_phase.shape) + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)

            # Preserve strict sign semantics after noise injection
            if pkt.sign_semantics in (SignSemantics.UNSIGNED_NONNEG, SignSemantics.EXCITATORY_PLUS):
                q_amp = max(0.0, q_amp)
                if pkt.sign_semantics == SignSemantics.UNSIGNED_NONNEG and q_vec.size > 0:
                    q_vec = np.maximum(0.0, q_vec)
            elif pkt.sign_semantics == SignSemantics.INHIBITORY_MINUS:
                q_amp = min(0.0, q_amp)

            scheduled_pkt = SignalPacket(
                source_id=pkt.source_id,
                dest_id=pkt.dest_id,
                emission_ts=float(self.current_step),
                delay_steps=eff_delay,
                channel_type=pkt.channel_type,
                amplitude=q_amp,
                vector_payload=tuple(float(x) for x in q_vec),
                phase_rad=tuple(float(x) for x in q_phase),
                freq_hz=pkt.freq_hz,
                uncertainty=float(pkt.uncertainty + self.noise_std * 0.5),
                sign_semantics=pkt.sign_semantics,
                precision_bits=pkt.precision_bits,
                provenance=pkt.provenance,
            )

            deliver_step = self.current_step + eff_delay
            self._queue.setdefault(deliver_step, []).append(scheduled_pkt)
            self._last_spike_step[src] = self.current_step

            used_bits += scheduled_pkt.payload_bits
            accepted += 1
            self.total_emitted_packets += 1
            self.total_payload_bits += scheduled_pkt.payload_bits
            self.total_header_bits += scheduled_pkt.header_bits
            self.total_energy_pj += scheduled_pkt.energy_cost_pj

        return {
            "accepted": accepted,
            "refractory_blocked": refractory_blocked,
            "bandwidth_dropped": bw_dropped,
            "payload_bits": used_bits,
        }

    def pop_arriving(self) -> List[SignalPacket]:
        """Deliver all packets scheduled for `current_step` and advance clock by 1 step."""
        arriving = self._queue.pop(self.current_step, [])
        self.current_step += 1
        return arriving

    def accounting_summary(self) -> Dict[str, float]:
        steps = max(1, self.current_step)
        return {
            "steps": float(self.current_step),
            "emitted_packets": float(self.total_emitted_packets),
            "refractory_blocked": float(self.total_refractory_blocked),
            "bandwidth_dropped": float(self.total_bandwidth_dropped),
            "payload_bits_per_step": round(self.total_payload_bits / steps, 3),
            "total_wire_bits_per_step": round((self.total_payload_bits + self.total_header_bits) / steps, 3),
            "energy_pj_per_step": round(self.total_energy_pj / steps, 4),
        }
