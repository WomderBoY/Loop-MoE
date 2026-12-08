"""Phase 2 — Deep-Loop Cross-Architecture Evaluation (IFM Ouro R=4 & IFM Huginn R=8)."""

from .ifm_phase2 import (
    FastIFMPhase2Engine,
    LoopCodaBypassProbe,
    analyze_step_aligned_joint_wavefront_shedding,
    benchmark_live_end_to_end,
    position_fixed_gumbel_sample,
    route_parasitic,
    run_e8_part1_parasitic_fidelity,
    run_phase2_ifm,
    train_and_eval_phase2_probes,
    verify_live_losslessness,
)

__all__ = [
    "FastIFMPhase2Engine",
    "LoopCodaBypassProbe",
    "analyze_step_aligned_joint_wavefront_shedding",
    "benchmark_live_end_to_end",
    "position_fixed_gumbel_sample",
    "route_parasitic",
    "run_e8_part1_parasitic_fidelity",
    "run_phase2_ifm",
    "train_and_eval_phase2_probes",
    "verify_live_losslessness",
]
