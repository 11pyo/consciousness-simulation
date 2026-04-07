"""
Experimental configuration and parameter definitions (v2 — revised).

Key changes:
1. Removed ego depletion parameters -> resource-rational cost model
2. Added overthinking experiment parameters
3. Symmetric integration (no structural S1 bias)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class AgentConfig:
    """Agent parameters calibrated from cognitive psychology literature.

    System 1: Kahneman (2011), Tversky & Kahneman (1992)
    System 2: Stanovich & West (2000), Evans & Stanovich (2013)
    Integration: Resource-rational (Lieder & Griffiths, 2020)
    """
    # System 1 (Unconscious/Intuitive)
    emotion_weight: float = 0.6
    habit_strength: float = 0.5
    bias_level: float = 0.3
    loss_aversion: float = 2.25        # Tversky & Kahneman (1992)
    anchoring_strength: float = 0.4

    # System 2 (Conscious/Analytical)
    rationality: float = 0.7
    deliberation_depth: float = 3

    # Resource-rational cost model (replaces ego depletion)
    s2_base_cost: float = 0.15         # Base cost of engaging System 2
    s2_cost_scaling: float = 0.2       # How much cumulative usage raises cost

    # Integration Layer (SYMMETRIC - no structural bias)
    conflict_threshold: float = 0.3


@dataclass
class EnvironmentCondition:
    time_pressure: float = 0.5
    emotional_intensity: float = 0.5
    novelty: float = 0.5
    cognitive_load: float = 0.5
    stakes: float = 0.5


@dataclass
class ExperimentConfig:
    n_agents: int = 1000
    n_rounds_per_scenario: int = 500
    n_repetitions: int = 50
    condition_levels: List[float] = field(default_factory=lambda: [0.2, 0.5, 0.8])
    random_seed: int = 42
    scenarios: List[str] = field(
        default_factory=lambda: ["economic", "social", "survival"]
    )

    agent_param_distributions: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "emotion_weight": (0.6, 0.15),
            "habit_strength": (0.5, 0.15),
            "bias_level": (0.3, 0.10),
            "rationality": (0.7, 0.15),
            "s2_base_cost": (0.15, 0.05),
            "s2_cost_scaling": (0.2, 0.05),
        }
    )


# Key conditions for focused experiments
KEY_CONDITIONS = [
    # Baseline (perfectly neutral)
    EnvironmentCondition(0.5, 0.5, 0.5, 0.5, 0.5),
    # S1-favoring predictions
    EnvironmentCondition(0.8, 0.8, 0.2, 0.8, 0.2),
    EnvironmentCondition(0.8, 0.5, 0.2, 0.5, 0.5),
    EnvironmentCondition(0.5, 0.8, 0.2, 0.8, 0.5),
    # S2-favoring predictions
    EnvironmentCondition(0.2, 0.2, 0.8, 0.2, 0.8),
    EnvironmentCondition(0.2, 0.5, 0.8, 0.2, 0.5),
    EnvironmentCondition(0.5, 0.2, 0.5, 0.2, 0.8),
    # CRITICAL: Interaction conditions (theory gives no clear prediction)
    EnvironmentCondition(0.8, 0.2, 0.8, 0.5, 0.8),   # high pressure + novel + high stakes
    EnvironmentCondition(0.2, 0.8, 0.2, 0.8, 0.2),   # low pressure + high emotion + familiar + high load
    EnvironmentCondition(0.8, 0.8, 0.8, 0.2, 0.8),   # everything high except load
    EnvironmentCondition(0.2, 0.2, 0.2, 0.8, 0.2),   # everything low except load
    # Extremes
    EnvironmentCondition(0.2, 0.2, 0.2, 0.2, 0.2),
    EnvironmentCondition(0.8, 0.8, 0.8, 0.8, 0.8),
]


def generate_full_conditions(levels=(0.2, 0.5, 0.8)):
    conditions = []
    for tp in levels:
        for ei in levels:
            for nv in levels:
                for cl in levels:
                    for st in levels:
                        conditions.append(EnvironmentCondition(tp, ei, nv, cl, st))
    return conditions
