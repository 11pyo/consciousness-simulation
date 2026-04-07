"""
Dual-Process Agent Model (v2 — revised)

Key revisions from v1:
1. CIRCULAR LOGIC FIX: Integration layer uses symmetric condition weights
   so neither system has structural advantage. Dominance emerges from
   agent-environment interaction, not from baked-in coefficients.
2. EGO DEPLETION REMOVED: Replaced with resource-rational framework
   (Lieder & Griffiths, 2020) — System 2 engagement is a cost-benefit
   decision, not a depleting fuel tank.
3. OVERTHINKING MODE: Agents can be forced into System 2 override to
   test the overthinking paradox.

Theoretical basis:
- Kahneman (2011) "Thinking, Fast and Slow"
- Stanovich & West (2000) dual-process framework
- Lieder & Griffiths (2020) resource-rational analysis
- Gigerenzer (2008) ecological rationality of heuristics
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
from .config import AgentConfig, EnvironmentCondition


@dataclass
class DecisionOutput:
    system1_action: float
    system2_action: float
    final_action: float
    system1_confidence: float
    system2_confidence: float
    alpha: float                   # System 1 influence weight used
    conflict: float
    response_time: float
    dominant_system: int           # 1 or 2
    s2_engagement_cost: float      # Resource-rational cost of S2 use
    s2_perceived_benefit: float    # Perceived benefit of engaging S2
    forced_s2: bool = False        # Whether S2 was forced (overthinking test)


class System1:
    """Unconscious/Intuitive decision module.

    Implements fast heuristic-based decisions influenced by:
    - Emotional valence (emotion-decision integration; Lerner et al., 2015)
    - Pattern matching from experience
    - Cognitive biases (loss aversion, anchoring)

    NOT modeled as inferior — designed to be ecologically effective
    in domains matching its evolutionary calibration.
    """

    def __init__(self, config: AgentConfig, rng: np.random.Generator):
        self.emotion_weight = config.emotion_weight
        self.habit_strength = config.habit_strength
        self.bias_level = config.bias_level
        self.loss_aversion = config.loss_aversion
        self.anchoring_strength = config.anchoring_strength
        self.rng = rng
        self.experience_memory = {}
        self.emotional_state = 0.0

    def decide(self, situation: Dict, condition: EnvironmentCondition) -> Tuple[float, float]:
        options = situation.get("options", [0.5])
        gains = situation.get("gains", [0.0])
        losses = situation.get("losses", [0.0])
        emotional_valence = situation.get("emotional_valence", 0.0)
        familiarity = situation.get("familiarity", 0.5)
        anchor = situation.get("anchor", 0.5)

        self.emotional_state = (
            0.5 * self.emotional_state
            + 0.5 * emotional_valence * condition.emotional_intensity
        )

        # 1. Prospect-theoretic valuation (Tversky & Kahneman, 1992)
        subjective_values = []
        for g, l in zip(gains, losses):
            sv = g - self.loss_aversion * l
            subjective_values.append(sv)

        if len(subjective_values) > 0:
            sv_arr = np.array(subjective_values)
            sv_norm = sv_arr - sv_arr.max()
            probs = np.exp(sv_norm * 3.0)
            probs = probs / probs.sum()
            heuristic_choice = float(np.dot(probs, options))
        else:
            heuristic_choice = 0.5

        # 2. Anchoring
        anchored = (1 - self.anchoring_strength) * heuristic_choice + self.anchoring_strength * anchor

        # 3. Habit
        sit_key = self._hash_situation(situation)
        if sit_key in self.experience_memory and familiarity > 0.5:
            past_action = self.experience_memory[sit_key]
            habit_pull = self.habit_strength * familiarity
            anchored = (1 - habit_pull) * anchored + habit_pull * past_action

        # 4. Emotion modulation
        emotion_shift = self.emotion_weight * self.emotional_state * 0.2
        action = np.clip(anchored + emotion_shift, 0.0, 1.0)

        noise = self.rng.normal(0, 0.05 * (1 + self.bias_level))
        action = float(np.clip(action + noise, 0.0, 1.0))

        # MINOR #13 fix: S1 confidence can now go below 0.5
        confidence = np.clip(
            0.3 + 0.25 * familiarity + 0.25 * abs(self.emotional_state)
            + 0.1 * self.habit_strength + 0.1 * (1.0 - condition.novelty),
            0.0, 1.0
        )

        self.experience_memory[sit_key] = action
        return action, float(confidence)

    def _hash_situation(self, situation: Dict) -> int:
        key_vals = []
        for k in sorted(situation.keys()):
            v = situation[k]
            if isinstance(v, (list, np.ndarray)):
                key_vals.append((k, round(float(np.mean(v)), 1)))
            elif isinstance(v, (int, float)):
                key_vals.append((k, round(float(v), 1)))
        return hash(tuple(key_vals))


class System2:
    """Conscious/Analytical decision module.

    Resource-rational framework (Lieder & Griffiths, 2020):
    Engagement is NOT a depleting fuel tank but a cost-benefit tradeoff.
    System 2 engagement has a computational cost that is weighed against
    the perceived benefit of better decision quality.

    Key change from ego depletion model:
    - No capacity "tank" that drains
    - Instead: engagement cost increases with cognitive load and
      cumulative usage (reflecting opportunity cost, not depletion)
    - Recovery is not "refueling" but "reduced demand"
    """

    def __init__(self, config: AgentConfig, rng: np.random.Generator):
        self.rationality = config.rationality
        self.deliberation_depth = config.deliberation_depth
        self.base_cost = config.s2_base_cost
        self.cost_scaling = config.s2_cost_scaling
        self.rng = rng
        self.cumulative_usage = 0.0  # Tracks recent usage for cost scaling

    def decide(self, situation: Dict, condition: EnvironmentCondition) -> Tuple[float, float]:
        options = situation.get("options", [0.5])
        probabilities = situation.get("probabilities", [0.5] * len(options))
        gains = situation.get("gains", [0.0] * len(options))
        losses = situation.get("losses", [0.0] * len(options))
        info_completeness = situation.get("info_completeness", 0.5)

        # Effective rationality: degraded by time pressure and load
        # (not by "depletion" — by objective interference)
        effective_rationality = (
            self.rationality
            * (1 - 0.5 * condition.time_pressure)
            * (1 - 0.3 * condition.cognitive_load)
        )
        effective_rationality = max(0.1, effective_rationality)

        # Expected utility calculation
        expected_utilities = []
        for i, (opt, prob, g, l) in enumerate(zip(options, probabilities, gains, losses)):
            eu = prob * g - (1 - prob) * l
            noise = self.rng.normal(0, 0.1 * (1 - effective_rationality))
            eu += noise
            expected_utilities.append(eu)

        eu_arr = np.array(expected_utilities)

        # Forward planning
        depth_factor = min(self.deliberation_depth, 3) / 3.0
        future_adjustment = situation.get("long_term_value", np.zeros(len(options)))
        if isinstance(future_adjustment, (list, np.ndarray)):
            future_arr = np.array(future_adjustment)
            eu_arr = eu_arr + depth_factor * effective_rationality * future_arr

        # Softmax selection
        temperature = max(0.1, 1.0 - effective_rationality)
        eu_norm = eu_arr - eu_arr.max()
        probs = np.exp(eu_norm / temperature)
        probs = probs / probs.sum()
        action = float(np.clip(np.dot(probs, options), 0.0, 1.0))

        # Confidence
        if len(eu_arr) > 1:
            sorted_eu = np.sort(eu_arr)[::-1]
            clarity = sorted_eu[0] - sorted_eu[1]
        else:
            clarity = 0.5
        confidence = np.clip(
            effective_rationality * 0.4 + info_completeness * 0.3 + min(clarity, 1.0) * 0.3,
            0.0, 1.0
        )

        # Resource-rational cost tracking (opportunity cost, not depletion)
        self.cumulative_usage += 1.0

        return action, float(confidence)

    def get_engagement_cost(self, condition: EnvironmentCondition) -> float:
        """Compute the cost of engaging System 2 (resource-rational)."""
        # Cost increases with: time pressure (opportunity cost of slowness),
        # cognitive load (interference), and cumulative recent usage (fatigue signal)
        usage_factor = min(1.0, self.cumulative_usage / 100.0)  # Saturates
        cost = (
            self.base_cost
            + 0.3 * condition.time_pressure      # Time = opportunity cost
            + 0.2 * condition.cognitive_load       # Load = interference cost
            + self.cost_scaling * usage_factor     # Usage = marginal cost increase
        )
        return float(min(cost, 1.0))

    def get_perceived_benefit(self, condition: EnvironmentCondition, conflict: float) -> float:
        """Perceived benefit of engaging System 2.

        MODERATE #6 fix: removed self.rationality to eliminate self-reinforcing
        loop where rational agents always prefer S2.
        """
        benefit = (
            0.35 * condition.stakes
            + 0.35 * condition.novelty
            + 0.2 * conflict
            + 0.1 * (1 - condition.emotional_intensity)
        )
        return float(min(max(benefit, 0.0), 1.0))

    def decay_usage(self):
        """Reduce cumulative usage (represents recovery between episodes)."""
        self.cumulative_usage = max(0, self.cumulative_usage - 0.5)

    def reset(self):
        self.cumulative_usage = 0.0


class IntegrationLayer:
    """Resolves conflict between System 1 and System 2 outputs.

    CRITICAL FIX (v2): Symmetric design.
    - No structural bias toward either system
    - Alpha is determined by resource-rational cost-benefit analysis
    - Environmental conditions shift balance through their *interaction*
      with agent state, not through hardcoded asymmetric coefficients

    New formula:
        alpha = sigma(0.5 + resource_rational_shift + conflict_shift + confidence_shift)

    where resource_rational_shift = benefit_of_S2 - cost_of_S2
    (negative means S1 favored, positive means S2 favored)
    and the final alpha represents S1's weight (so we flip the sign).
    """

    def __init__(self, config: AgentConfig):
        self.conflict_threshold = config.conflict_threshold

    def integrate(
        self,
        s1_action: float, s1_confidence: float,
        s2_action: float, s2_confidence: float,
        s2_cost: float,
        s2_benefit: float,
        conflict: float
    ) -> Tuple[float, float, int]:
        """Integrate System 1 and System 2 outputs.

        CRITICAL #2 fix: conflict_shift is now truly symmetric.
        When conflict is high, the system with higher confidence gets the boost,
        rather than always favoring S2.

        MODERATE #10 fix: logistic steepness reduced from 6 to 4
        for more graded (less binary) integration.

        Returns: (final_action, alpha, dominant_system)
        """
        # Resource-rational shift: if benefit > cost, engage S2 (decrease alpha)
        rr_shift = -(s2_benefit - s2_cost) * 0.5

        # Conflict shift: SYMMETRIC — whichever system is more confident
        # gets reinforced during conflict, not always S2.
        conflict_shift = 0.0
        if conflict > self.conflict_threshold:
            conf_diff = s1_confidence - s2_confidence
            # Positive conf_diff -> S1 more confident -> push alpha up (S1)
            # Negative conf_diff -> S2 more confident -> push alpha down (S2)
            conflict_shift = 0.1 * min(conflict, 1.0) * np.sign(conf_diff) * min(abs(conf_diff), 0.5)

        # Confidence weighting (symmetric)
        total_conf = s1_confidence + s2_confidence + 1e-8
        confidence_shift = 0.15 * (s1_confidence - s2_confidence) / total_conf

        # Combine: start at 0.5 (perfectly neutral)
        raw_alpha = 0.5 + rr_shift + conflict_shift + confidence_shift

        # Logistic to bound [0, 1] — steepness k=4 for graded blending
        alpha = 1.0 / (1.0 + np.exp(-4.0 * (raw_alpha - 0.5)))

        final_action = alpha * s1_action + (1 - alpha) * s2_action
        final_action = float(np.clip(final_action, 0.0, 1.0))

        dominant_system = 1 if alpha > 0.5 else 2

        return final_action, float(alpha), dominant_system


class DualProcessAgent:
    """Complete dual-process decision-making agent (v2)."""

    def __init__(
        self,
        agent_id: int,
        config: Optional[AgentConfig] = None,
        rng: Optional[np.random.Generator] = None
    ):
        self.agent_id = agent_id
        self.config = config or AgentConfig()
        self.rng = rng or np.random.default_rng()

        self.system1 = System1(self.config, self.rng)
        self.system2 = System2(self.config, self.rng)
        self.integration = IntegrationLayer(self.config)

        self.decision_history = []
        self.total_decisions = 0

    def decide(
        self, situation: Dict, condition: EnvironmentCondition,
        force_s2: bool = False
    ) -> DecisionOutput:
        """Make a decision. If force_s2=True, override integration to use S2
        (for overthinking paradox experiment)."""

        s1_action, s1_conf = self.system1.decide(situation, condition)
        s2_action, s2_conf = self.system2.decide(situation, condition)

        conflict = abs(s1_action - s2_action)
        s2_cost = self.system2.get_engagement_cost(condition)
        s2_benefit = self.system2.get_perceived_benefit(condition, conflict)

        if force_s2:
            # Force System 2 override (alpha → 0)
            alpha = 0.1  # Near-complete S2 control
            final_action = float(np.clip(
                alpha * s1_action + (1 - alpha) * s2_action, 0.0, 1.0
            ))
            dominant = 2
        else:
            final_action, alpha, dominant = self.integration.integrate(
                s1_action, s1_conf, s2_action, s2_conf,
                s2_cost, s2_benefit, conflict
            )

        # Response time: S1-dominant=fast (~0.3-0.8s), S2-dominant=slow (~1.5-5s)
        # MINOR #15 fix: time pressure truncates decision time (forced cutoff),
        # not speeds up processing. This is a deadline, not acceleration.
        base_time = alpha * 0.5 + (1 - alpha) * 3.0
        time_noise = self.rng.exponential(0.2)
        max_allowed = max(0.2, 5.0 * (1 - 0.8 * condition.time_pressure))
        response_time = min(max(0.1, base_time + time_noise), max_allowed)

        output = DecisionOutput(
            system1_action=s1_action,
            system2_action=s2_action,
            final_action=final_action,
            system1_confidence=s1_conf,
            system2_confidence=s2_conf,
            alpha=alpha,
            conflict=conflict,
            response_time=response_time,
            dominant_system=dominant,
            s2_engagement_cost=s2_cost,
            s2_perceived_benefit=s2_benefit,
            forced_s2=force_s2
        )

        self.decision_history.append(output)
        self.total_decisions += 1
        return output

    def rest(self):
        self.system2.decay_usage()

    def reset(self):
        self.system2.reset()
        self.system1.experience_memory.clear()
        self.system1.emotional_state = 0.0
        self.decision_history.clear()
        self.total_decisions = 0


def create_agent_population(
    n_agents: int,
    param_distributions: Dict[str, Tuple[float, float]],
    base_seed: int = 42
) -> list:
    master_rng = np.random.default_rng(base_seed)
    agents = []

    for i in range(n_agents):
        agent_seed = master_rng.integers(0, 2**31)
        agent_rng = np.random.default_rng(agent_seed)

        config = AgentConfig()
        for param_name, (mean, std) in param_distributions.items():
            value = agent_rng.normal(mean, std)
            value = float(np.clip(value, 0.01, 0.99))
            if hasattr(config, param_name):
                setattr(config, param_name, value)

        agents.append(DualProcessAgent(i, config, agent_rng))

    return agents
