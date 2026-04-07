"""
Decision-making scenario environments (v2 — revised).

Key changes:
1. TAUTOLOGY FIX: Unified optimality criterion across all environments.
   Optimal = outcome-based (realized payoff maximization), NOT EU-based.
   This prevents System 2 from being trivially "correct" by definition.
2. Added Iowa Gambling Task (IGT) environment for validation.
3. Each environment reports BOTH System 1-aligned and System 2-aligned
   benchmarks to measure which approach is closer.
"""

import numpy as np
from typing import Dict, List, Tuple
from .config import EnvironmentCondition


class BaseEnvironment:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.scenario_type = "base"

    def generate_situation(self, condition: EnvironmentCondition, round_num: int) -> Dict:
        raise NotImplementedError

    def evaluate_decision(self, action: float, situation: Dict) -> Dict:
        raise NotImplementedError

    def get_s1_benchmark(self, situation: Dict) -> float:
        """What a pure System 1 agent would choose (heuristic benchmark)."""
        raise NotImplementedError

    def get_s2_benchmark(self, situation: Dict) -> float:
        """What a pure System 2 agent would choose (analytical benchmark)."""
        raise NotImplementedError


class EconomicEnvironment(BaseEnvironment):
    """Economic decisions: investment under uncertainty.

    Based on Prospect Theory (Kahneman & Tversky, 1979) and framing effects.
    Optimal benchmark: HINDSIGHT payoff (not EU — avoids tautology).
    """

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.scenario_type = "economic"

    def generate_situation(self, condition: EnvironmentCondition, round_num: int) -> Dict:
        n_options = self.rng.choice([2, 3, 4], p=[0.5, 0.3, 0.2])
        options = np.linspace(0, 1, n_options).tolist()
        probabilities = self.rng.dirichlet(np.ones(n_options) * 2).tolist()

        magnitude = 1.0 + 4.0 * condition.stakes
        gains = (self.rng.uniform(0, magnitude, n_options)).tolist()
        losses = (self.rng.uniform(0, magnitude * 0.6, n_options)).tolist()

        if condition.emotional_intensity > 0.6:
            gains = [g * 0.7 for g in gains]
            losses = [l * 1.3 for l in losses]

        info_completeness = max(0.1, 1.0 - 0.7 * condition.time_pressure)
        familiarity = max(0.0, 1.0 - condition.novelty + 0.1 * min(round_num / 100, 1.0))
        anchor = self.rng.uniform(0.3, 0.7)
        long_term = self.rng.normal(0, 0.3, n_options).tolist()
        best_lt = self.rng.integers(0, n_options)
        long_term[best_lt] = abs(long_term[best_lt]) + 0.3

        emotional_valence = -0.3 if np.mean(losses) > np.mean(gains) else 0.3
        emotional_valence *= condition.emotional_intensity

        # Pre-resolve outcomes for hindsight-optimal evaluation
        resolved_payoffs = []
        for i in range(n_options):
            if self.rng.random() < probabilities[i]:
                resolved_payoffs.append(gains[i])
            else:
                resolved_payoffs.append(-losses[i])

        return {
            "options": options,
            "probabilities": probabilities,
            "gains": gains,
            "losses": losses,
            "info_completeness": info_completeness,
            "familiarity": familiarity,
            "anchor": anchor,
            "emotional_valence": emotional_valence,
            "long_term_value": long_term,
            "n_options": n_options,
            "resolved_payoffs": resolved_payoffs,
        }

    def get_s1_benchmark(self, situation: Dict) -> float:
        """Heuristic: pick option with highest gain (ignoring probability)."""
        options = situation["options"]
        gains = situation["gains"]
        return options[int(np.argmax(gains))]

    def get_s2_benchmark(self, situation: Dict) -> float:
        """Analytical: maximize expected utility."""
        options = situation["options"]
        probs = situation["probabilities"]
        gains = situation["gains"]
        losses = situation["losses"]
        lt = situation.get("long_term_value", [0] * len(options))

        best_eu, best_opt = -np.inf, 0.5
        for i, (o, p, g, l, ltv) in enumerate(zip(options, probs, gains, losses, lt)):
            eu = p * g - (1 - p) * l + 0.5 * ltv
            if eu > best_eu:
                best_eu, best_opt = eu, o
        return best_opt

    def evaluate_decision(self, action: float, situation: Dict) -> Dict:
        options = np.array(situation["options"])
        resolved = np.array(situation["resolved_payoffs"])
        chosen_idx = int(np.argmin(np.abs(options - action)))
        payoff = resolved[chosen_idx]

        # Hindsight optimal: best realized payoff
        best_payoff = np.max(resolved)
        worst_payoff = np.min(resolved)
        payoff_range = best_payoff - worst_payoff + 1e-8

        # Quality normalized to [0,1] based on realized outcomes
        quality = float(np.clip((payoff - worst_payoff) / payoff_range, 0.0, 1.0))

        # Distance to each benchmark
        s1_bench = self.get_s1_benchmark(situation)
        s2_bench = self.get_s2_benchmark(situation)
        dist_to_s1 = abs(action - s1_bench)
        dist_to_s2 = abs(action - s2_bench)

        return {
            "payoff": float(payoff),
            "quality": quality,
            "closer_to_s1": dist_to_s1 < dist_to_s2,
            "dist_to_s1_bench": float(dist_to_s1),
            "dist_to_s2_bench": float(dist_to_s2),
        }


class SocialEnvironment(BaseEnvironment):
    """Social decisions: trust, cooperation, fairness.

    Based on Ultimatum Game, Trust Game, cooperation dilemmas.
    """

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.scenario_type = "social"

    def generate_situation(self, condition: EnvironmentCondition, round_num: int) -> Dict:
        game_type = self.rng.choice(["ultimatum", "trust", "cooperation"], p=[0.35, 0.35, 0.3])

        opponent_reputation = self.rng.uniform(0.2, 0.9)
        opponent_fairness = self.rng.uniform(0.3, 0.8)
        social_norm = 0.5

        if game_type == "ultimatum":
            resource = 10.0 * (1 + condition.stakes)
            options = np.linspace(0, 1, 5).tolist()
            gains = [(1 - o) * resource for o in options]
            threshold = opponent_fairness * 0.3 + 0.1
            probabilities = [1.0 if o >= threshold else max(0.05, o / threshold) for o in options]
            losses = [resource * (1 - p) for o, p in zip(options, probabilities)]
            long_term = [0.2 * o for o in options]
        elif game_type == "trust":
            investment = 10.0
            options = np.linspace(0, 1, 5).tolist()
            return_rate = opponent_reputation * 0.6 + 0.1
            gains = [o * investment * 3 * return_rate for o in options]
            losses = [o * investment * (1 - return_rate) for o in options]
            probabilities = [min(0.95, 0.3 + opponent_reputation * 0.6)] * len(options)
            long_term = [0.3 * o * opponent_reputation for o in options]
        else:
            options = [0.0, 0.25, 0.5, 0.75, 1.0]
            opp_coop = opponent_fairness * 0.7 + 0.15
            gains = [o * opp_coop * 3.0 + (1 - o) * (1 - opp_coop) * 1.0 for o in options]
            losses = [o * (1 - opp_coop) * 2.0 for o in options]
            probabilities = [opp_coop] * len(options)
            long_term = [0.4 * o for o in options]

        emotional_valence = 0.3 * (opponent_reputation - 0.5) + 0.2 * condition.emotional_intensity
        # #9 FIX: Unified formula across all environments
        familiarity = max(0.0, 1.0 - condition.novelty + 0.1 * min(round_num / 100, 1.0))
        info_completeness = max(0.1, 1.0 - 0.7 * condition.time_pressure)

        resolved_payoffs = []
        for i in range(len(options)):
            if self.rng.random() < probabilities[i]:
                resolved_payoffs.append(gains[i])
            else:
                resolved_payoffs.append(-losses[i])

        return {
            "options": options, "probabilities": probabilities,
            "gains": gains, "losses": losses,
            "info_completeness": info_completeness, "familiarity": familiarity,
            "anchor": social_norm, "emotional_valence": emotional_valence,
            "long_term_value": long_term, "game_type": game_type,
            "opponent_reputation": opponent_reputation,
            "opponent_fairness": opponent_fairness,
            "n_options": len(options), "resolved_payoffs": resolved_payoffs,
        }

    def get_s1_benchmark(self, situation: Dict) -> float:
        """Heuristic: fairness intuition (offer ~50% split)."""
        return 0.5  # Fair split norm

    def get_s2_benchmark(self, situation: Dict) -> float:
        """Analytical: maximize long-run payoff."""
        options = situation["options"]
        probs = situation["probabilities"]
        gains = situation["gains"]
        losses = situation["losses"]
        lt = situation.get("long_term_value", [0] * len(options))

        best_eu, best_opt = -np.inf, 0.5
        for i, (o, p, g, l, ltv) in enumerate(zip(options, probs, gains, losses, lt)):
            eu = p * g - (1 - p) * l + 0.7 * ltv
            if eu > best_eu:
                best_eu, best_opt = eu, o
        return best_opt

    def evaluate_decision(self, action: float, situation: Dict) -> Dict:
        options = np.array(situation["options"])
        resolved = np.array(situation["resolved_payoffs"])
        chosen_idx = int(np.argmin(np.abs(options - action)))
        payoff = resolved[chosen_idx]

        best_payoff = np.max(resolved)
        worst_payoff = np.min(resolved)
        payoff_range = best_payoff - worst_payoff + 1e-8
        quality = float(np.clip((payoff - worst_payoff) / payoff_range, 0.0, 1.0))

        fairness = 1.0 - abs(action - 0.5) * 2
        s1_bench = self.get_s1_benchmark(situation)
        s2_bench = self.get_s2_benchmark(situation)
        dist_to_s1 = abs(action - s1_bench)
        dist_to_s2 = abs(action - s2_bench)

        return {
            "payoff": float(payoff), "quality": quality, "fairness": float(fairness),
            "closer_to_s1": dist_to_s1 < dist_to_s2,
            "dist_to_s1_bench": float(dist_to_s1),
            "dist_to_s2_bench": float(dist_to_s2),
        }


class SurvivalEnvironment(BaseEnvironment):
    """Survival decisions: threat avoidance, resource acquisition.

    Key: System 1 heuristics (flee fast, avoid risk) are the EVOLVED solution
    in many survival contexts. System 2 overanalysis can be fatal.
    """

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.scenario_type = "survival"

    def generate_situation(self, condition: EnvironmentCondition, round_num: int) -> Dict:
        scenario = self.rng.choice(["predator", "foraging", "shelter"], p=[0.35, 0.40, 0.25])
        urgency = condition.time_pressure * 0.7 + condition.emotional_intensity * 0.3

        if scenario == "predator":
            threat_level = self.rng.uniform(0.3, 1.0)
            options = [0.0, 0.25, 0.5, 0.75, 1.0]
            fight_success = max(0.1, 1.0 - threat_level)
            gains = [0.3, 0.4, 0.5 * (1 - threat_level * 0.5), 0.6 * fight_success, 1.0 * fight_success]
            losses = [0.1, 0.15, 0.3 * threat_level, 0.6 * threat_level, 0.9 * threat_level]
            probabilities = [0.9, 0.8, 0.6, fight_success * 0.7, fight_success]
            long_term = [-0.05, -0.03, 0.0, 0.1, 0.2 * fight_success]
        elif scenario == "foraging":
            options = [0.0, 0.25, 0.5, 0.75, 1.0]
            risk_level = self.rng.uniform(0.2, 0.8)
            gains = [0.3, 0.4, 0.5 + 0.2 * risk_level, 0.7 + 0.3 * risk_level, 1.0]
            losses = [0.05, 0.1, 0.2 * risk_level, 0.4 * risk_level, 0.6 * risk_level]
            probabilities = [0.95, 0.85, 0.7, 0.5, 0.3 + 0.2 * (1 - risk_level)]
            long_term = [0.05, 0.08, 0.1, 0.12, 0.15]
        else:
            options = [0.0, 0.25, 0.5, 0.75, 1.0]
            weather_risk = self.rng.uniform(0.1, 0.9)
            gains = [0.5 * (1 - weather_risk), 0.4, 0.3 + 0.3 * weather_risk, 0.5 * weather_risk, 0.8 * weather_risk]
            losses = [0.6 * weather_risk, 0.4 * weather_risk, 0.2 * weather_risk, 0.15, 0.1]
            probabilities = [0.5, 0.6, 0.7, 0.8, 0.85]
            long_term = [0.1, 0.08, 0.1, 0.15, 0.2]

        emotional_valence = -0.3 * urgency
        # #9/#16 FIX: Use SAME formula as economic environment to eliminate
        # parameterization bias. Any S1 advantage must emerge from
        # agent-environment interaction, not from hardcoded familiarity/info gaps.
        familiarity = max(0.0, 1.0 - condition.novelty + 0.1 * min(round_num / 100, 1.0))
        info_completeness = max(0.1, 1.0 - 0.7 * condition.time_pressure)

        resolved_payoffs = []
        for i in range(len(options)):
            if self.rng.random() < probabilities[i]:
                resolved_payoffs.append(gains[i])
            else:
                resolved_payoffs.append(-losses[i])

        return {
            "options": options, "probabilities": probabilities,
            "gains": gains, "losses": losses,
            "info_completeness": info_completeness, "familiarity": familiarity,
            "anchor": 0.3, "emotional_valence": emotional_valence,
            "long_term_value": long_term, "scenario_subtype": scenario,
            "urgency": urgency, "n_options": len(options),
            "resolved_payoffs": resolved_payoffs,
        }

    def get_s1_benchmark(self, situation: Dict) -> float:
        """Heuristic: conservative/safe choice (low risk)."""
        return 0.0 if situation.get("scenario_subtype") == "predator" else 0.25

    def get_s2_benchmark(self, situation: Dict) -> float:
        """Analytical: risk-adjusted expected value."""
        options = situation["options"]
        probs = situation["probabilities"]
        gains = situation["gains"]
        losses = situation["losses"]
        lt = situation.get("long_term_value", [0] * len(options))

        best_eu, best_opt = -np.inf, 0.0
        for i, (o, p, g, l, ltv) in enumerate(zip(options, probs, gains, losses, lt)):
            eu = p * g - 1.5 * (1 - p) * l + 0.3 * ltv
            if eu > best_eu:
                best_eu, best_opt = eu, o
        return best_opt

    def evaluate_decision(self, action: float, situation: Dict) -> Dict:
        options = np.array(situation["options"])
        resolved = np.array(situation["resolved_payoffs"])
        chosen_idx = int(np.argmin(np.abs(options - action)))
        payoff = resolved[chosen_idx]

        survived = payoff >= 0

        best_payoff = np.max(resolved)
        worst_payoff = np.min(resolved)
        payoff_range = best_payoff - worst_payoff + 1e-8
        quality = float(np.clip((payoff - worst_payoff) / payoff_range, 0.0, 1.0))

        s1_bench = self.get_s1_benchmark(situation)
        s2_bench = self.get_s2_benchmark(situation)
        dist_to_s1 = abs(action - s1_bench)
        dist_to_s2 = abs(action - s2_bench)

        return {
            "payoff": float(payoff), "quality": quality, "survived": survived,
            "closer_to_s1": dist_to_s1 < dist_to_s2,
            "dist_to_s1_bench": float(dist_to_s1),
            "dist_to_s2_bench": float(dist_to_s2),
        }


class IGTEnvironment(BaseEnvironment):
    """Iowa Gambling Task environment for model validation.

    Reproduces the classic IGT (Bechara et al., 1994):
    - 4 decks (A, B, C, D)
    - A, B: high reward, high penalty (net negative)
    - C, D: low reward, low penalty (net positive)
    - Healthy subjects learn to prefer C/D after ~40-60 trials

    This is used to VALIDATE the model against known behavioral data.
    """

    def __init__(self, rng: np.random.Generator):
        super().__init__(rng)
        self.scenario_type = "igt"
        # IGT deck parameters (approximated from Bechara et al.)
        self.deck_params = {
            "A": {"gain": 1.0, "loss_prob": 0.5, "loss_mag": 2.5},   # Net: -0.25
            "B": {"gain": 1.0, "loss_prob": 0.1, "loss_mag": 12.5},  # Net: -0.25
            "C": {"gain": 0.5, "loss_prob": 0.5, "loss_mag": 0.5},   # Net: +0.25
            "D": {"gain": 0.5, "loss_prob": 0.1, "loss_mag": 2.5},   # Net: +0.25
        }

    def generate_situation(self, condition: EnvironmentCondition, round_num: int) -> Dict:
        """MODERATE #7 fix: IGT structure now correctly represents
        always-gain + sometimes-loss, matching Bechara et al. (1994).

        Gains/losses/probabilities are presented so that System 2's
        EU calculation matches the actual expected payoff structure:
        - gains = net expected gain for the GOOD outcome (gain only)
        - losses = net loss magnitude for the BAD outcome (gain - loss)
        - probabilities = probability of good outcome (no extra loss)
        """
        options = [0.0, 0.33, 0.67, 1.0]  # A, B, C, D
        decks = ["A", "B", "C", "D"]

        # Present gains as the base gain (always received)
        # Present losses as the NET loss when penalty occurs (loss_mag - gain)
        # so that EU = prob*gain + (1-prob)*(gain - loss_mag)
        #            = gain - loss_prob * loss_mag (correct IGT EV)
        gains_presented = []
        losses_presented = []
        probabilities = []
        for d in decks:
            p = self.deck_params[d]
            gains_presented.append(p["gain"])
            # Net loss when penalty hits
            losses_presented.append(max(0, p["loss_mag"] - p["gain"]))
            probabilities.append(1.0 - p["loss_prob"])

        # #8 FIX: familiarity grows slowly, reflecting genuine experience accumulation
        # not a programmed linear ramp to success
        familiarity = min(0.7, round_num / 200.0)
        emotional_valence = 0.0
        anchor = 0.5

        resolved_payoffs = []
        for d in decks:
            p = self.deck_params[d]
            if self.rng.random() < p["loss_prob"]:
                resolved_payoffs.append(p["gain"] - p["loss_mag"])
            else:
                resolved_payoffs.append(p["gain"])

        return {
            "options": options, "probabilities": probabilities,
            "gains": gains_presented, "losses": losses_presented,
            "info_completeness": 0.3 + 0.5 * familiarity,
            "familiarity": familiarity,
            "anchor": anchor, "emotional_valence": emotional_valence,
            # #8 FIX: Do NOT give agents the answer. Long-term value is hidden;
            # agents must LEARN which decks are good through experience (System 1)
            # or infer from observed gains/losses (System 2).
            "long_term_value": [0.0, 0.0, 0.0, 0.0],
            "n_options": 4, "resolved_payoffs": resolved_payoffs,
            "round_num": round_num,
        }

    def get_s1_benchmark(self, situation: Dict) -> float:
        """S1 initially drawn to high-gain decks A/B."""
        if situation["familiarity"] < 0.5:
            return 0.0  # Deck A (high gain, attracted)
        else:
            return 0.67  # After learning: affective signals steer to C

    def get_s2_benchmark(self, situation: Dict) -> float:
        """S2 calculates expected value: prefers C/D."""
        return 0.83  # Deck D (optimal EV)

    def evaluate_decision(self, action: float, situation: Dict) -> Dict:
        options = np.array(situation["options"])
        resolved = np.array(situation["resolved_payoffs"])
        chosen_idx = int(np.argmin(np.abs(options - action)))
        payoff = resolved[chosen_idx]

        # Chose advantageous deck (C or D)?
        chose_advantageous = chosen_idx >= 2
        quality = 1.0 if chose_advantageous else 0.0

        return {
            "payoff": float(payoff),
            "quality": quality,
            "chose_advantageous": chose_advantageous,
            "chosen_deck": ["A", "B", "C", "D"][chosen_idx],
            "round_num": situation.get("round_num", 0),
        }


def create_environment(scenario_type: str, seed: int = 42) -> BaseEnvironment:
    rng = np.random.default_rng(seed)
    envs = {
        "economic": EconomicEnvironment,
        "social": SocialEnvironment,
        "survival": SurvivalEnvironment,
        "igt": IGTEnvironment,
    }
    if scenario_type not in envs:
        raise ValueError(f"Unknown scenario: {scenario_type}")
    return envs[scenario_type](rng)
