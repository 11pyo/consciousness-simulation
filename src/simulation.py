"""
Simulation engine (v2 — revised).

Added:
1. Overthinking paradox experiment (force_s2 mode)
2. IGT validation experiment
3. Interaction effect extraction
4. Reversal detection
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from tqdm import tqdm

from .agent import DualProcessAgent, create_agent_population
from .environment import BaseEnvironment, create_environment
from .config import EnvironmentCondition, ExperimentConfig


def run_single_trial(
    agent: DualProcessAgent,
    env: BaseEnvironment,
    condition: EnvironmentCondition,
    n_rounds: int,
    trial_id: int = 0,
    force_s2: bool = False
) -> List[Dict]:
    agent.reset()
    records = []

    for round_num in range(n_rounds):
        situation = env.generate_situation(condition, round_num)
        decision = agent.decide(situation, condition, force_s2=force_s2)
        evaluation = env.evaluate_decision(decision.final_action, situation)

        record = {
            "trial_id": trial_id,
            "agent_id": agent.agent_id,
            "round": round_num,
            "scenario": env.scenario_type,
            "time_pressure": condition.time_pressure,
            "emotional_intensity": condition.emotional_intensity,
            "novelty": condition.novelty,
            "cognitive_load": condition.cognitive_load,
            "stakes": condition.stakes,
            "system1_action": decision.system1_action,
            "system2_action": decision.system2_action,
            "final_action": decision.final_action,
            "system1_confidence": decision.system1_confidence,
            "system2_confidence": decision.system2_confidence,
            "alpha": decision.alpha,
            "conflict": decision.conflict,
            "response_time": decision.response_time,
            "dominant_system": decision.dominant_system,
            "s2_cost": decision.s2_engagement_cost,
            "s2_benefit": decision.s2_perceived_benefit,
            "forced_s2": decision.forced_s2,
            "payoff": evaluation["payoff"],
            "quality": evaluation["quality"],
        }

        for key in ["closer_to_s1", "fairness", "survived",
                     "chose_advantageous", "chosen_deck",
                     "dist_to_s1_bench", "dist_to_s2_bench"]:
            if key in evaluation:
                record[key] = evaluation[key]

        records.append(record)

        if agent.rng.random() < 0.1:  # MINOR #14 fix: use agent's RNG
            agent.rest()

    return records


def run_condition_experiment(
    agents: List[DualProcessAgent],
    env: BaseEnvironment,
    condition: EnvironmentCondition,
    n_rounds: int,
    n_repetitions: int,
    condition_id: int = 0,
    force_s2: bool = False,
    show_progress: bool = False,
    rng: Optional[np.random.Generator] = None
) -> pd.DataFrame:
    """MODERATE #9 fix: uses explicit Generator, not legacy np.random."""
    if rng is None:
        rng = np.random.default_rng(42)
    all_records = []
    agents_per_rep = min(len(agents), 20)

    if agents_per_rep == 0:  # MINOR #16 fix
        return pd.DataFrame()

    iterator = range(n_repetitions)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Cond {condition_id}", leave=False)

    for rep in iterator:
        agent_indices = rng.choice(len(agents), agents_per_rep, replace=False)
        for idx in agent_indices:
            trial_id = rep * agents_per_rep + idx
            records = run_single_trial(
                agents[idx], env, condition, n_rounds, trial_id, force_s2
            )
            all_records.extend(records)

    df = pd.DataFrame(all_records)
    df["condition_id"] = condition_id
    return df


def run_scenario_experiment(
    scenario_type: str,
    conditions: List[EnvironmentCondition],
    config: ExperimentConfig,
    show_progress: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)  # MODERATE #9 fix
    agents = create_agent_population(
        config.n_agents, config.agent_param_distributions, config.random_seed
    )
    env = create_environment(scenario_type, config.random_seed)

    all_dfs = []
    cond_iter = enumerate(conditions)
    if show_progress:
        cond_iter = tqdm(list(cond_iter), desc=f"{scenario_type}")

    for cid, condition in cond_iter:
        df = run_condition_experiment(
            agents, env, condition,
            n_rounds=config.n_rounds_per_scenario,
            n_repetitions=config.n_repetitions,
            condition_id=cid, show_progress=False, rng=rng
        )
        all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True)


def run_overthinking_experiment(
    scenario_type: str,
    conditions: List[EnvironmentCondition],
    config: ExperimentConfig,
    show_progress: bool = True
) -> Dict[str, pd.DataFrame]:
    """Run paired experiment: natural vs forced-S2 (overthinking).

    For each condition, runs agents twice:
    1. Natural mode (integration layer decides)
    2. Forced S2 mode (System 2 override)

    Comparison reveals the overthinking paradox: when does forcing
    analytical processing HARM decision quality?
    """
    rng = np.random.default_rng(config.random_seed)  # MODERATE #9 fix
    agents = create_agent_population(
        config.n_agents, config.agent_param_distributions, config.random_seed
    )

    natural_dfs = []
    forced_dfs = []

    cond_iter = enumerate(conditions)
    if show_progress:
        cond_iter = tqdm(list(cond_iter), desc=f"Overthinking-{scenario_type}")

    for cid, condition in cond_iter:
        # MODERATE #8 fix: use identical env seed for natural and forced
        # so both conditions see the SAME situations
        env_seed = config.random_seed + cid * 1000
        env_natural = create_environment(scenario_type, env_seed)
        env_forced = create_environment(scenario_type, env_seed)

        # Natural mode
        df_natural = run_condition_experiment(
            agents, env_natural, condition,
            n_rounds=config.n_rounds_per_scenario,
            n_repetitions=config.n_repetitions,
            condition_id=cid, force_s2=False, rng=np.random.default_rng(env_seed + 1)
        )
        natural_dfs.append(df_natural)

        # Forced S2 mode (same env seed → same situations)
        df_forced = run_condition_experiment(
            agents, env_forced, condition,
            n_rounds=config.n_rounds_per_scenario,
            n_repetitions=config.n_repetitions,
            condition_id=cid, force_s2=True, rng=np.random.default_rng(env_seed + 1)
        )
        forced_dfs.append(df_forced)

    return {
        "natural": pd.concat(natural_dfs, ignore_index=True),
        "forced_s2": pd.concat(forced_dfs, ignore_index=True),
    }


def run_igt_validation(config: ExperimentConfig, show_progress: bool = True) -> pd.DataFrame:
    """Run Iowa Gambling Task validation experiment.

    Validates model against known behavioral pattern:
    - Healthy subjects initially prefer decks A/B (high reward)
    - After ~40-60 trials, switch to C/D (advantageous)
    - System 1 (affective pattern matching) drives the learning

    We test if our model reproduces this pattern.
    """
    print("Running IGT Validation...")
    agents = create_agent_population(
        config.n_agents, config.agent_param_distributions, config.random_seed
    )

    env = create_environment("igt", config.random_seed)
    condition = EnvironmentCondition(0.3, 0.5, 0.5, 0.3, 0.5)

    all_records = []
    n_agents_sample = min(100, len(agents))
    n_igt_trials = 100  # Standard IGT is 100 trials

    agent_iter = range(n_agents_sample)
    if show_progress:
        agent_iter = tqdm(agent_iter, desc="IGT validation")

    for ai in agent_iter:
        records = run_single_trial(
            agents[ai], env, condition, n_igt_trials, trial_id=ai
        )
        all_records.extend(records)

    return pd.DataFrame(all_records)


def run_full_experiment(
    conditions: List[EnvironmentCondition],
    config: ExperimentConfig,
    output_dir: str = "results",
    show_progress: bool = True
) -> Dict[str, pd.DataFrame]:
    import os
    os.makedirs(output_dir, exist_ok=True)

    results = {}
    for scenario in config.scenarios:
        print(f"\n{'='*60}")
        print(f" {scenario.upper()} scenario")
        print(f"{'='*60}")

        df = run_scenario_experiment(scenario, conditions, config, show_progress)
        results[scenario] = df

        filepath = os.path.join(output_dir, f"{scenario}_results.csv")
        df.to_csv(filepath, index=False)
        print(f"  {len(df)} records -> {filepath}")
        print(f"  S1 dominance rate: {(df['dominant_system']==1).mean()*100:.1f}%")
        print(f"  Mean alpha: {df['alpha'].mean():.3f}")
        print(f"  Mean quality: {df['quality'].mean():.3f}")

    return results
