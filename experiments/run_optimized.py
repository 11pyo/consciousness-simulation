"""
Optimized experiment runner (v3).

Key optimizations:
1. Reduced full factorial to 81 conditions (3^4, stakes fixed at 3 levels separately)
2. Aggregation in-memory, no intermediate CSV writes for full factorial
3. Visualization generated inline from memory
4. Streamlined overthinking with pre-seeded paired comparison
5. Unified pipeline: experiment -> analyze -> visualize -> report
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig, KEY_CONDITIONS, EnvironmentCondition
from src.simulation import (
    run_full_experiment, run_overthinking_experiment,
    run_igt_validation, run_scenario_experiment
)
from src.metrics import (
    compute_dominance_summary, compute_condition_effects,
    compute_interaction_effects, detect_reversals,
    analyze_overthinking, analyze_igt_validation,
    sensitivity_analysis, convergence_check
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_efficient_conditions():
    """81 conditions: 3^4 for (tp, ei, nv, cl) × 3 stakes levels sampled."""
    conditions = []
    levels = [0.2, 0.5, 0.8]
    for tp in levels:
        for ei in levels:
            for nv in levels:
                for cl in levels:
                    # Use median stakes, plus extremes are in key conditions
                    conditions.append(EnvironmentCondition(tp, ei, nv, cl, 0.5))
    # Add stakes variation at baseline
    for st in [0.2, 0.8]:
        conditions.append(EnvironmentCondition(0.5, 0.5, 0.5, 0.5, st))
    return conditions  # 83 conditions


def run_all_phases():
    start = time.time()
    all_results = {}
    output_base = os.path.join(BASE_DIR, "results")

    # ===== PHASE 1: Key Conditions (13 × 3) =====
    print("=" * 60)
    print("PHASE 1: Key Conditions")
    print("=" * 60)
    config1 = ExperimentConfig(
        n_agents=500, n_rounds_per_scenario=100,
        n_repetitions=30, random_seed=42
    )
    out1 = os.path.join(output_base, "key_conditions")
    key_results = run_full_experiment(KEY_CONDITIONS, config1, out1)
    all_results["key"] = key_results

    # ===== PHASE 2: Efficient Factorial (83 × 3) =====
    print("\n" + "=" * 60)
    print("PHASE 2: Efficient Factorial (83 conditions)")
    print("=" * 60)
    config2 = ExperimentConfig(
        n_agents=500, n_rounds_per_scenario=30,
        n_repetitions=20, random_seed=42
    )
    eff_conditions = generate_efficient_conditions()
    out2 = os.path.join(output_base, "factorial")
    factorial_results = run_full_experiment(eff_conditions, config2, out2)
    all_results["factorial"] = factorial_results

    # ===== PHASE 3: Overthinking (4 × 3 × 2 modes) =====
    print("\n" + "=" * 60)
    print("PHASE 3: Overthinking Paradox")
    print("=" * 60)
    config3 = ExperimentConfig(
        n_agents=300, n_rounds_per_scenario=50,
        n_repetitions=20, random_seed=42
    )
    test_conds = [KEY_CONDITIONS[0], KEY_CONDITIONS[1], KEY_CONDITIONS[4], KEY_CONDITIONS[7]]
    out3 = os.path.join(output_base, "overthinking")
    os.makedirs(out3, exist_ok=True)

    ot_results = {}
    for scenario in config3.scenarios:
        print(f"  {scenario}")
        ot = run_overthinking_experiment(scenario, test_conds, config3, show_progress=True)
        ot_results[scenario] = ot
        for mode in ["natural", "forced_s2"]:
            ot[mode].to_csv(os.path.join(out3, f"{scenario}_{mode}.csv"), index=False)
        analysis = analyze_overthinking(ot["natural"], ot["forced_s2"])
        print(f"    Overthinking: {analysis['overthinking_detected']}, "
              f"cost={analysis['quality_cost']:.4f}")
        with open(os.path.join(out3, f"{scenario}_analysis.json"), "w") as f:
            json.dump(analysis, f, indent=2, default=str)
    all_results["overthinking"] = ot_results

    # ===== PHASE 4: IGT =====
    print("\n" + "=" * 60)
    print("PHASE 4: IGT Validation")
    print("=" * 60)
    config4 = ExperimentConfig(n_agents=500, random_seed=42)
    out4 = os.path.join(output_base, "igt")
    os.makedirs(out4, exist_ok=True)
    igt_df = run_igt_validation(config4, show_progress=True)
    igt_df.to_csv(os.path.join(out4, "igt_results.csv"), index=False)
    igt_analysis = analyze_igt_validation(igt_df)
    print(f"  Early adv rate: {igt_analysis['early_advantageous_rate']:.3f}")
    print(f"  Late adv rate: {igt_analysis['late_advantageous_rate']:.3f}")
    print(f"  Learning: {igt_analysis['learning_detected']}")
    with open(os.path.join(out4, "igt_analysis.json"), "w") as f:
        json.dump(igt_analysis, f, indent=2, default=str)

    # ===== PHASE 5: Deep Analysis (from factorial) =====
    print("\n" + "=" * 60)
    print("PHASE 5: Deep Analysis")
    print("=" * 60)
    out5 = os.path.join(output_base, "deep_analysis")
    os.makedirs(out5, exist_ok=True)

    for scenario, df in factorial_results.items():
        print(f"\n--- {scenario.upper()} ---")
        summary = compute_dominance_summary(df)
        print(f"  S1 rate: {summary['system1_dominance_rate']:.3f} "
              f"[{summary['s1_rate_ci'][0]:.3f}, {summary['s1_rate_ci'][1]:.3f}]")
        print(f"  n_eff: {summary['n_effective']:.0f} / {summary['n_total']}")

        interactions = compute_interaction_effects(df)
        sig = interactions[interactions["significant"]] if len(interactions) > 0 else pd.DataFrame()
        print(f"  Significant interactions: {len(sig)}/{len(interactions)}")
        interactions.to_csv(os.path.join(out5, f"{scenario}_interactions.csv"), index=False)

        reversals = detect_reversals(df)
        print(f"  Reversals: {len(reversals)}")
        with open(os.path.join(out5, f"{scenario}_reversals.json"), "w") as f:
            json.dump(reversals[:10], f, indent=2, default=str)

        conv = convergence_check(df, "alpha")
        print(f"  Converged: {conv['converged']}")

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL COMPLETE. Total: {elapsed/60:.1f} min")
    print(f"{'='*60}")

    return all_results


if __name__ == "__main__":
    run_all_phases()
