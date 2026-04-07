"""
Main experiment runner (v2 — revised).

Experiment phases:
1. Key conditions experiment (13 conditions × 3 scenarios)
2. Full factorial (243 conditions × 3 scenarios, reduced rounds)
3. Overthinking paradox experiment (natural vs forced-S2)
4. IGT validation (Iowa Gambling Task behavioral comparison)
5. Interaction & reversal analysis
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig, KEY_CONDITIONS, generate_full_conditions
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


def phase1_key_conditions():
    print("=" * 70)
    print("PHASE 1: Key Conditions (13 × 3 scenarios)")
    print("=" * 70)

    config = ExperimentConfig(
        n_agents=500, n_rounds_per_scenario=100,
        n_repetitions=30, random_seed=42
    )
    output_dir = os.path.join(BASE_DIR, "results", "key_conditions")
    return run_full_experiment(KEY_CONDITIONS, config, output_dir)


def phase2_full_factorial():
    print("\n" + "=" * 70)
    print("PHASE 2: Full Factorial (243 × 3 scenarios)")
    print("=" * 70)

    config = ExperimentConfig(
        n_agents=500, n_rounds_per_scenario=30,
        n_repetitions=20, random_seed=42
    )
    output_dir = os.path.join(BASE_DIR, "results", "full_factorial")
    return run_full_experiment(
        generate_full_conditions(), config, output_dir
    )


def phase3_overthinking():
    print("\n" + "=" * 70)
    print("PHASE 3: Overthinking Paradox Experiment")
    print("=" * 70)

    config = ExperimentConfig(
        n_agents=300, n_rounds_per_scenario=50,
        n_repetitions=20, random_seed=42
    )

    test_conditions = [
        KEY_CONDITIONS[0],   # Baseline
        KEY_CONDITIONS[1],   # S1-favoring
        KEY_CONDITIONS[4],   # S2-favoring
        KEY_CONDITIONS[7],   # Interaction: high pressure + novel + high stakes
    ]

    output_dir = os.path.join(BASE_DIR, "results", "overthinking")
    os.makedirs(output_dir, exist_ok=True)

    results = {}
    for scenario in config.scenarios:
        print(f"\n  {scenario.upper()}")
        ot_results = run_overthinking_experiment(
            scenario, test_conditions, config, show_progress=True
        )
        results[scenario] = ot_results

        for mode in ["natural", "forced_s2"]:
            path = os.path.join(output_dir, f"{scenario}_{mode}.csv")
            ot_results[mode].to_csv(path, index=False)

        # Analyze
        analysis = analyze_overthinking(
            ot_results["natural"], ot_results["forced_s2"]
        )
        print(f"    Overthinking detected: {analysis['overthinking_detected']}")
        print(f"    Quality cost: {analysis['quality_cost']:.4f}")
        print(f"    d = {analysis['quality_difference_d']:.3f}, "
              f"BF = {analysis['bayes_factor']:.2f}")

        with open(os.path.join(output_dir, f"{scenario}_analysis.json"), "w") as f:
            json.dump(analysis, f, indent=2, default=str)

    return results


def phase4_igt_validation():
    print("\n" + "=" * 70)
    print("PHASE 4: Iowa Gambling Task Validation")
    print("=" * 70)

    config = ExperimentConfig(
        n_agents=1000, n_rounds_per_scenario=100,
        n_repetitions=1, random_seed=42
    )

    output_dir = os.path.join(BASE_DIR, "results", "igt")
    os.makedirs(output_dir, exist_ok=True)

    df = run_igt_validation(config, show_progress=True)
    df.to_csv(os.path.join(output_dir, "igt_results.csv"), index=False)

    analysis = analyze_igt_validation(df)
    print(f"  Early advantageous rate: {analysis['early_advantageous_rate']:.3f}")
    print(f"  Late advantageous rate: {analysis['late_advantageous_rate']:.3f}")
    print(f"  Learning effect d: {analysis['learning_effect_d']:.3f}")
    print(f"  BF: {analysis['learning_bayes_factor']:.2f}")
    print(f"  Consistent with Bechara: {analysis['consistent_with_bechara']}")

    with open(os.path.join(output_dir, "igt_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    return df, analysis


def phase5_deep_analysis(results: dict):
    print("\n" + "=" * 70)
    print("PHASE 5: Interaction Effects & Reversal Detection")
    print("=" * 70)

    output_dir = os.path.join(BASE_DIR, "results", "deep_analysis")
    os.makedirs(output_dir, exist_ok=True)

    all_findings = {}

    for scenario, df in results.items():
        print(f"\n--- {scenario.upper()} ---")

        # Interaction effects
        interactions = compute_interaction_effects(df)
        sig_interactions = interactions[interactions["significant"]] if len(interactions) > 0 else pd.DataFrame()
        print(f"  Significant interactions: {len(sig_interactions)}/{len(interactions)}")
        if len(sig_interactions) > 0:
            for _, row in sig_interactions.iterrows():
                print(f"    {row['var1']} × {row['var2']}: "
                      f"magnitude = {row['interaction_magnitude']:.4f}")

        interactions.to_csv(
            os.path.join(output_dir, f"{scenario}_interactions.csv"), index=False
        )

        # Reversal detection
        reversals = detect_reversals(df)
        print(f"  Reversals detected: {len(reversals)}")
        for rev in reversals[:5]:  # Top 5
            print(f"    {rev['target_variable']}: expected {rev['expected_direction']}, "
                  f"got {rev['observed_direction']} when {rev['context_variable']}={rev['context_level']} "
                  f"(d={rev['cohens_d']:.3f}, BF={rev['bayes_factor']:.2f})")

        with open(os.path.join(output_dir, f"{scenario}_reversals.json"), "w") as f:
            json.dump(reversals, f, indent=2, default=str)

        # Dominance summary
        summary = compute_dominance_summary(df)
        print(f"  S1 rate: {summary['system1_dominance_rate']:.3f} "
              f"[{summary['s1_rate_ci'][0]:.3f}, {summary['s1_rate_ci'][1]:.3f}]")
        print(f"  n_effective: {summary['n_effective']:.0f} / {summary['n_total']}")

        # Sensitivity
        for param in ["time_pressure", "emotional_intensity", "novelty"]:
            sa = sensitivity_analysis(df, param)
            status = "OK" if sa["consistent_conclusion"] else "INCONSISTENT"
            print(f"  Sensitivity ({param}): {status}")

        # Convergence
        conv = convergence_check(df, "alpha")
        print(f"  Converged: {conv['converged']}")

        all_findings[scenario] = {
            "summary": summary,
            "n_sig_interactions": len(sig_interactions),
            "n_reversals": len(reversals),
            "converged": conv["converged"],
        }

    with open(os.path.join(output_dir, "findings_summary.json"), "w") as f:
        json.dump(all_findings, f, indent=2, default=str)

    return all_findings


def main():
    start = time.time()

    # Phase 1
    key_results = phase1_key_conditions()

    # Phase 2
    full_results = phase2_full_factorial()

    # Phase 3
    phase3_overthinking()

    # Phase 4
    phase4_igt_validation()

    # Phase 5 (use full factorial for deepest analysis)
    phase5_deep_analysis(full_results)

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"ALL PHASES COMPLETE. Total: {elapsed/60:.1f} min")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
