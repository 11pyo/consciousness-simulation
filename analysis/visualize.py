"""
Publication-quality visualization (v2 — revised).

Added:
- Fig 6: Interaction effect heatmaps
- Fig 7: Overthinking paradox comparison
- Fig 8: IGT validation learning curves
- Fig 9: Reversal phenomenon spotlight
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import bootstrap_ci, cohens_d, compute_interaction_effects

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.labelsize": 11,
    "axes.titlesize": 12, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
})

C = {
    "s1": "#E74C3C", "s2": "#2980B9", "neutral": "#95A5A6",
    "economic": "#E67E22", "social": "#27AE60", "survival": "#8E44AD",
}


def fig1_dominance_heatmap(results, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for idx, (sc, df) in enumerate(results.items()):
        ax = axes[idx]
        dc = df.copy()
        dc["tp_bin"] = pd.cut(dc["time_pressure"], 5, labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
        dc["ei_bin"] = pd.cut(dc["emotional_intensity"], 5, labels=["0-.2",".2-.4",".4-.6",".6-.8",".8-1"])
        pivot = dc.groupby(["tp_bin","ei_bin"])["alpha"].mean().unstack()
        sns.heatmap(pivot, ax=ax, cmap="RdBu_r", center=0.5, vmin=0.3, vmax=0.7,
                    annot=True, fmt=".2f", cbar_kws={"label":"S1 Weight (α)"}, linewidths=0.5)
        ax.set_title(f"{sc.capitalize()}", fontweight="bold")
        ax.set_xlabel("Emotional Intensity"); ax.set_ylabel("Time Pressure"); ax.invert_yaxis()
    fig.suptitle("System 1 Dominance: Time Pressure × Emotional Intensity", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig1_dominance_heatmap.png")); plt.close()


def fig2_quality_comparison(results, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for idx, (sc, df) in enumerate(results.items()):
        ax = axes[idx]
        s1q = df[df["dominant_system"]==1]["quality"]
        s2q = df[df["dominant_system"]==2]["quality"]
        data = pd.DataFrame({"Quality": pd.concat([s1q,s2q]),
                             "System": ["System 1"]*len(s1q)+["System 2"]*len(s2q)})
        sns.violinplot(data=data, x="System", y="Quality", ax=ax,
                       palette=[C["s1"],C["s2"]], inner="box", cut=0)
        d = cohens_d(s1q.values, s2q.values)
        ax.set_title(f"{sc.capitalize()}\n(d = {d:.2f})", fontweight="bold")
        ax.set_ylim(-0.05,1.05); ax.set_xlabel("")
    fig.suptitle("Decision Quality by Dominant System", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig2_quality_comparison.png")); plt.close()


def fig3_condition_effects(results, out):
    conds = ["time_pressure","emotional_intensity","novelty","cognitive_load","stakes"]
    labels = ["Time\nPressure","Emotional\nIntensity","Novelty","Cognitive\nLoad","Stakes"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for idx, (sc, df) in enumerate(results.items()):
        ax = axes[idx]
        effects = []
        for cv in conds:
            med = df[cv].median()
            lo = df[df[cv]<=med]["alpha"].values
            hi = df[df[cv]>med]["alpha"].values
            effects.append(cohens_d(hi, lo))
        colors = [C["s1"] if e>0 else C["s2"] for e in effects]
        ax.barh(range(len(conds)), effects, color=colors, alpha=0.8, edgecolor="white")
        ax.set_yticks(range(len(conds))); ax.set_yticklabels(labels)
        ax.set_xlabel("Cohen's d"); ax.axvline(0,color="black",lw=0.8)
        ax.set_title(f"{sc.capitalize()}", fontweight="bold")
        for th in [0.2,0.5,0.8]:
            ax.axvline(th,color="gray",ls=":",alpha=0.4); ax.axvline(-th,color="gray",ls=":",alpha=0.4)
    fig.suptitle("Condition Effects on S1 Dominance", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig3_condition_effects.png")); plt.close()


def fig4_resource_rational(results, out):
    """Fig 4: Resource-rational cost-benefit and S2 engagement."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for idx, (sc, df) in enumerate(results.items()):
        ax = axes[idx]
        if "s2_cost" in df.columns and "s2_benefit" in df.columns:
            by_round = df.groupby("round").agg(
                cost=("s2_cost","mean"), benefit=("s2_benefit","mean"),
                alpha=("alpha","mean")).reset_index()
            step = max(1, len(by_round)//100)
            br = by_round.iloc[::step]
            ax.plot(br["round"], br["cost"], color=C["s1"], lw=1.5, label="S2 Cost")
            ax.plot(br["round"], br["benefit"], color=C["s2"], lw=1.5, label="S2 Benefit")
            ax.fill_between(br["round"], br["cost"], br["benefit"],
                           where=br["benefit"]>br["cost"], alpha=0.15, color=C["s2"])
            ax.fill_between(br["round"], br["cost"], br["benefit"],
                           where=br["cost"]>=br["benefit"], alpha=0.15, color=C["s1"])
            ax.legend(loc="upper right")
        ax.set_xlabel("Decision Round"); ax.set_ylabel("Cost / Benefit")
        ax.set_title(f"{sc.capitalize()}", fontweight="bold")
    fig.suptitle("Resource-Rational S2 Engagement: Cost vs Benefit", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig4_resource_rational.png")); plt.close()


def fig5_cross_scenario(results, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    scenarios = list(results.keys())
    # A: S1 dominance rate
    ax = axes[0]
    rates, cis = [], []
    for s in scenarios:
        df = results[s]
        vals = (df["dominant_system"]==1).astype(float).values
        est,lo,hi = bootstrap_ci(vals)
        rates.append(est); cis.append((est-lo, hi-est))
    ci_arr = np.array(cis).T
    colors = [C.get(s, C["neutral"]) for s in scenarios]
    ax.bar(scenarios, rates, yerr=ci_arr, color=colors, alpha=0.8, capsize=5)
    ax.axhline(0.5, color="black", ls="--", alpha=0.5)
    ax.set_ylabel("S1 Dominance Rate"); ax.set_title("(A) Dominance", fontweight="bold"); ax.set_ylim(0,1)
    # B: Quality
    ax = axes[1]; x = np.arange(len(scenarios)); w = 0.35
    s1q = [results[s][results[s]["dominant_system"]==1]["quality"].mean() for s in scenarios]
    s2q = [results[s][results[s]["dominant_system"]==2]["quality"].mean() for s in scenarios]
    ax.bar(x-w/2, s1q, w, label="S1", color=C["s1"], alpha=0.8)
    ax.bar(x+w/2, s2q, w, label="S2", color=C["s2"], alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(scenarios); ax.legend()
    ax.set_ylabel("Mean Quality"); ax.set_title("(B) Quality", fontweight="bold"); ax.set_ylim(0,1)
    # C: Response time
    ax = axes[2]
    s1t = [results[s][results[s]["dominant_system"]==1]["response_time"].mean() for s in scenarios]
    s2t = [results[s][results[s]["dominant_system"]==2]["response_time"].mean() for s in scenarios]
    ax.bar(x-w/2, s1t, w, label="S1", color=C["s1"], alpha=0.8)
    ax.bar(x+w/2, s2t, w, label="S2", color=C["s2"], alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(scenarios); ax.legend()
    ax.set_ylabel("Response Time (s)"); ax.set_title("(C) Speed", fontweight="bold")
    fig.suptitle("Cross-Scenario Summary", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig5_cross_scenario.png")); plt.close()


def _quick_interaction_effects(df):
    """Fast interaction effects for visualization (no bootstrap)."""
    from itertools import combinations
    condition_vars = ["time_pressure","emotional_intensity","novelty","cognitive_load","stakes"]
    results = []
    for var1, var2 in combinations(condition_vars, 2):
        if var1 not in df.columns or var2 not in df.columns:
            continue
        med1, med2 = df[var1].median(), df[var2].median()
        ll = df[(df[var1]<=med1)&(df[var2]<=med2)]["alpha"].values
        lh = df[(df[var1]<=med1)&(df[var2]>med2)]["alpha"].values
        hl = df[(df[var1]>med1)&(df[var2]<=med2)]["alpha"].values
        hh = df[(df[var1]>med1)&(df[var2]>med2)]["alpha"].values
        if min(len(ll),len(lh),len(hl),len(hh)) < 10:
            continue
        interaction = (np.mean(hh)-np.mean(lh)) - (np.mean(hl)-np.mean(ll))
        # Use SE-based significance (faster than bootstrap)
        n = min(len(ll),len(lh),len(hl),len(hh))
        se = np.sqrt(np.var(hh)/len(hh)+np.var(lh)/len(lh)+np.var(hl)/len(hl)+np.var(ll)/len(ll))
        significant = abs(interaction) > 1.96 * se if se > 0 else False
        results.append({"var1":var1,"var2":var2,"interaction_magnitude":float(interaction),"significant":significant})
    return pd.DataFrame(results)

def fig6_interactions(results, out):
    """Fig 6: Significant interaction effects (fast SE-based)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for idx, (sc, df) in enumerate(results.items()):
        ax = axes[idx]
        inters = _quick_interaction_effects(df)
        if len(inters) == 0:
            ax.text(0.5,0.5,"No data",ha="center",va="center",transform=ax.transAxes)
            continue
        # Plot interaction magnitudes
        inters_sorted = inters.sort_values("interaction_magnitude", key=abs, ascending=True)
        labels = [f"{r['var1'][:4]}×{r['var2'][:4]}" for _,r in inters_sorted.iterrows()]
        mags = inters_sorted["interaction_magnitude"].values
        sigs = inters_sorted["significant"].values
        colors_list = [C["s1"] if s else C["neutral"] for s in sigs]
        ax.barh(range(len(labels)), mags, color=colors_list, alpha=0.8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Interaction Magnitude")
        ax.set_title(f"{sc.capitalize()}", fontweight="bold")
    fig.suptitle("2-Way Interaction Effects (red = significant)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig6_interactions.png")); plt.close()


def fig7_overthinking(out, base_dir=None):
    """Fig 7: Overthinking paradox — natural vs forced S2."""
    if base_dir:
        ot_dir = os.path.join(base_dir, "results", "overthinking")
    else:
        ot_dir = os.path.join(os.path.dirname(out), "results", "overthinking")
    if not os.path.exists(ot_dir):
        print("  No overthinking data found, skipping fig7")
        return

    scenarios = ["economic", "social", "survival"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    for idx, sc in enumerate(scenarios):
        ax = axes[idx]
        nat_path = os.path.join(ot_dir, f"{sc}_natural.csv")
        forced_path = os.path.join(ot_dir, f"{sc}_forced_s2.csv")
        if not os.path.exists(nat_path):
            continue
        nat = pd.read_csv(nat_path); forced = pd.read_csv(forced_path)
        nq, nlo, nhi = bootstrap_ci(nat["quality"].values)
        fq, flo, fhi = bootstrap_ci(forced["quality"].values)

        ax.bar(["Natural","Forced S2"], [nq, fq],
               yerr=[[nq-nlo, fq-flo],[nhi-nq, fhi-fq]],
               color=[C["neutral"], C["s2"]], alpha=0.8, capsize=5)
        d = cohens_d(forced["quality"].values, nat["quality"].values)
        ax.set_title(f"{sc.capitalize()}\n(d = {d:.2f})", fontweight="bold")
        ax.set_ylabel("Decision Quality"); ax.set_ylim(0, 1)

        if fq < nq:
            ax.annotate("Overthinking\ndetected", xy=(1, fq), fontsize=8,
                        color=C["s1"], ha="center", va="bottom")

    fig.suptitle("Overthinking Paradox: Natural vs Forced System 2", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig7_overthinking.png")); plt.close()


def fig8_igt(out, base_dir=None):
    """Fig 8: IGT validation learning curve."""
    if base_dir:
        igt_path = os.path.join(base_dir, "results", "igt", "igt_results.csv")
    else:
        igt_path = os.path.join(os.path.dirname(out), "results", "igt", "igt_results.csv")
    if not os.path.exists(igt_path):
        print("  No IGT data, skipping fig8")
        return

    df = pd.read_csv(igt_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel A: Advantageous deck choice rate over blocks
    blocks = [(0,20),(20,40),(40,60),(60,80),(80,100)]
    rates, errs_lo, errs_hi = [], [], []
    for s, e in blocks:
        bd = df[(df["round"]>=s)&(df["round"]<e)]
        if len(bd) > 0 and "chose_advantageous" in bd.columns:
            est, lo, hi = bootstrap_ci(bd["chose_advantageous"].values.astype(float))
            rates.append(est); errs_lo.append(est-lo); errs_hi.append(hi-est)
        else:
            rates.append(0); errs_lo.append(0); errs_hi.append(0)

    x = range(len(blocks))
    ax1.bar(x, rates, yerr=[errs_lo, errs_hi], color=C["s2"], alpha=0.8, capsize=4)
    ax1.set_xticks(x); ax1.set_xticklabels([f"{s}-{e}" for s,e in blocks])
    ax1.set_xlabel("Trial Block"); ax1.set_ylabel("Advantageous Deck Rate")
    ax1.set_title("(A) IGT Learning Curve", fontweight="bold")
    ax1.axhline(0.5, color="gray", ls="--", alpha=0.5)
    ax1.set_ylim(0, 1)

    # Panel B: Alpha (S1 weight) over trials
    by_round = df.groupby("round")["alpha"].agg(["mean","std"]).reset_index()
    ax2.fill_between(by_round["round"],
                     by_round["mean"]-by_round["std"],
                     by_round["mean"]+by_round["std"],
                     alpha=0.2, color=C["s1"])
    ax2.plot(by_round["round"], by_round["mean"], color=C["s1"], lw=1.5)
    ax2.axhline(0.5, color="gray", ls="--", alpha=0.5)
    ax2.set_xlabel("Trial"); ax2.set_ylabel("S1 Weight (α)")
    ax2.set_title("(B) System Balance During IGT", fontweight="bold")

    fig.suptitle("Iowa Gambling Task Validation", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(os.path.join(out, "fig8_igt_validation.png")); plt.close()


def generate_all_figures(base_dir: str):
    figures_dir = os.path.join(base_dir, "paper", "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Load key/full results
    for subdir in ["key_conditions", "factorial"]:
        results_dir = os.path.join(base_dir, "results", subdir)
        if not os.path.exists(results_dir):
            continue
        results = {}
        for sc in ["economic","social","survival"]:
            path = os.path.join(results_dir, f"{sc}_results.csv")
            if os.path.exists(path):
                results[sc] = pd.read_csv(path)
                print(f"  Loaded {sc} ({subdir}): {len(results[sc])} records")

        if not results:
            continue

        sub_figures = os.path.join(figures_dir, subdir)
        os.makedirs(sub_figures, exist_ok=True)
        print(f"\nGenerating figures for {subdir}...")
        fig1_dominance_heatmap(results, sub_figures)
        fig2_quality_comparison(results, sub_figures)
        fig3_condition_effects(results, sub_figures)
        fig4_resource_rational(results, sub_figures)
        fig5_cross_scenario(results, sub_figures)
        fig6_interactions(results, sub_figures)

    # Overthinking & IGT (use base figures dir)
    fig7_overthinking(figures_dir, base_dir=base_dir)
    fig8_igt(figures_dir, base_dir=base_dir)

    print(f"\nAll figures saved to {figures_dir}")


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    generate_all_figures(base)
