"""Generate only the remaining missing figures."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import bootstrap_ci, cohens_d

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.labelsize": 11,
    "axes.titlesize": 12, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
})
C = {"s1": "#E74C3C", "s2": "#2980B9", "neutral": "#95A5A6",
     "economic": "#E67E22", "social": "#27AE60", "survival": "#8E44AD"}

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# === Fig 5 for factorial (sampled) ===
print("Loading factorial data (sampled)...")
fact_dir = os.path.join(BASE, "results", "factorial")
fig_dir = os.path.join(BASE, "paper", "figures", "factorial")
os.makedirs(fig_dir, exist_ok=True)

results = {}
for sc in ["economic","social","survival"]:
    path = os.path.join(fact_dir, f"{sc}_results.csv")
    df = pd.read_csv(path)
    # Sample 100k for memory
    results[sc] = df.sample(n=min(100000, len(df)), random_state=42)
    print(f"  {sc}: sampled {len(results[sc])} from {len(df)}")

# Fig5: Cross-scenario
print("Generating factorial fig5...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
scenarios = list(results.keys())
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

ax = axes[1]; x = np.arange(len(scenarios)); w = 0.35
s1q = [results[s][results[s]["dominant_system"]==1]["quality"].mean() for s in scenarios]
s2q = [results[s][results[s]["dominant_system"]==2]["quality"].mean() for s in scenarios]
ax.bar(x-w/2, s1q, w, label="S1", color=C["s1"], alpha=0.8)
ax.bar(x+w/2, s2q, w, label="S2", color=C["s2"], alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(scenarios); ax.legend()
ax.set_ylabel("Mean Quality"); ax.set_title("(B) Quality", fontweight="bold"); ax.set_ylim(0,1)

ax = axes[2]
s1t = [results[s][results[s]["dominant_system"]==1]["response_time"].mean() for s in scenarios]
s2t = [results[s][results[s]["dominant_system"]==2]["response_time"].mean() for s in scenarios]
ax.bar(x-w/2, s1t, w, label="S1", color=C["s1"], alpha=0.8)
ax.bar(x+w/2, s2t, w, label="S2", color=C["s2"], alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(scenarios); ax.legend()
ax.set_ylabel("Response Time (s)"); ax.set_title("(C) Speed", fontweight="bold")
fig.suptitle("Cross-Scenario Summary (Factorial)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig5_cross_scenario.png")); plt.close()
print("  fig5 done")

# Fig6: Interactions (fast SE-based)
print("Generating factorial fig6...")
from itertools import combinations
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for idx, (sc, df) in enumerate(results.items()):
    ax = axes[idx]
    condition_vars = ["time_pressure","emotional_intensity","novelty","cognitive_load","stakes"]
    inters = []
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
        se = np.sqrt(np.var(hh)/len(hh)+np.var(lh)/len(lh)+np.var(hl)/len(hl)+np.var(ll)/len(ll))
        sig = abs(interaction) > 1.96 * se if se > 0 else False
        inters.append({"var1":var1,"var2":var2,"interaction_magnitude":interaction,"significant":sig})

    if inters:
        idf = pd.DataFrame(inters).sort_values("interaction_magnitude", key=abs, ascending=True)
        labels = [f"{r['var1'][:4]}×{r['var2'][:4]}" for _,r in idf.iterrows()]
        mags = idf["interaction_magnitude"].values
        sigs = idf["significant"].values
        colors_list = [C["s1"] if s else C["neutral"] for s in sigs]
        ax.barh(range(len(labels)), mags, color=colors_list, alpha=0.8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Interaction Magnitude")
    ax.set_title(f"{sc.capitalize()}", fontweight="bold")
fig.suptitle("2-Way Interaction Effects (red = significant)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig6_interactions.png")); plt.close()
print("  fig6 done")
del results  # Free memory

# === Fig 7: Overthinking ===
print("Generating fig7 (overthinking)...")
ot_dir = os.path.join(BASE, "results", "overthinking")
main_fig_dir = os.path.join(BASE, "paper", "figures")
scenarios = ["economic", "social", "survival"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
for idx, sc in enumerate(scenarios):
    ax = axes[idx]
    nat = pd.read_csv(os.path.join(ot_dir, f"{sc}_natural.csv"))
    forced = pd.read_csv(os.path.join(ot_dir, f"{sc}_forced_s2.csv"))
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
plt.tight_layout(); fig.savefig(os.path.join(main_fig_dir, "fig7_overthinking.png")); plt.close()
print("  fig7 done")

# === Fig 8: IGT ===
print("Generating fig8 (IGT)...")
igt_df = pd.read_csv(os.path.join(BASE, "results", "igt", "igt_results.csv"))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
blocks = [(0,20),(20,40),(40,60),(60,80),(80,100)]
rates, errs_lo, errs_hi = [], [], []
for s, e in blocks:
    bd = igt_df[(igt_df["round"]>=s)&(igt_df["round"]<e)]
    if len(bd) > 0 and "chose_advantageous" in bd.columns:
        est, lo, hi = bootstrap_ci(bd["chose_advantageous"].values.astype(float))
        rates.append(est); errs_lo.append(est-lo); errs_hi.append(hi-est)
    else:
        rates.append(0); errs_lo.append(0); errs_hi.append(0)
xb = range(len(blocks))
ax1.bar(xb, rates, yerr=[errs_lo, errs_hi], color=C["s2"], alpha=0.8, capsize=4)
ax1.set_xticks(xb); ax1.set_xticklabels([f"{s}-{e}" for s,e in blocks])
ax1.set_xlabel("Trial Block"); ax1.set_ylabel("Advantageous Deck Rate")
ax1.set_title("(A) IGT Learning Curve", fontweight="bold")
ax1.axhline(0.5, color="gray", ls="--", alpha=0.5); ax1.set_ylim(0, 1)

by_round = igt_df.groupby("round")["alpha"].agg(["mean","std"]).reset_index()
ax2.fill_between(by_round["round"], by_round["mean"]-by_round["std"],
                 by_round["mean"]+by_round["std"], alpha=0.2, color=C["s1"])
ax2.plot(by_round["round"], by_round["mean"], color=C["s1"], lw=1.5)
ax2.axhline(0.5, color="gray", ls="--", alpha=0.5)
ax2.set_xlabel("Trial"); ax2.set_ylabel("S1 Weight (α)")
ax2.set_title("(B) System Balance During IGT", fontweight="bold")
fig.suptitle("Iowa Gambling Task Validation", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout(); fig.savefig(os.path.join(main_fig_dir, "fig8_igt_validation.png")); plt.close()
print("  fig8 done")

print("\nAll remaining figures generated!")
