"""Robustness figure: CoBRA vs Raw-GBM (and personal z-score rule for event metrics) across simulation settings."""
import json, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
SET = [("base_s2026", "Reference"), ("seed7", "Replicate dataset 2"), ("seed99", "Replicate dataset 3"),
       ("signal_0.75", "Disease signal ×0.75"), ("signal_0.5", "Disease signal ×0.5"),
       ("noise_1.5", "Noise ×1.5"), ("noise_2.0", "Noise ×2"), ("missing_3.0", "Missing data ×3"),
       ("indvar_2.0", "Between-animal variation ×2"), ("drift_3.0", "Logger drift ×3"),
       ("cal_5", "Calibration 5 days"), ("cal_3", "Calibration 3 days")]
SET = [(t, n) for t, n in SET if os.path.exists(f"results/results_{t}.json")]
R = {t: json.load(open(f"results/results_{t}.json")) for t, _ in SET}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919"})
COL = {"cobra": "#257de0", "raw_gbm": "#f47230", "personal_z": "#8a8a8a"}
LAB = {"cobra": "CoBRA", "raw_gbm": "Raw-GBM", "personal_z": "Personal z-score rule"}
panels = [("hf1", "Health macro-F1", ["raw_gbm", "cobra"], None),
          ("early_frac", "Infections flagged early (%)", ["personal_z", "raw_gbm", "cobra"], 100),
          ("fa_per_100d", "False alarms / 100 animal-days", ["personal_z", "raw_gbm", "cobra"], None)]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.27 * len(SET) + 1.1), sharey=True)
y = list(range(len(SET)))[::-1]
for ax, (key, title, ms, scale) in zip(axes, panels):
    for yi, (t, _) in zip(y, SET):
        vals = []
        for m in ms:
            v = R[t][m][key]; v = v[0] if isinstance(v, list) else v
            vals.append(v * (scale or 1))
        ax.plot([min(vals), max(vals)], [yi, yi], color="#d9d9d9", lw=1.2, zorder=1)
        for m, v in zip(ms, vals):
            ax.scatter(v, yi, s=26, color=COL[m], edgecolor="white", linewidth=0.7, zorder=3,
                       label=LAB[m] if yi == y[0] else None)
    ax.set_title(title, fontsize=8, loc="left")
    ax.grid(axis="x", color="#ececec", lw=0.6); ax.set_axisbelow(True)
    if key == "fa_per_100d":
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20, 40]); ax.set_xticklabels(["2", "5", "10", "20", "40"])
        ax.minorticks_off(); ax.set_xlim(2, 45)
    if key == "hf1": ax.set_xlim(0.5, 1.0)
    if key == "early_frac": ax.set_xlim(0, 105)
axes[0].set_yticks(y); axes[0].set_yticklabels([n for _, n in SET])
for yy in [len(SET) - 3.5]:
    for ax in axes: ax.axhline(yy, color="#b3b3b3", lw=0.6, ls=(0, (3, 2)))
h, l = [], []
for ax in axes:
    hh, ll = ax.get_legend_handles_labels()
    for a, b in zip(hh, ll):
        if b not in l: h.append(a); l.append(b)
order = [l.index(x) for x in ["CoBRA", "Raw-GBM", "Personal z-score rule"] if x in l]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("/home/claude/journal/ms/figures/fig_robust.pdf", bbox_inches="tight")
fig.savefig("/home/claude/journal/ms/figures/fig_robust.png", dpi=170, bbox_inches="tight")
print("settings:", len(SET))
