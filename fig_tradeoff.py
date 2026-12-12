import json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
s = json.load(open("results/results_base_s2026.json"))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919"})
C = {"cobra": ("#257de0", "CoBRA"), "raw_gbm": ("#f47230", "Raw-GBM")}
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
for m, (col, lab) in C.items():
    sw = s[m]["sweep"]; th = sorted(sw, key=float)
    fa = [max(sw[t]["fa_per_100d"], 0.2) for t in th]
    early = [100 * sw[t]["early_frac"] for t in th]; lead = [sw[t]["lead_med_h"] for t in th]
    ax[0].plot(fa, early, "-o", color=col, ms=4, lw=1.5, label=lab, mec="white", mew=0.8)
    ax[1].plot(fa, lead, "-o", color=col, ms=4, lw=1.5, mec="white", mew=0.8)
    t0 = "0.5" if m != "iforest" else "0.9"
    ax[0].plot(max(sw[t0]["fa_per_100d"], 0.2), 100 * sw[t0]["early_frac"], "o", ms=8, mfc="none", mec=col, mew=1.4)
    ax[1].plot(max(sw[t0]["fa_per_100d"], 0.2), sw[t0]["lead_med_h"], "o", ms=8, mfc="none", mec=col, mew=1.4)
for a in ax:
    a.set_xscale("log"); a.set_xlabel("False alarms per 100 animal-days (log scale)")
    a.grid(axis="y", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
ax[0].set_ylabel("Infections flagged before onset (%)"); ax[0].set_ylim(0, 105)
ax[1].set_ylabel("Median lead time before onset (h)"); ax[1].axhline(0, color="#666666", lw=0.6)
ax[0].legend(frameon=False, loc="lower right")
ax[0].set_title("a", loc="left", fontweight="bold"); ax[1].set_title("b", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig("/home/claude/journal/ms/figures/fig_tradeoff.pdf", bbox_inches="tight"); fig.savefig("/home/claude/journal/ms/figures/fig_tradeoff.png", dpi=170, bbox_inches="tight")
