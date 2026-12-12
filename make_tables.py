"""Generate all manuscript tables (LaTeX) directly from the JSON result files, so no number is copied by hand."""
import json, os, numpy as np
from scipy.stats import wilcoxon

RES = "results"; OUT = "/home/claude/journal/ms/tables"; os.makedirs(OUT, exist_ok=True)
L = lambda tag: json.load(open(f"{RES}/results_{tag}.json"))
have = lambda tag: os.path.exists(f"{RES}/results_{tag}.json")
f2 = lambda x: "---" if x is None else f"{x:.2f}"
f1 = lambda x: "---" if x is None else f"{x:.1f}"
pm = lambda v: "---" if v is None else f"{v[0]:.3f}$\\pm${v[1]:.3f}".replace("0.", ".", 2)

NAMES = [("fever", "Fever rule"), ("personal_z", "Personal z-score rule"), ("iforest", "Isolation Forest"),
         ("raw_mlp", "Raw-MLP"), ("raw_gbm", "Raw-GBM"), ("cobra_pop", "CoBRA-Pop."), ("cobra_nobeh", "CoBRA-No-beh."),
         ("cobra_notemp", "CoBRA-No-temp."), ("cobra", "\\textbf{CoBRA}"), ("cobra_oracle", "CoBRA-Oracle")]
MID = {"raw_mlp", "cobra_pop", "cobra_oracle"}   # rules drawn before these rows


def row(r):
    return " & ".join([pm(r["hf1"]), f2(r["sub_rec"]), f2(r["conf_rec"]), f2(r["early_frac"]),
                       f1(r["lead_med_h"]), f1(r["fa_per_100d"]), f2(r["conf_det"]), f1(r["conf_lat_med_h"])])


# ---------------- Table: parameters (static, documents the simulator) ----------------
open(f"{OUT}/tab_params.tex", "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Main parameters of WildVitals-Sim and their basis. Physiological values are nominal orders of magnitude, not species-validated values; all are configurable in the released code.}
\label{tab:params}
\small
\begin{tabular}{@{}p{4.9cm}p{4.9cm}p{5.2cm}@{}}
\toprule
Parameter & Value & Basis \\
\midrule
Animals & 16 each of pangolin, elephant, macaque & Heavily trafficked taxa with contrasting physiology \\
Duration; resolution & 40 days; 10-min windows & Typical rehabilitation stay; collar duty cycle \\
Accelerometer & 20-s burst at 10 Hz per window & Common biologging configuration \\
Nominal resting HR & 75 / 30 / 115 bpm & Order of magnitude per taxon \\
Nominal $T_b$ & 33.8 / 36.0 / 38.3\,\textdegree C & Low $T_b$ of pangolins; typical mammals \\
Between-animal variation & HR $\pm$12\%; $T_b$ $\pm$0.25\,\textdegree C (SD) & Individual differences \\
Subclinical phase & 2--4 days; $T_b$ up to +0.45\,\textdegree C; HR +2--10\% & Pre-clinical change \citep{allison2024} \\
Clinical phase & 3--6 days; fever +0.8--1.4\,\textdegree C; HR +18\%; activity reduced & Fever and lethargy \citep{allison2024,morelle2023} \\
Confinement & 4--10 h transport, then 2--5 days holding; pacing; +0.25\,\textdegree C; HR +13\% & Captivity stress \citep{mason2010} \\
Benign disturbances & About one per 4 days, 1--3 h & Confounders \\
Missing data & HR 10\%, $T_b$ 3\%, GPS 8\% & Sensor drop-outs \\
Temperature-logger drift & SD 0.012\,\textdegree C per day & Sensor ageing \\
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------- Main results table (reference dataset) ----------------
b = L("base_s2026")
open(f"{OUT}/val_behf1.tex", "w").write(f"${b['beh_f1'][0]:.3f}\\pm{b['beh_f1'][1]:.3f}$%")
lines = []
for m, nm in NAMES:
    if m not in b: continue
    if m in MID: lines.append("\\midrule")
    lines.append(f"{nm} & {row(b[m])} \\\\")
open(f"{OUT}/tab_main.tex", "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Leave-animals-out results on the reference dataset (mean $\pm$ SD over four folds). F1: health macro-F1; Sub-R and Conf-R: window recall of the subclinical and confinement states; Early: share of 31 infections flagged before clinical onset; Lead: median hours before onset; FA: false alarms per 100 animal-days; Conf-D: share of 25 confinement episodes detected; Lat.: median detection latency for confinement (h). Rules and the Isolation Forest output alarms rather than states, so window-level metrics do not apply.}
\label{tab:main}
\small
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Method & F1 & Sub-R & Conf-R & Early & Lead (h) & FA$\downarrow$ & Conf-D & Lat. (h) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------- Per-species table ----------------
SP = ["Pangolin", "Elephant", "Macaque"]
lines = []
for k, nm in enumerate(SP):
    c, r = b["cobra"]["species"][str(k)], b["raw_gbm"]["species"][str(k)]
    lines.append(f"{nm} & {c['n_inf']}/{c['n_conf']} & {c['hf1']:.2f} & {r['hf1']:.2f} & {c['sub_rec']:.2f} & {r['sub_rec']:.2f} & "
                 f"{c['early_frac']:.2f} & {r['early_frac']:.2f} & {c['lead_med_h']:.1f} & {r['lead_med_h']:.1f} & {c['fa_per_100d']:.1f} & {r['fa_per_100d']:.1f} \\\\")
open(f"{OUT}/tab_species.tex", "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Results by species on the reference dataset for CoBRA (C) and Raw-GBM (R). Inf./Conf.: number of infection and confinement episodes; other columns as in Table~\ref{tab:main}.}
\label{tab:species}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
& & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{Sub-R} & \multicolumn{2}{c}{Early} & \multicolumn{2}{c}{Lead (h)} & \multicolumn{2}{c}{FA$\downarrow$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}
Species & Inf./Conf. & C & R & C & R & C & R & C & R & C & R \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------- Replication across seeds ----------------
seeds = [t for t in ["base_s2026", "seed7", "seed99"] if have(t)]
if len(seeds) > 1:
    S = [L(t) for t in seeds]
    lines = []
    for m, nm in NAMES:
        if not all(m in s for s in S): continue
        if m in MID: lines.append("\\midrule")
        def ms(key, fmt):
            v = [s[m][key] for s in S if s[m][key] is not None]
            if not v: return "---"
            v = [x[0] if isinstance(x, list) else x for x in v]
            return f"{np.mean(v):{fmt}}$\\pm${np.std(v):{fmt}}"
        lines.append(f"{nm} & {ms('hf1','.3f')} & {ms('sub_rec','.2f')} & {ms('early_frac','.2f')} & {ms('lead_med_h','.1f')} & {ms('fa_per_100d','.1f')} & {ms('conf_det','.2f')} \\\\")
    ep = " ; ".join(f"{s['cobra']['n_inf']}/{s['cobra']['n_conf']}" for s in S)
    open(f"{OUT}/tab_seeds.tex", "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Replication across """ + str(len(seeds)) + r""" independently simulated datasets (mean $\pm$ SD over datasets; each dataset evaluated with four-fold leave-animals-out cross-validation). Infection/confinement episodes per dataset: """ + ep + r""". Columns as in Table~\ref{tab:main}.}
\label{tab:seeds}
\small
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & F1 & Sub-R & Early & Lead (h) & FA$\downarrow$ & Conf-D \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------- Sensitivity table ----------------
SENS = [("base_s2026", "Reference"), ("signal_0.75", "Disease signal $\\times$0.75"), ("signal_0.5", "Disease signal $\\times$0.5"),
        ("noise_1.5", "Noise $\\times$1.5"), ("noise_2.0", "Noise $\\times$2"), ("missing_3.0", "Missing data $\\times$3"),
        ("indvar_2.0", "Between-animal variation $\\times$2"), ("drift_3.0", "Logger drift $\\times$3"),
        ("cal_5", "Calibration 5 days"), ("cal_3", "Calibration 3 days")]
lines = []
for tag, nm in SENS:
    if not have(tag): continue
    s = L(tag); c, r, z = s["cobra"], s["raw_gbm"], s["personal_z"]
    lines.append(f"{nm} & {c['hf1'][0]:.2f} & {r['hf1'][0]:.2f} & {c['sub_rec']:.2f} & {r['sub_rec']:.2f} & {c['early_frac']:.2f} & {r['early_frac']:.2f} & {z['early_frac']:.2f} & "
                 f"{c['lead_med_h']:.0f} & {r['lead_med_h']:.0f} & {c['fa_per_100d']:.1f} & {r['fa_per_100d']:.1f} & {z['fa_per_100d']:.1f} & {c['conf_det']:.2f} & {r['conf_det']:.2f} \\\\")
open(f"{OUT}/tab_sens.tex", "w").write(r"""\begin{table}[!htbp]
\centering
\caption{Sensitivity to simulation settings, changing one factor at a time from the reference dataset (same random seed). C: CoBRA; R: Raw-GBM; Z: personal z-score rule. Columns as in Table~\ref{tab:main}.}
\label{tab:sens}
\small
\setlength{\tabcolsep}{2.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccccccccccc@{}}
\toprule
& \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{Sub-R} & \multicolumn{3}{c}{Early} & \multicolumn{2}{c}{Lead (h)} & \multicolumn{3}{c}{FA$\downarrow$} & \multicolumn{2}{c}{Conf-D} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}\cmidrule(l){14-15}
Setting & C & R & C & R & C & R & Z & C & R & C & R & Z & C & R \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------- Statistics ----------------
tags = [t for t, _ in SENS if have(t)] + [t for t in ["seed7", "seed99"] if have(t)]
c = np.concatenate([L(t)["cobra"]["hf1_folds"] for t in tags]); r = np.concatenate([L(t)["raw_gbm"]["hf1_folds"] for t in tags])
st = dict(n_pairs=int(len(c)), n_settings=len(tags), cobra_better=int((c > r).sum()), mean_diff=float((c - r).mean()),
          min_diff=float((c - r).min()), p=float(wilcoxon(c, r).pvalue) if len(c) > 5 else None,
          cobra_f1_range=[float(min(L(t)["cobra"]["hf1"][0] for t in tags)), float(max(L(t)["cobra"]["hf1"][0] for t in tags))],
          raw_f1_range=[float(min(L(t)["raw_gbm"]["hf1"][0] for t in tags)), float(max(L(t)["raw_gbm"]["hf1"][0] for t in tags))])
json.dump(st, open(f"{RES}/stats.json", "w"), indent=1)
print(json.dumps(st, indent=1))
