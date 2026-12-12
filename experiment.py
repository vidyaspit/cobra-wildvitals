"""CoBRA: Conditioned Behaviour-Residual Analysis for wildlife health monitoring.
Leave-animals-out 4-fold CV, baselines and ablations."""
import numpy as np, pandas as pd, json, time, pickle, sys, os
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, recall_score

DATA = os.environ.get("DATA_DIR", "data")
D = dict(np.load(f"{DATA}/windows.npz")); IMU = np.load(f"{DATA}/imu_feats.npy")
EV = json.load(open(f"{DATA}/events.json"))
WPD = 144
CAL = int(float(os.environ.get("CAL_DAYS", 7)) * WPD)   # calibration length used to fit personal baselines
EVAL0 = 7 * WPD                                          # evaluation always starts on day 7, whatever CAL is
n = len(D["win"]); hour = (D["win"] % WPD) / 6.0
hs, hc = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
SPOH = np.eye(3)[D["species"]]
animals = np.unique(D["animal"])
day = D["win"] // WPD
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def hgb(**kw):
    return HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced", random_state=SEED, **kw)


def roll(x, w, fn="mean"):
    s = pd.Series(x)
    r = s.rolling(w, min_periods=1)
    return getattr(r, fn)().to_numpy()


# ---------------- Stage 1: behaviour recognition -----------------
XB = np.column_stack([IMU, np.log1p(D["disp"]), hs, hc])


def behaviour_probs(tr_an, te_an):
    """Out-of-fold behaviour posteriors for training animals, model posteriors for test animals."""
    P = np.zeros((n, 5))
    tr = np.isin(D["animal"], tr_an)
    inner = GroupKFold(3)
    idx_tr = np.where(tr)[0]
    for a, b in inner.split(idx_tr, groups=D["animal"][idx_tr]):
        m = hgb().fit(XB[idx_tr[a]], D["beh"][idx_tr[a]])
        P[idx_tr[b]] = m.predict_proba(XB[idx_tr[b]])
    m = hgb().fit(XB[tr], D["beh"][tr])
    te = np.isin(D["animal"], te_an)
    t0 = time.time(); P[te] = m.predict_proba(XB[te]); lat = (time.time() - t0) / te.sum()
    return P, m, lat


# ---------------- Stage 2+3: residuals and context -----------------
def animal_features(a, P, mode):
    """mode: 'cobra' | 'nobeh' (personal, no behaviour conditioning) | 'pop' (handled outside) | 'notemp'."""
    i = np.where(D["animal"] == a)[0]
    p = P[i]; pb = p.argmax(1); oh = np.eye(5)[pb]
    lag = np.zeros(len(i)); e = 0
    act = p[:, 2] + p[:, 4]
    for k in range(len(i)):
        e = 0.6 * e + 0.4 * act[k]; lag[k] = e
    ta = D["ta"][i]
    if mode == "nobeh":
        Z = np.column_stack([hs[i], hc[i], ta])
    else:
        Z = np.column_stack([p, hs[i], hc[i], ta, lag])
    cal = np.arange(len(i)) < CAL
    out = {}
    for sig in ["hr", "tb"]:
        y = D[sig][i]; ok = cal & ~np.isnan(y)
        r = Ridge(alpha=1.0).fit(Z[ok], y[ok])
        res = y - r.predict(Z); sd = np.nanstd(res[ok]) + 1e-6
        out["z" + sig] = res / sd
    vedba = IMU[i, 6]
    if mode == "nobeh":
        base = np.nanmedian(vedba[cal]); out["odr"] = vedba / base
    else:
        med = np.array([np.median(vedba[cal & (pb == b)]) if (cal & (pb == b)).sum() > 5 else np.median(vedba[cal]) for b in range(5)])
        out["odr"] = vedba / med[pb]
    active = 1 - p[:, 0]
    hb = (D["win"][i] % WPD) // 6
    prof = np.array([active[cal & (hb == h)].mean() for h in range(24)])
    exp_act = prof[hb]
    disp = D["disp"][i]
    dbase = np.nanmedian(roll(np.nan_to_num(disp), WPD, "sum")[WPD:CAL])
    F = {}
    for k in ["zhr", "ztb", "odr"]:
        F[k] = out[k]
        if mode != "notemp":
            for w in (6, 36, 144):
                F[f"{k}_m{w}"] = roll(out[k], w)
    if mode != "notemp":
        F["ztb_max36"] = roll(out["ztb"], 36, "max")
        F["ztb_slope"] = F["ztb_m36"] - roll(out["ztb"], 144)
        F["actdev_36"] = roll(active - exp_act, 36); F["actdev_144"] = roll(active - exp_act, 144)
        F["pace_36"] = roll(p[:, 4], 36); F["pace_144"] = roll(p[:, 4], 144)
        # circadian shape: corr of last-24h hourly activity with baseline profile
        a144 = roll(active, 6)
        cc = pd.Series(a144).rolling(144, min_periods=72).corr(pd.Series(exp_act)).to_numpy()
        F["circ_corr"] = cc
        F["disp_ratio_144"] = np.log1p(roll(np.nan_to_num(disp), 144, "sum")) - np.log1p(dbase)
        F["disp_ratio_36"] = np.log1p(roll(np.nan_to_num(disp), 36, "sum")) - np.log1p(dbase / 4)
    else:
        F["actdev"] = active - exp_act
    F["logdisp"] = np.log1p(disp)
    F["still_move"] = np.log1p(disp) - 3 * np.log1p(10 * vedba)   # displacement while body is still -> vehicle transport
    for b in range(5): F[f"pb{b}"] = p[:, b]
    return i, pd.DataFrame(F)


def raw_features(i_all):
    F = {"hr": D["hr"], "tb": D["tb"], "ta": D["ta"], "logdisp": np.log1p(D["disp"]), "hs": hs, "hc": hc}
    for j, nm in enumerate(["sx", "sy", "sz", "dsx", "dsy", "dsz", "vedba", "odba", "pitch", "roll", "domf", "pkfrac",
                            "spent", "hifrac", "lat_ac", "kurt", "maxn", "post", "zc"]):
        F[nm] = IMU[:, j]
    df = pd.DataFrame(F)
    for a in animals:
        i = np.where(D["animal"] == a)[0]
        for k in ["hr", "tb", "vedba", "logdisp"]:
            src = df[k].to_numpy()[i] if k != "vedba" else IMU[i, 6]
            for w in (6, 36, 144):
                df.loc[i, f"{k}_m{w}"] = roll(src, w)
    for s in range(3): df[f"sp{s}"] = SPOH[:, s]
    return df


def pop_features(P, tr_an):
    """Population (species-level) behaviour-conditioned baseline, not personalised."""
    dfs = {}
    Zall = np.column_stack([P, hs, hc, D["ta"]])
    cal_all = (D["win"] < CAL)
    zs = {}
    for sig in ["hr", "tb"]:
        z = np.full(n, np.nan)
        for s in range(3):
            fit = cal_all & np.isin(D["animal"], tr_an) & (D["species"] == s) & ~np.isnan(D[sig])
            r = Ridge(1.0).fit(Zall[fit], D[sig][fit]); res = D[sig] - r.predict(Zall)
            sd = np.nanstd(res[fit]); m = D["species"] == s; z[m] = res[m] / sd
        zs[sig] = z
    return zs


def build(P, mode, tr_an):
    X = pd.DataFrame(index=range(n), dtype=float)
    parts = []
    for a in animals:
        i, F = animal_features(a, P, "cobra" if mode == "pop" else mode)
        F.index = i; parts.append(F)
    X = pd.concat(parts).sort_index()
    if mode == "pop":
        zs = pop_features(P, tr_an)
        for a in animals:
            i = np.where(D["animal"] == a)[0]
            for sig in ["hr", "tb"]:
                z = zs[sig][i]; X.loc[i, "z" + sig] = z
                for w in (6, 36, 144): X.loc[i, f"z{sig}_m{w}"] = roll(z, w)
            X.loc[i, "ztb_max36"] = roll(zs["tb"][i], 36, "max")
            X.loc[i, "ztb_slope"] = X.loc[i, "ztb_m36"].to_numpy() - roll(zs["tb"][i], 144)
    for s in range(3): X[f"sp{s}"] = SPOH[:, s]
    return X


# ---------------- Event-level evaluation -----------------
def events_eval(pabn, te_an, thr=0.5):
    res = dict(inf_det=[], lead=[], conf_det=[], conf_lat=[], fa=0, hdays=0)
    for a in te_an:
        i = np.where(D["animal"] == a)[0]
        s = roll(pabn[i], 18) > thr
        s[:EVAL0] = False
        onsets = np.where(s & ~np.r_[False, s[:-1]])[0]
        # merge onsets within 6 h
        keep = []
        for o in onsets:
            if not keep or o - keep[-1] > 36: keep.append(o)
        onsets = np.array(keep, int)
        evs = [e for e in EV if e["animal"] == a]
        abn = np.zeros(len(i), bool)
        for e in evs:
            abn[max(e["start"] - 0, 0): e["end"] + 2 * WPD] = True
            hit = onsets[(onsets >= e["start"]) & (onsets < e["end"])]
            if e["kind"] == "infection":
                res["inf_det"].append(len(hit) > 0)
                if len(hit): res["lead"].append((e["mid"] - hit[0]) / 6.0)
            else:
                res["conf_det"].append(len(hit) > 0)
                if len(hit): res["conf_lat"].append((hit[0] - e["start"]) / 6.0)
        res["fa"] += int((~abn[onsets]).sum())
        res["hdays"] += ((~abn) & (np.arange(len(i)) >= EVAL0)).sum() / WPD
    return res


def fever_rule(te_an):
    """Classical threshold baseline: 3-h smoothed Tb > species healthy mean + 1.0 C, or HR > mean + 2 SD."""
    p = np.zeros(n)
    for s in range(3):
        m = (D["species"] == s) & (D["win"] < CAL)
        mu, sdh, muh = np.nanmean(D["tb"][m]), np.nanstd(D["hr"][m]), np.nanmean(D["hr"][m])
        for a in np.unique(D["animal"][D["species"] == s]):
            i = np.where(D["animal"] == a)[0]
            tb = pd.Series(D["tb"][i]).rolling(18, min_periods=1).mean().to_numpy()
            hr = pd.Series(D["hr"][i]).rolling(18, min_periods=1).mean().to_numpy()
            p[i] = ((tb > mu + 1.0) | (hr > muh + 2 * sdh)).astype(float)
    return p


def personal_z_rule(te_an, zthr=2.0):
    """Personalised threshold rule without behaviour: 3-h mean z-score of raw Tb or HR vs the animal's own calibration week."""
    p = np.zeros(n)
    for a in te_an:
        i = np.where(D["animal"] == a)[0]; cal = np.arange(len(i)) < CAL
        flag = np.zeros(len(i), bool)
        for sig in ["tb", "hr"]:
            x = D[sig][i]; mu, sd = np.nanmean(x[cal]), np.nanstd(x[cal]) + 1e-6
            z = pd.Series((x - mu) / sd).rolling(18, min_periods=1).mean().to_numpy()
            flag |= np.nan_to_num(z) > zthr
        p[i] = flag.astype(float)
    return p


def iforest_score(te_an):
    """Per-animal Isolation Forest fitted on the calibration week; output = empirical percentile of the anomaly score."""
    p = np.zeros(n)
    for a in te_an:
        i = np.where(D["animal"] == a)[0]; cal = np.arange(len(i)) < CAL
        X = np.column_stack([D["hr"][i], D["tb"][i], IMU[i, 6], np.log1p(D["disp"][i]), hs[i], hc[i], D["ta"][i]])
        med = np.nanmedian(X[cal], axis=0); X = np.where(np.isnan(X), med, X)
        f = IsolationForest(n_estimators=200, random_state=SEED).fit(X[cal])
        sc = -f.score_samples(X); ref = np.sort(sc[cal])
        p[i] = np.searchsorted(ref, sc) / len(ref)
    return p


def summarise_events(evs):
    inf_det = np.concatenate([e["inf_det"] for e in evs]); lead = np.concatenate([e["lead"] for e in evs])
    conf_det = np.concatenate([e["conf_det"] for e in evs]); clat = np.concatenate([e["conf_lat"] for e in evs])
    fa = sum(e["fa"] for e in evs) / max(sum(e["hdays"] for e in evs), 1e-9)
    return dict(inf_det=float(inf_det.mean()) if len(inf_det) else None,
                early_frac=float((lead > 0).sum() / len(inf_det)) if len(inf_det) else None,
                lead_med_h=float(np.median(lead)) if len(lead) else None,
                conf_det=float(conf_det.mean()) if len(conf_det) else None,
                conf_lat_med_h=float(np.median(clat)) if len(clat) else None,
                fa_per_100d=float(fa * 100), n_inf=int(len(inf_det)), n_conf=int(len(conf_det)))


THR = {"iforest": 0.9}   # alarm threshold on the 3-h mean of the score (0.5 for all probability outputs)


if __name__ == "__main__":
    gkf = GroupKFold(4)
    an_species = np.array([D["species"][D["animal"] == a][0] for a in animals])
    # stratify folds by species: interleave
    folds = [animals[k::4] for k in range(4)]
    eval_mask = D["win"] >= EVAL0
    ALL = ["fever", "personal_z", "iforest", "raw_mlp", "raw_gbm", "cobra_pop", "cobra_nobeh", "cobra_notemp", "cobra", "cobra_oracle"]
    METHODS = os.environ.get("METHODS", ",".join(ALL)).split(",")
    TAG = os.environ.get("TAG", f"s{SEED}")
    PRED = {m: np.full(n, -1) for m in METHODS}
    R = {m: dict(hf1=[], sub_rec=[], conf_rec=[], ev=[]) for m in METHODS}
    R["beh_f1"] = []; R["lat"] = []
    PABN = {m: np.zeros(n) for m in METHODS}
    raw = raw_features(None)
    for k in range(4):
        te_an = folds[k]; tr_an = np.setdiff1d(animals, te_an)
        tr = np.isin(D["animal"], tr_an) & eval_mask; te = np.isin(D["animal"], te_an) & eval_mask
        P, bm, lat = behaviour_probs(tr_an, te_an)
        tem = np.isin(D["animal"], te_an)
        R["beh_f1"].append(f1_score(D["beh"][tem], P[tem].argmax(1), average="macro"))
        y = D["health"]
        feats = {}
        if "cobra" in METHODS: feats["cobra"] = build(P, "cobra", tr_an)
        if "cobra_nobeh" in METHODS: feats["cobra_nobeh"] = build(P, "nobeh", tr_an)
        if "cobra_notemp" in METHODS: feats["cobra_notemp"] = build(P, "notemp", tr_an)
        if "cobra_pop" in METHODS: feats["cobra_pop"] = build(P, "pop", tr_an)
        if "cobra_oracle" in METHODS:
            Por = np.eye(5)[D["beh"]] * 0.999 + 0.0002
            feats["cobra_oracle"] = build(Por, "cobra", tr_an)
        feats["raw_gbm"] = raw; feats["raw_mlp"] = raw
        for m in METHODS:
            if m in ("fever", "personal_z", "iforest"):
                pa = {"fever": fever_rule, "personal_z": personal_z_rule, "iforest": iforest_score}[m](te_an); PABN[m][tem] = pa[tem]
                R[m]["ev"].append(events_eval(PABN[m], te_an, THR.get(m, 0.5))); continue
            X = feats[m]
            if m == "raw_mlp":
                clf = make_pipeline(SimpleImputer(), StandardScaler(),
                                    MLPClassifier((64, 32), max_iter=60, early_stopping=True, random_state=SEED))
                # balance classes by subsampling healthy
                idx = np.where(tr)[0]; yy = y[idx]
                rng = np.random.default_rng(SEED); h = idx[yy == 0]
                idx = np.r_[rng.choice(h, len(h) // 3, replace=False), idx[yy != 0]]
                clf.fit(X.to_numpy()[idx], y[idx])
            else:
                clf = hgb().fit(X.to_numpy()[tr], y[tr])
            t0 = time.time(); pr = clf.predict_proba(X.to_numpy()[tem]);
            if m == "cobra": R["lat"].append((time.time() - t0) / tem.sum() + lat)
            PABN[m][tem] = 1 - pr[:, 0]
            pred = pr.argmax(1); PRED[m][tem] = pred
            ev_te = eval_mask[tem]
            yt, pt = y[tem][ev_te], pred[ev_te]
            R[m]["hf1"].append(f1_score(yt, pt, average="macro"))
            R[m]["sub_rec"].append(recall_score(yt, pt, labels=[1], average="macro"))
            R[m]["conf_rec"].append(recall_score(yt, pt, labels=[3], average="macro"))
            R[m]["ev"].append(events_eval(PABN[m], te_an))
        print("fold", k, "done", {m: round(R[m]["hf1"][-1], 3) for m in METHODS if R[m]["hf1"]}, "beh", round(R["beh_f1"][-1], 3), flush=True)
    os.makedirs("results", exist_ok=True)
    np.savez_compressed(f"results/pred_{TAG}.npz", **{f"pabn_{m}": PABN[m] for m in METHODS}, **{f"pred_{m}": PRED[m] for m in METHODS})
    # summarise
    summ = {"beh_f1": [float(np.mean(R["beh_f1"])), float(np.std(R["beh_f1"]))], "beh_f1_folds": [float(x) for x in R["beh_f1"]],
            "lat_ms": float(np.mean(R["lat"]) * 1000) if R["lat"] else None,
            "config": {k: os.environ.get(k) for k in ["DATA_DIR", "CAL_DAYS", "SIGNAL", "NOISE", "MISSING", "INDVAR", "DRIFT", "SIM_SEED"]}}
    y = D["health"]
    for m in METHODS:
        e = summarise_events(R[m]["ev"])
        e["hf1"] = [float(np.mean(R[m]["hf1"])), float(np.std(R[m]["hf1"]))] if R[m]["hf1"] else None
        e["hf1_folds"] = [float(x) for x in R[m]["hf1"]]
        e["sub_rec"] = float(np.mean(R[m]["sub_rec"])) if R[m]["sub_rec"] else None
        e["conf_rec"] = float(np.mean(R[m]["conf_rec"])) if R[m]["conf_rec"] else None
        # threshold sweep (all test animals pooled)
        thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95] if m != "fever" and m != "personal_z" else [0.5]
        e["sweep"] = {str(t): summarise_events([events_eval(PABN[m], animals, t)]) for t in thrs}
        # per species
        e["species"] = {}
        for sp in range(3):
            an_s = np.unique(D["animal"][D["species"] == sp])
            mk = eval_mask & (D["species"] == sp)
            ps = summarise_events([events_eval(PABN[m], an_s, THR.get(m, 0.5))])
            if (PRED[m][mk] >= 0).all():
                ps["hf1"] = float(f1_score(y[mk], PRED[m][mk], average="macro"))
                ps["sub_rec"] = float(recall_score(y[mk], PRED[m][mk], labels=[1], average="macro"))
            e["species"][str(sp)] = ps
        summ[m] = e
    json.dump(summ, open(f"results/results_{TAG}.json", "w"), indent=1)
    print(json.dumps({m: {k: summ[m][k] for k in ["hf1", "early_frac", "lead_med_h", "fa_per_100d", "conf_det"]} for m in METHODS}, indent=1))
