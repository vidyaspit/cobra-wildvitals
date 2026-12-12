"""WildVitals-Sim: synthetic multi-sensor collar dataset for animal health & behaviour.

Simulates confiscated / rehabilitated wild animals carrying a biologging collar
(tri-axial accelerometer bursts, heart rate, body temperature, GPS) plus a
weather feed (ambient temperature). Each animal can experience an infection
episode (subclinical -> clinical -> recovery) and/or a confinement episode
(transport leg + holding enclosure), mimicking trafficking-related captivity.

Output: data/windows.npz with one row per 10-minute window.
"""
import numpy as np, os, json
from features import imu_features

# ---- robustness parameters (defaults reproduce the original WildVitals-Sim exactly) ----
SEED    = int(os.environ.get("SIM_SEED", 2026))
SIGNAL  = float(os.environ.get("SIGNAL", 1.0))   # scales disease/confinement physiological offsets
NOISE   = float(os.environ.get("NOISE", 1.0))    # scales HR autoregressive noise and Tb sensor noise
MISSING = float(os.environ.get("MISSING", 1.0))  # scales missing-data rates (10% HR, 3% Tb, 8% GPS)
INDVAR  = float(os.environ.get("INDVAR", 1.0))   # scales between-animal variation in HR and Tb baselines
DRIFT   = float(os.environ.get("DRIFT", 1.0))    # scales Tb-logger drift
OUT     = os.environ.get("OUT", "data")
RNG = np.random.default_rng(SEED)
FS, BURST = 10, 200            # 10 Hz, 20-s accelerometer burst per 10-min window
WPD = 144                      # windows per day
DAYS = 40
N_PER_SPECIES = 16
BEH = ["rest", "forage", "locomote", "groom", "pace"]
HEALTH = ["healthy", "subclinical", "clinical", "confinement"]

SPECIES = {
    # nominal, literature-informed orders of magnitude (not species-exact)
    "pangolin": dict(hr=75, tb=33.8, tb_amp=0.30, peak=1.0, gait=2.0, amp=0.8, disp=0.5, ta_k=0.03),
    "elephant": dict(hr=30, tb=36.0, tb_amp=0.20, peak=18.0, gait=1.0, amp=1.0, disp=1.6, ta_k=0.015),
    "macaque":  dict(hr=115, tb=38.3, tb_amp=0.50, peak=11.0, gait=2.6, amp=1.1, disp=0.8, ta_k=0.03),
}
HR_MULT = np.array([1.00, 1.25, 1.70, 1.15, 1.50])


def behaviour_dist(a, state):
    """Target behaviour distribution given circadian activity propensity a in [0,1]."""
    if state == 0:   A, mix = 0.12 + 0.72 * a, [0.55, 0.28, 0.17, 0.0]
    elif state == 1: A, mix = (0.12 + 0.72 * a) * 0.80, [0.60, 0.22, 0.18, 0.0]
    elif state == 2: A, mix = (0.20 + 0.25 * a) * 0.70, [0.62, 0.20, 0.08, 0.10]
    else:            A, mix = 0.30 + 0.25 * a, [0.15, 0.15, 0.15, 0.55]
    p = np.array([1 - A] + [A * m for m in mix])
    return p / p.sum()


def schedule(n_win):
    """Per-window health state + severity; days 0-6 are healthy (calibration)."""
    state = np.zeros(n_win, int); sev = np.zeros(n_win); transport = np.zeros(n_win, bool)
    prog = np.zeros(n_win)  # progress within subclinical phase (0..1)
    occupied = np.zeros(n_win, bool); occupied[: 8 * WPD] = True
    events = []
    if RNG.random() < 0.65:  # infection
        for _ in range(50):
            s = int(RNG.uniform(9, 32) * WPD); d1 = int(RNG.uniform(48, 96) * 6); d2 = int(RNG.uniform(72, 144) * 6)
            if s + d1 + d2 < n_win and not occupied[s - 2 * WPD: s + d1 + d2 + 2 * WPD].any():
                k = RNG.uniform(0.55, 1.25)
                state[s:s + d1] = 1; prog[s:s + d1] = np.linspace(0, 1, d1); sev[s:s + d1 + d2] = k
                state[s + d1:s + d1 + d2] = 2
                occupied[s - 2 * WPD: s + d1 + d2 + 2 * WPD] = True
                events.append(("infection", s, s + d1, s + d1 + d2)); break
    if RNG.random() < 0.40:  # confinement / transport
        for _ in range(50):
            s = int(RNG.uniform(9, 36) * WPD); d = int(RNG.uniform(48, 120) * 6)
            if s + d < n_win and not occupied[s - 2 * WPD: s + d + 2 * WPD].any():
                state[s:s + d] = 3; sev[s:s + d] = RNG.uniform(0.6, 1.2)
                transport[s:s + int(RNG.uniform(4, 10) * 6)] = True
                occupied[s - 2 * WPD: s + d + 2 * WPD] = True
                events.append(("confinement", s, s, s + d)); break
    return state, sev, prog, transport, events


def make_imu(beh, state, sev, transport, sp, rot):
    n = len(beh); t = np.arange(BURST) / FS
    out = np.zeros((n, BURST, 3), np.float32)
    deg = np.deg2rad
    pitch = np.zeros(n); roll = np.zeros(n)
    m = beh == 0; pitch[m] = RNG.normal(-5, 18, m.sum()); roll[m] = RNG.normal(40, 30, m.sum())
    m = beh == 1; pitch[m] = RNG.normal(-28, 15, m.sum()); roll[m] = RNG.normal(5, 15, m.sum())
    m = (beh == 2) | (beh == 4); pitch[m] = RNG.normal(0, 12, m.sum()); roll[m] = RNG.normal(0, 12, m.sum())
    m = beh == 3; pitch[m] = RNG.normal(-12, 25, m.sum()); roll[m] = RNG.normal(25, 25, m.sum())
    roll = roll + rot
    g = np.stack([np.sin(deg(pitch)), np.cos(deg(pitch)) * np.sin(deg(roll)), np.cos(deg(pitch)) * np.cos(deg(roll))], 1)
    out += g[:, None, :]
    hamp = np.where(state == 2, 1 - 0.28 * sev, np.where(state == 1, 1 - 0.06 * sev, 1.0))
    hf = np.where(state == 2, 1 - 0.10 * sev, 1.0)
    # behavioural continuum: some windows express a neighbouring behaviour's kinematics (label unchanged)
    CONF = {0: [(3, 0.06)], 1: [(2, 0.14), (3, 0.06), (0, 0.05)], 2: [(1, 0.12)], 3: [(0, 0.16), (1, 0.08)], 4: [(2, 0.28), (1, 0.05)]}
    for i in range(n):
        b = beh[i]
        r = RNG.random(); acc = 0
        for g2, pr in CONF[b]:
            acc += pr
            if r < acc: b = g2; break
        if b == 0:
            dyn = RNG.normal(0, 0.015, (BURST, 3))
        elif b == 1:
            dyn = np.zeros((BURST, 3))
            for _ in range(3):
                f = RNG.uniform(0.3, 1.8); dyn += 0.08 * RNG.uniform(0.4, 1.8) * hamp[i] * np.sin(2 * np.pi * f * t[:, None] + RNG.uniform(0, 6.3, 3))
            dyn += RNG.normal(0, 0.05, (BURST, 3))
        elif b in (2, 4):
            A = (0.30 if b == 2 else 0.24) * sp["amp"] * hamp[i] * RNG.uniform(0.45, 1.4)
            f = sp["gait"] * RNG.uniform(0.85, 1.15) * hf[i] * (1.0 if b == 2 else 0.9)
            ph = RNG.uniform(0, 6.3, 3)
            dyn = np.stack([A * np.sin(2 * np.pi * f * t + ph[0]) + 0.5 * A * np.sin(4 * np.pi * f * t + ph[1]),
                            0.3 * A * np.sin(np.pi * f * t + ph[2]),
                            0.8 * A * np.sin(2 * np.pi * f * t + ph[1])], 1)
            if b == 4:  # stereotypic pacing: periodic turns -> square-ish lateral pulses
                T = RNG.uniform(3, 6); turn = np.sign(np.sin(2 * np.pi * t / T)) * (np.abs(np.sin(2 * np.pi * t / T)) > 0.7)
                dyn[:, 1] += 0.25 * turn
            dyn += RNG.normal(0, 0.06, (BURST, 3))
        else:
            env = (np.sin(2 * np.pi * RNG.uniform(0.1, 0.3) * t) > 0).astype(float)
            dyn = 0.12 * env[:, None] * np.sin(2 * np.pi * RNG.uniform(1.5, 4.5) * t[:, None] + RNG.uniform(0, 6.3, 3)) * RNG.uniform(0.3, 1.3, 3)
            dyn += RNG.normal(0, 0.03, (BURST, 3))
        if transport[i]:
            dyn += 0.05 * np.sin(2 * np.pi * 4.2 * t[:, None] + RNG.uniform(0, 6.3, 3)) + RNG.normal(0, 0.03, (BURST, 3))
        if i > 0 and beh[i - 1] != b and RNG.random() < 0.5:   # behavioural transition inside the burst
            cut = int(RNG.uniform(0.2, 0.5) * BURST)
            dyn[:cut] = 0.5 * dyn[:cut] + RNG.normal(0, 0.12 if beh[i - 1] else 0.015, (cut, 3))
        out[i] += dyn.astype(np.float32)
    out += RNG.normal(0, 0.02, out.shape).astype(np.float32)
    return out


def simulate():
    rows = {k: [] for k in ["animal", "species", "win", "beh", "health", "hr", "tb", "disp", "ta", "transport", "dist"]}
    imus, events_all = [], []
    aid = 0
    for si, (sname, sp) in enumerate(SPECIES.items()):
        for _ in range(N_PER_SPECIES):
            n = DAYS * WPD
            hour = (np.arange(n) % WPD) / 6.0
            state, sev, prog, transport, events = schedule(n)
            events_all += [dict(animal=aid, kind=e[0], start=e[1], mid=e[2], end=e[3]) for e in events]
            peak = sp["peak"] + RNG.normal(0, 1.0)
            a = 0.5 + 0.5 * np.cos(2 * np.pi * (hour - peak) / 24)
            a_flat = 0.5 + 0.2 * np.cos(2 * np.pi * (hour - peak) / 24)
            dist = np.zeros(n, bool)
            for _ in range(RNG.poisson(DAYS / 4)):
                st = RNG.integers(0, n - 20); dist[st:st + RNG.integers(6, 19)] = True
            dist &= state == 0
            beh = np.zeros(n, int); cur = 0
            for w in range(n):
                aa = a_flat[w] if state[w] in (2, 3) else a[w]
                if RNG.random() > 0.70 or w == 0:
                    cur = RNG.choice(5, p=behaviour_dist(aa, state[w]))
                elif state[w] != 3 and cur == 4:
                    cur = 2
                if dist[w] and RNG.random() < 0.6: cur = 2
                beh[w] = cur
            # ambient temperature (weather): daily mean + diurnal
            day_mean = np.repeat(RNG.normal(25, 3, DAYS), WPD)
            ta = day_mean + 6 * np.sin(2 * np.pi * (hour - 9) / 24) + RNG.normal(0, 0.5, n)
            # heart rate
            hr0 = sp["hr"] * RNG.normal(1, 0.12 * INDVAR)
            act_lag = np.zeros(n); ex = 0
            for w in range(n):
                ex = 0.6 * ex + 0.4 * (beh[w] in (2, 4)); act_lag[w] = ex
            dHR = np.select([state == 1, state == 2, state == 3], [0.02 + 0.08 * prog, 0.18, 0.13], 0.0) * np.maximum(sev, 0) * SIGNAL
            ar = np.zeros(n); e = 0
            for w in range(n):
                e = 0.7 * e + RNG.normal(0, 0.04 * NOISE * (1.6 if state[w] == 3 else 1)); ar[w] = e
            hr = hr0 * (HR_MULT[beh] + 0.05 * (a - 0.5) + dHR + 0.18 * dist + ar)
            # body temperature
            tb0 = sp["tb"] + RNG.normal(0, 0.25 * INDVAR)
            dTb = np.select([state == 1, state == 2, state == 3], [0.45 * prog, 0.8 + 0.6 * RNG.random(), 0.25], 0.0) * np.maximum(sev, 0) * SIGNAL
            tb = (tb0 + sp["tb_amp"] * np.cos(2 * np.pi * (hour - peak) / 24) + 0.25 * act_lag
                  + sp["ta_k"] * (ta - 25) + dTb + RNG.normal(0, 0.012 * DRIFT) * np.arange(n) / WPD + 0.15 * dist + RNG.normal(0, 0.08 * NOISE, n))
            # displacement (m per 10 min)
            base = np.array([0, 30, 300, 2, 40])[beh] * sp["disp"] * RNG.uniform(0.5, 1.5, n)
            if True:
                base = np.where(state == 2, base * 0.7, base)
                base = np.where(state == 3, np.minimum(base, 6), base)
                base = np.where(transport, RNG.uniform(4000, 12000, n), base)
            disp = base + np.abs(RNG.normal(0, 8, n))
            # missingness
            hr[RNG.random(n) < 0.10 * MISSING] = np.nan; tb[RNG.random(n) < 0.03 * MISSING] = np.nan; disp[RNG.random(n) < 0.08 * MISSING] = np.nan
            imus.append(imu_features(make_imu(beh, state, sev, transport, sp, RNG.normal(0, 20))))
            for k, v in [("animal", np.full(n, aid)), ("species", np.full(n, si)), ("win", np.arange(n)), ("beh", beh),
                         ("health", state), ("hr", hr), ("tb", tb), ("disp", disp), ("ta", ta), ("transport", transport), ("dist", dist)]:
                rows[k].append(v)
            aid += 1
    data = {k: np.concatenate(v) for k, v in rows.items()}
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/windows.npz", **data)
    np.save(f"{OUT}/imu_feats.npy", np.concatenate(imus))
    json.dump(events_all, open(f"{OUT}/events.json", "w"))
    print("saved", OUT, len(events_all), "episodes")


if __name__ == "__main__":
    simulate()
