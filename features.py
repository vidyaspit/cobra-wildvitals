import numpy as np

FS = 10
FEAT_NAMES = ["sx", "sy", "sz", "dsx", "dsy", "dsz", "vedba", "odba", "pitch", "roll", "domf", "pkfrac",
              "spent", "hifrac", "lat_ac", "kurt", "maxnorm", "post_chg", "lat_zc"]


def imu_features(X):
    """X: (n, T, 3) accelerometer bursts in g -> (n, 19) features."""
    n, T, _ = X.shape
    s = X.mean(1)
    d = X - s[:, None, :]
    nrm = np.linalg.norm(d, axis=2)
    f = [s, d.std(1)]
    vedba = nrm.mean(1); odba = np.abs(d).sum(2).mean(1)
    pitch = np.degrees(np.arctan2(s[:, 0], np.sqrt(s[:, 1] ** 2 + s[:, 2] ** 2)))
    roll = np.degrees(np.arctan2(s[:, 1], s[:, 2]))
    sig = d[:, :, 0] + d[:, :, 2]
    P = np.abs(np.fft.rfft(sig, axis=1)) ** 2; P[:, 0] = 0
    fr = np.fft.rfftfreq(T, 1 / FS)
    Pn = P / (P.sum(1, keepdims=True) + 1e-12)
    domf = fr[P.argmax(1)]; pkfrac = Pn.max(1)
    spent = -(Pn * np.log(Pn + 1e-12)).sum(1)
    hifrac = Pn[:, fr > 3].sum(1)
    lat = d[:, :, 1]
    lat = np.apply_along_axis(lambda v: np.convolve(v, np.ones(5) / 5, "same"), 1, lat)
    latc = lat - lat.mean(1, keepdims=True)
    den = (latc ** 2).sum(1) + 1e-9
    lags = range(30, 61, 3)
    lat_ac = np.max([(latc[:, :-L] * latc[:, L:]).sum(1) / den for L in lags], 0)
    zc = (np.diff(np.sign(latc), axis=1) != 0).sum(1)
    m = nrm.mean(1, keepdims=True); sd = nrm.std(1, keepdims=True) + 1e-9
    kurt = (((nrm - m) / sd) ** 4).mean(1)
    post = np.linalg.norm(X[:, : T // 2].mean(1) - X[:, T // 2:].mean(1), axis=1)
    F = np.column_stack([*f, vedba, odba, pitch, roll, domf, pkfrac, spent, hifrac, lat_ac, kurt, nrm.max(1), post, zc])
    return F.astype(np.float32)
