"""Trim the leading click from tracked mouse USV calls.

Input columns, one row per tracked frame: file, time_s, frequency_raw_hz, amplitude.
Method, find the biggest step in the first 25 frames, measure features around it, and use a small
logistic regression (fit on hand labels) to decide if the stretch before the step is a click.

Usage
  python trimmer.py fit labeled_features.csv trimmer_model.json
  python trimmer.py apply tracks.csv trimmer_model.json trimmed.csv log.csv
"""
import json
import numpy as np
import pandas as pd

FEATURES = ["abs_step", "start_khz", "gap_ms", "pre_std", "amp_ratio", "back_miss", "pre_ms"]
SEARCH = 25    # frames searched for the biggest step
WINDOW = 30    # frames used for features
CUTOFF = 0.5   # probability above which the start is trimmed


def boundary_features(g):
    g = g.sort_values("time_s")
    f = g.frequency_raw_hz.to_numpy()[:WINDOW] / 1000
    a = g.amplitude.to_numpy()[:WINDOW]
    t = (g.time_s.to_numpy()[:WINDOW] - g.time_s.iloc[0]) * 1000
    if len(f) < 8:
        return None
    k = int(np.argmax(np.abs(np.diff(f)[:SEARCH]))) + 1
    pt, pf = t[k:k + 10], f[k:k + 10]
    slope, icpt = np.polyfit(pt, pf, 1) if len(pf) >= 3 else (0.0, pf.mean())
    return {"k_frames": k, "pre_ms": t[k - 1], "abs_step": abs(f[k] - f[k - 1]),
            "gap_ms": t[k] - t[k - 1], "start_khz": f[0], "pre_std": float(np.std(f[:k])),
            "back_miss": abs(f[k - 1] - (slope * t[k - 1] + icpt)),
            "amp_ratio": a[:k].mean() / max(a[k:k + 10].mean(), 1e-9)}


def feature_table(tracks):
    rows = []
    for name, g in tracks.groupby("file"):
        r = boundary_features(g)
        if r is not None:
            rows.append({"file": name, **r})
    return pd.DataFrame(rows)


def fit(labeled_csv, out_json):
    from sklearn.linear_model import LogisticRegression
    d = pd.read_csv(labeled_csv)
    med = d[FEATURES].median()
    X = d[FEATURES].fillna(med)
    mu, sd = X.mean(), X.std(ddof=0)
    lr = LogisticRegression(max_iter=1000).fit(((X - mu) / sd).to_numpy(), d.is_p.astype(int))
    params = {"median": med.to_dict(), "mean": mu.to_dict(), "std": sd.to_dict(),
              "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    json.dump(params, open(out_json, "w"), indent=2)
    return params


def predict_p(feats, params):
    X = feats[FEATURES].fillna(pd.Series(params["median"]))
    z = ((X - pd.Series(params["mean"])) / pd.Series(params["std"]))[FEATURES]
    s = z.to_numpy() @ np.array(params["coef"]) + params["intercept"]
    return 1 / (1 + np.exp(-s))


def trim_tracks(tracks, params, cutoff=CUTOFF):
    feats = feature_table(tracks)
    feats["p_prob"] = predict_p(feats, params)
    feats["trim_frames"] = np.where(feats.p_prob > cutoff, feats.k_frames, 0)
    n = dict(zip(feats.file, feats.trim_frames))
    parts = [g.sort_values("time_s").iloc[int(n.get(name, 0)):] for name, g in tracks.groupby("file")]
    return pd.concat(parts, ignore_index=True), feats[["file", "p_prob", "k_frames", "trim_frames"]]


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "apply":
        trimmed, log = trim_tracks(pd.read_csv(sys.argv[2]), json.load(open(sys.argv[3])))
        trimmed.to_csv(sys.argv[4], index=False)
        log.to_csv(sys.argv[5], index=False)
        print(len(log), "calls scored,", int((log.trim_frames > 0).sum()), "trimmed")