"""Kepler planet-vs-false-positive vetting with physical features from the light curve.

Pipeline
  download: pick CONFIRMED and FALSE POSITIVE KOIs from the NASA Exoplanet Archive, pull Kepler light curves
            (lightkurve), compute transit features, write data/features.csv   (slow, needs network)
  evaluate: repeated stratified CV on data/features.csv                      (fast, offline)

Usage: python exoplanet_hunter.py evaluate
       python exoplanet_hunter.py download --n 50
"""
import argparse, io, json, os, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA = Path(__file__).parent / "data"
ARCHIVE = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepoi_name,koi_disposition,koi_period,"
           "koi_time0bk,koi_duration+from+cumulative+where+koi_disposition+in+('CONFIRMED','FALSE+POSITIVE')"
           "+and+koi_period+between+1+and+30+and+koi_model_snr>15&format=csv")
LC_FEATURES = ["depth", "snr", "sec_ratio", "oe_diff", "dur_over_P"]   # computed from the light curve
CATALOG_FEATURES = ["P", "dur"]                                       # copied from the KOI catalog
ALL_FEATURES = LC_FEATURES + CATALOG_FEATURES


def dip_depth(time, flux, period, t0, dur_hours, phase_center=0.0):
    """Median out-of-transit flux minus median in-transit flux around a phase.
    time in days, flux normalised to ~1. Returns NaN if either window has <3 points."""
    t0 = t0 + phase_center * period
    ph = ((time - t0 + 0.5 * period) % period) - 0.5 * period        # days from mid-transit
    half = dur_hours / 48.0
    inn = np.abs(ph) < half
    out = (np.abs(ph) > 1.5 * dur_hours / 24.0) & (np.abs(ph) < 4 * dur_hours / 24.0)
    if inn.sum() < 3 or out.sum() < 3:
        return float("nan")
    return float(np.nanmedian(flux[out]) - np.nanmedian(flux[inn]))


def transit_features(time, flux, period, t0, dur_hours):
    depth = dip_depth(time, flux, period, t0, dur_hours)
    sec = dip_depth(time, flux, period, t0, dur_hours, 0.5)
    n = np.round((time - t0) / period).astype(int)
    odd = dip_depth(time[n % 2 == 1], flux[n % 2 == 1], period, t0, dur_hours) if (n % 2 == 1).sum() > 50 else float("nan")
    even = dip_depth(time[n % 2 == 0], flux[n % 2 == 0], period, t0, dur_hours) if (n % 2 == 0).sum() > 50 else float("nan")
    noise = float(np.nanstd(flux))
    return dict(depth=depth, sec=sec, odd=odd, even=even, noise=noise)


def add_derived(T: pd.DataFrame) -> pd.DataFrame:
    T = T.copy()
    T["snr"] = T.depth / T.noise
    T["sec_ratio"] = T.sec / T.depth
    T["oe_diff"] = (T.odd - T.even).abs() / T.depth.abs()
    T["dur_over_P"] = T.dur / T.P
    return T.replace([np.inf, -np.inf], np.nan)


def impute(T, feats):
    T = T.copy(); T[feats] = T[feats].fillna(T[feats].median()); return T


def evaluate(csv=DATA / "features.csv", seed=0, n_perm=100):

    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, permutation_test_score

    T = pd.read_csv(csv)
    T = impute(add_derived(T) if "snr" not in T else T, ALL_FEATURES)
    y = T.y.values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    rf = lambda: RandomForestClassifier(150, random_state=seed, min_samples_leaf=2)
    res = dict(n=len(T), planets=int(y.sum()), false_positives=int((1 - y).sum()))
    res["majority_baseline"] = round(max(y.mean(), 1 - y.mean()), 3)
    def cvs(clf, feats):
        s = cross_val_score(clf, T[feats], y, cv=cv); return dict(mean=round(s.mean(), 3), std=round(s.std(), 3))
    res["rf_all_features"] = cvs(rf(), ALL_FEATURES)
    res["rf_light_curve_only"] = cvs(rf(), LC_FEATURES)          # no catalog period/duration
    res["rf_catalog_only"] = cvs(rf(), CATALOG_FEATURES)          # how much do P and duration alone explain
    res["gradient_boosting_all"] = cvs(GradientBoostingClassifier(random_state=seed), ALL_FEATURES)
    _, _, p = permutation_test_score(rf(), T[ALL_FEATURES], y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed),
                                     n_permutations=n_perm, random_state=seed)
    res["permutation_p_value_rf_all"] = round(float(p), 4)
    res["feature_importance"] = dict(zip(ALL_FEATURES, rf().fit(T[ALL_FEATURES], y).feature_importances_.round(3).tolist()))
    return res


def download(n=50, out=DATA / "features.csv"):
    import lightkurve as lk
    import requests
    from concurrent.futures import ThreadPoolExecutor
    df = pd.read_csv(io.StringIO(requests.get(ARCHIVE, timeout=60).text)).drop_duplicates("kepid")
    df = pd.concat([df[df.koi_disposition == "CONFIRMED"].head(n), df[df.koi_disposition != "CONFIRMED"].head(n)])

    def work(r):
        try:
            sr = lk.search_lightcurve(f"KIC {int(r.kepid)}", author="Kepler", cadence="long")
            lc = sr[:3].download_all().stitch().remove_nans().flatten(window_length=401)
            f = transit_features(lc.time.value, lc.flux.value, r.koi_period, r.koi_time0bk, r.koi_duration)
            return dict(n=r.kepoi_name, y=int(r.koi_disposition == "CONFIRMED"), P=float(r.koi_period), dur=float(r.koi_duration), **f)
        except Exception:
            return None
    with ThreadPoolExecutor(10) as ex:
        rows = [o for o in ex.map(work, [r for _, r in df.iterrows()]) if o]
    add_derived(pd.DataFrame(rows)).to_csv(out, index=False); print(len(rows), "targets ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("evaluate"); d = sub.add_parser("download"); d.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    if a.cmd == "evaluate":
        r = evaluate(); json.dump(r, open(DATA.parent / "results.json", "w"), indent=1); print(json.dumps(r, indent=1))
    else:
        download(a.n)
