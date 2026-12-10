import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import exoplanet_hunter as h

P, T0, DUR_H = 5.0, 1.0, 4.0


def synth(depth=0.01, sec=0.0, odd_extra=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 100, 0.0204)                       # ~30 min cadence
    f = 1 + rng.normal(0, 0.0005, t.size)
    ph = ((t - T0 + P / 2) % P) - P / 2
    n = np.round((t - T0) / P).astype(int)
    f[np.abs(ph) < DUR_H / 48] -= depth + odd_extra * (n[np.abs(ph) < DUR_H / 48] % 2)
    ph2 = ((t - T0 - P / 2 + P / 2) % P) - P / 2
    f[np.abs(ph2) < DUR_H / 48] -= sec
    return t, f


def test_dip_depth_recovers_injected_transit():
    t, f = synth(0.01)
    assert abs(h.dip_depth(t, f, P, T0, DUR_H) - 0.01) < 0.0007


def test_no_transit_gives_near_zero_depth():
    t, f = synth(0.0)
    assert abs(h.dip_depth(t, f, P, T0, DUR_H)) < 0.0007


def test_secondary_eclipse_detected_at_half_phase():
    t, f = synth(0.01, sec=0.004)
    s = h.transit_features(t, f, P, T0, DUR_H)
    assert abs(s["sec"] - 0.004) < 0.0008


def test_odd_even_difference_flags_eclipsing_binary_like_signal():
    t, f = synth(0.01, odd_extra=0.005)
    s = h.transit_features(t, f, P, T0, DUR_H)
    assert abs(s["odd"] - s["even"]) > 0.003
    clean = h.transit_features(*synth(0.01), P, T0, DUR_H)
    assert abs(clean["odd"] - clean["even"]) < 0.001


def test_too_few_points_returns_nan():
    assert np.isnan(h.dip_depth(np.array([0.0, 1.0]), np.array([1.0, 1.0]), P, T0, DUR_H))


def test_add_derived_handles_zero_depth():
    T = pd.DataFrame(dict(depth=[0.0], noise=[0.001], sec=[0.0], odd=[0.0], even=[0.0], dur=[2.0], P=[4.0]))
    out = h.add_derived(T)
    assert np.isnan(out.sec_ratio[0]) and out.dur_over_P[0] == 0.5


def test_evaluate_beats_baseline_on_saved_data():
    r = h.evaluate(n_perm=5)
    assert r["n"] == 82 and r["rf_all_features"]["mean"] > r["majority_baseline"]


def test_pages_bundle_matches_saved_results_and_features():
    import json
    root = pathlib.Path(__file__).parent.parent
    saved = json.loads((root / "results.json").read_text())
    published = json.loads((root / "docs" / "results.json").read_text())
    assert published == saved
    assert (root / "data" / "features.csv").read_bytes() == (root / "docs" / "features.csv").read_bytes()
