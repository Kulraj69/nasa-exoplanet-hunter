# Kepler exoplanet hunter (planet vs false positive)

**Live demo: https://kulraj69.github.io/nasa-exoplanet-hunter/**

The GitHub Pages observatory (`docs/`) reads the saved feature table. Search and filter the 82 Kepler Objects of Interest, open any row for a plain-language reading of its checks, and compare an in-browser logistic score with the archive disposition. Research accuracies on the page are loaded from `results.json` (they are not typed into the page). The page does not invent planets, light curves, or an AUC. Planet radius is not in the feature table, so the size filter is transit depth. The logistic scores are fit in the browser; the research results below use a random forest in Python.

Classifies Kepler Objects of Interest as confirmed planets or false positives using vetting features
computed from the actual Kepler light curves (lightkurve + NASA Exoplanet Archive).

Features computed per target: transit depth, depth/noise SNR, secondary-eclipse ratio (a dip at phase 0.5 suggests an
eclipsing binary), odd/even transit depth difference (another binary tell), duration/period. Catalog period and duration are added too.

## Run

```bash
pip install -r requirements.txt
python exoplanet_hunter.py evaluate          # offline, uses data/features.csv, about 40 s
python exoplanet_hunter.py download --n 50   # rebuild features.csv from MAST (slow, network)
```

## Results (82 KOIs: 47 confirmed, 35 false positives; 5x5 repeated stratified CV)

| Model / features | Accuracy |
|---|---|
| Always predict "planet" (majority baseline) | 0.573 |
| Random forest, catalog period + duration only | 0.561 +/- 0.128 |
| **Random forest, light-curve features only** | **0.742 +/- 0.110** |
| Random forest, all features | 0.752 +/- 0.087 |
| Gradient boosting, all features | 0.693 +/- 0.109 |

Permutation test (100 shuffles, RF all features): p = 0.0099, the smallest value that test can return at 100 shuffles.

What this says: the gain over baseline comes from the light-curve features, not from the catalog period/duration
(those alone are at baseline). Full output in `results.json`.

## Honest caveats

- **Small sample.** 82 targets, fold-to-fold std about 0.09 to 0.11. The real accuracy could easily be several points off in either direction.
- **Not a random sample.** Targets are the first N of each class in the archive query (period 1-30 d, model SNR > 15). 18 of 100 attempted targets failed to download and are missing.
- **Labels are the archive's dispositions**, which are themselves derived from vetting that uses similar signals (depth, odd/even, secondary). Part of what the model learns is to reproduce that vetting, not to discover new planets.
- No held-out test set beyond cross-validation, no CNN, no hyperparameter search. A serious version needs thousands of KOIs (the Robovetter / Kepler DR25 tables) and a held-out split by star.
- The earlier raw folded-curve attempt scored 0.54 (about baseline); it is not included.

## Tests

```bash
pip install -r requirements-dev.txt && pytest     # 7 tests, about 10 s
```

Synthetic light curves with an injected transit check depth recovery, no-transit null, secondary eclipse and odd/even detection, too-few-points handling,
zero-depth edge case, plus an end-to-end evaluation on the saved real features.
