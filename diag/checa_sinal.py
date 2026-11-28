import sys, numpy as np, pandas as pd
for path in sys.argv[1:]:
    d = pd.read_csv(path).drop_duplicates("eventNumber")
    d = d[d.eventNumber >= 80000]
    feats = [c for c in d.columns if c.endswith(("_mean", "_std"))]
    lab = d.anomalous != 0
    print(f"\n{path}\n  eventos de teste: {len(d)} | rotulados: {int(lab.sum())}")
    rows = []
    for f in feats:
        x = d[f].replace([np.inf, -np.inf], np.nan)
        n, a = x[~lab].dropna(), x[lab].dropna()
        iqr = (n.quantile(.75) - n.quantile(.25)) or 1e-12
        lo, hi = n.quantile(.005), n.quantile(.995)
        rows.append((f, (a.median() - n.median()) / iqr, ((a < lo) | (a > hi)).mean(), x[lab].isna().mean()))
    print(pd.DataFrame(rows, columns=["feature", "desloc/IQR", "rot_fora_99%", "rot_nan"]).round(3).to_string(index=False))
