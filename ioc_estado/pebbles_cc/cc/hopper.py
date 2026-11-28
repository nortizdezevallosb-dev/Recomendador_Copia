import numpy as np
import pandas as pd
def balance(df, cfg):
    H = df["hop"].resample(cfg["hopper"]["paso"]).agg(["first", "last"])
    G = df[["gen_T", "ret_T"]].resample(cfg["hopper"]["paso"]).mean()
    X = G.join(H)
    X["dH"] = X["last"] - X["first"]
    ok = X[["first", "last"]].min(axis=1).gt(5) & X[["first", "last"]].max(axis=1).lt(95) & X.gen_T.gt(100)
    X = X[ok].dropna()
    A = X[["gen_T", "ret_T"]].values * np.array([1, -1])
    a, b = np.linalg.lstsq(A, X.dH.values, rcond=None)[0]
    pred = A @ np.array([a, b])
    r2 = 1 - np.var(X.dH - pred) / np.var(X.dH)
    kh = 2 / (a + b)
    return dict(a=float(a), b=float(b), kh_t_por_pct=float(kh), r2=float(r2), n_h=int(len(X))), X.assign(pred=pred)