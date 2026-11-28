import json, time
import numpy as np, pandas as pd
from pathlib import Path
B = Path("/home/datalab/.ioc_estado/analisis")
LOG = open(B / "backtest_rpm.log", "a")
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
out = {}
for L in ("SAG1", "SAG2"):
    try:
        D = pd.read_parquet(B / f"backtest_peso2_{L}.parquet")
        D = D[(D.rpm > 7) & (D.rpm < 9.5) & (D.p_pv > 50)].dropna(subset=["p_pv", "axb", "Jb", "dias", "Jc", "tph", "ce"]).copy()
        D["rp"] = 100 * D.p_pv / D.tph
        peb = D.p_pv > (D.p_slot - D.p_delta.fillna(0)) - 30
        D["reg"] = np.where(D.sag, 0, np.where(peb, 1, 2))
        Z = D[["axb", "Jb", "dias"]].values.astype(float); Z = (Z - Z.mean(0)) / Z.std(0)
        idx = D.index.values; reg = D.reg.values; Jc = D.Jc.values; rpm = D.rpm.values
        Y = {0: D.tph.values, 1: D.rp.values, 2: D.ce.values}; mx = {0: True, 1: False, 2: False}
        jo = np.full(len(D), np.nan); ro = np.full(len(D), np.nan)
        t0 = D.index.min() + pd.Timedelta(days=60)
        for i in np.where(D.index >= t0)[0]:
            g = reg[i]; m = (idx < idx[i] - np.timedelta64(24, "h")) & (reg == g)
            if m.sum() < 150: continue
            j = np.where(m)[0]; nb = j[np.argsort(((Z[j] - Z[i]) ** 2).sum(1))[:400]]
            y = Y[g][nb]; b = np.round(Jc[nb]); best = None
            for bv in np.unique(b):
                s = y[b == bv]
                if len(s) < (10 if g == 0 else 25): continue
                v = s.mean()
                if best is None or (v > best[1] if mx[g] else v < best[1]): best = (bv, v)
            if best is None: continue
            jo[i] = best[0]
            k = nb[np.abs(Jc[nb] - best[0]) <= 2]; rb = np.floor(rpm[k] / 0.25) * 0.25; yk = Y[g][k]; bst = None
            for bv in np.unique(rb):
                s = yk[rb == bv]
                if len(s) < 15: continue
                v = s.mean()
                if bst is None or (v > bst[1] if mx[g] else v < bst[1]): bst = (bv, v)
            if bst is not None: ro[i] = bst[0] + 0.125
        D["Jc_obj"] = jo; D["rpm_rec"] = ro
        T = D.dropna(subset=["rpm_rec"]).copy()
        T.to_parquet(B / f"backtest_rpm_{L}.parquet")
        res = {}
        for g, nm, y in ((0, "SAG manda: TPH", "tph"), (1, "pebbles manda: % pebbles", "rp"), (2, "otro manda: kWh/t", "ce")):
            X = T[T.reg == g]
            if len(X) < 60: continue
            M = np.c_[np.ones(len(X)), X[["axb", "Jb", "dias", "Jc"]].values]
            bb, *_ = np.linalg.lstsq(M, X[y].values, rcond=None); e = X[y] - M @ bb
            dr = (X.rpm - X.rpm_rec).abs(); dj = (X.Jc - X.Jc_obj).abs()
            r = {"horas": len(X), "rpm_rec_mediana": round(float(X.rpm_rec.median()), 2), "rpm_real_mediana": round(float(X.rpm.median()), 2),
                 "rpm_rec_p10_p90": [round(float(X.rpm_rec.quantile(q)), 2) for q in (0.1, 0.9)],
                 "Jc_obj_mediana": round(float(X.Jc_obj.median()), 1)}
            c, l = e[dr <= 0.15], e[dr >= 0.4]
            r["rpm: cerca − lejos"] = round(float(c.mean() - l.mean()), 3) if len(c) > 20 and len(l) > 20 else None
            r["rpm: h cerca/lejos"] = [len(c), len(l)]
            c2, l2 = e[(dr <= 0.15) & (dj <= 1)], e[(dr >= 0.4) & (dj >= 2)]
            r["rpm+Jc: cerca − lejos"] = round(float(c2.mean() - l2.mean()), 3) if len(c2) > 20 and len(l2) > 20 else None
            r["rpm+Jc: h cerca/lejos"] = [len(c2), len(l2)]
            pc = {}
            for cp, Xc in X.groupby("CAMPANA"):
                ec = e.loc[Xc.index]; drc = dr.loc[Xc.index]
                cc, ll = ec[drc <= 0.15], ec[drc >= 0.4]
                if len(cc) > 15 and len(ll) > 15: pc[cp] = [round(float(cc.mean() - ll.mean()), 3), len(cc), len(ll)]
            r["por_campana"] = pc
            res[nm] = r
        out[L] = {"horas": len(T), "desde": str(T.index.min()), "regimen_%": {k: round(float(v), 1) for k, v in (T.reg.value_counts(normalize=True) * 100).items()}, **res}
        log(L, "listo")
    except Exception:
        import traceback; log("ERROR", L, traceback.format_exc()[-1500:])
json.dump(out, open(B / "backtest_rpm.json", "w"), ensure_ascii=False, indent=1, default=str)
log("fin")