import json, sys
from pathlib import Path
import numpy as np, pandas as pd
B = Path("/home/datalab/.ioc_estado"); sys.path[:0] = [str(B / "granulometria"), str(B / "app")]
import joblib, peso_v2 as pv
X = pv.base5(); M = joblib.load(B / "modelos" / "peso_v2.joblib"); CORTE = pv.CORTE
out = {}
for L in pv.L2:
    F = pv.feats(X, L); w = X[f"{L}.peso"]; on = X[f"{L}.tph"] > 2500; dcs = X[f"{L}.peso_hi_dcs"].ffill()
    te = on & (X.index >= CORTE) & F["w"].notna() & F["ss_w"].notna()
    r = {}
    for h in pv.HZ:
        st = h // 5
        pm = pd.Series(M[(L, h)]["m"]["max90"].predict(F[te]), index=F[te].index)
        alar = (w[te] + pm) >= dcs[te]
        bajo = (w < dcs).astype(float).rolling(6).min() == 1
        ep = (w >= dcs) & bajo.shift(1, fill_value=False) & on & (X.index >= CORTE)
        al = pd.Series(False, index=X.index); al.loc[alar.index] = alar.values
        ant = []
        for t in ep[ep].index:
            win = al.loc[t - pd.Timedelta(minutes=h): t - pd.Timedelta(minutes=5)]
            ant.append(int((t - win[win].index[0]).total_seconds() // 60) if win.any() else 0)
        ant = np.array(ant, float)
        ymax = w[::-1].rolling(st, min_periods=1).max()[::-1].shift(-1)
        hubo = (ymax >= dcs)[alar.index]
        al_h = alar.resample("1h").max(); ok_h = (alar & hubo).resample("1h").max()
        r[str(h)] = {"sobrecargas": int(len(ant)), "anticipadas": int((ant > 0).sum()),
                     "anticipacion_mediana_min": int(np.median(ant[ant > 0])) if (ant > 0).any() else None,
                     "horas_con_alarma": int(al_h.sum()), "horas_alarma_con_sobrecarga": int(ok_h.sum()),
                     "precision_horas_pct": round(100 * float(ok_h.sum()) / max(1, float(al_h.sum())), 0),
                     "pct_tiempo_en_alarma": round(100 * float(alar.mean()), 1)}
    lim = X[f"{L}.lim_oper"].ffill(); d = lim.diff(); apc_on = (X[f"{L}.modo"].round() == 1) & (X[f"{L}.status"].round() == 1)
    ev = d[(d.abs() >= 50) & on & apc_on & on.shift(-12, fill_value=False)].index
    sel, ult = [], None
    for t in ev:
        if ult is None or t - ult > pd.Timedelta("2h"):
            sel.append(t); ult = t
    ev = pd.DatetimeIndex(sel)
    tph = X[f"{L}.tph"]
    dT = (tph.shift(-12).rolling(6).mean() - tph.rolling(6).mean()).reindex(ev)
    dW = (w.shift(-12) - w).reindex(ev); dlim = d.reindex(ev)
    ctrl = (w.shift(-12) - w)[on & apc_on & (d.abs().rolling(24).max() < 1)].median()
    gt = (X[f"{L}.g0_tph"] * X[f"{L}.gm_tph"].fillna(1)).ffill(); tau = X[f"{L}.w_tau"].ffill().fillna(40)
    pred = pd.Series((gt * tau * (1 - np.exp(-60 / tau))).reindex(ev).values * dT.values, index=ev)
    ok = dW.notna() & dT.notna() & pred.notna()
    sube, baja = ok & (dlim > 0), ok & (dlim < 0)
    res = {"n": int(ok.sum()), "n_sube": int(sube.sum()), "n_baja": int(baja.sum())}
    for k, m in (("sube", sube), ("baja", baja)):
        if m.sum() >= 5:
            res[k] = {"d_target": round(float(dlim[m].median()), 0), "dTPH_real": round(float(dT[m].median()), 0),
                      "dPeso_60min": round(float((dW[m] - ctrl).median()), 1), "dPeso_apc": round(float(pred[m].median()), 1)}
    if ok.sum() >= 10:
        res["pendiente"] = round(float(np.polyfit(pred[ok], dW[ok] - ctrl, 1)[0]), 2)
        res["correlacion"] = round(float(np.corrcoef(pred[ok], dW[ok] - ctrl)[0, 1]), 2)
        res["t_por_100tph_obs"] = round(float(np.polyfit(dT[ok], dW[ok] - ctrl, 1)[0] * 100), 1)
    out[L] = {"sobrecarga": r, "que_pasa_si_target": res}
J = json.load(open(B / "app" / "peso_v2_metricas.json")); J["eval2"] = out
json.dump(J, open(B / "app" / "peso_v2_metricas.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False))