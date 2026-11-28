from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "app")]
TZ = "America/Lima"
LOGF = open(B / "analisis" / "peso_v2.log", "a")
FE = B / "analisis" / "peso_v2_extra_5min.parquet"
CORTE = pd.Timestamp("2026-07-01")
HZ = (15, 30, 60, 120)
L2 = ("SAG1", "SAG2")
RET = {"SAG1": "ret1", "SAG2": "ret2"}
def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOGF, flush=True)
def extra():
    if FE.exists() and time.time() - FE.stat().st_mtime < 12 * 3600:
        return pd.read_parquet(FE)
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    from seeq import spy
    import apc
    N = apc.nombres()
    al = ["agua", "w_fut", "gr_p80", "gr_fin", "gr_i2", "gr_g6", "g0_rpm", "gm_rpm", "g0_agua", "gm_agua", "w_ss", "g0_tph", "gm_tph", "w_tau"]
    sub = {k: v for k, v in N.items() if k == "axb_al" or any(k == f"{L}.{a}" for L in L2 for a in al)}
    it = apc._buscar(spy, sub); inv = {v: k for k, v in sub.items()}
    partes, a = [], pd.Timestamp("2024-01-01")
    fin = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("5min")
    while a < fin:
        b = min(a + pd.DateOffset(months=4), fin)
        for _ in range(3):
            try:
                R = spy.pull(it, start=a.tz_localize(TZ), end=b.tz_localize(TZ), grid="5min", header="Name", quiet=True); break
            except Exception as e:
                log("reintento", a, str(e)[:200]); time.sleep(30)
                if len(sys.argv) > 1:
                    Sesion(sys.argv[1]).asegurar()
        R = R.loc[:, ~R.columns.duplicated()]
        R.index = R.index.tz_convert(TZ).tz_localize(None)
        partes.append(R.apply(pd.to_numeric, errors="coerce").rename(columns=inv).astype("float32"))
        log("extra", a.date(), b.date(), len(R)); a = b
    X = pd.concat(partes).sort_index(); X = X[~X.index.duplicated()]
    X.to_parquet(FE)
    return X
def base5():
    X = pd.read_parquet(B / "analisis" / "restr_1min_base.parquet")
    X = X[[c for c in X.columns if not c.startswith("__")]]
    fx = B / "analisis" / "prescr_extra_1min.parquet"
    if fx.exists():
        E = pd.read_parquet(fx)
        X = pd.concat([E[E.index < X.index[0]], X, E[E.index > X.index[-1]]]).sort_index()
        X = X[~X.index.duplicated(keep="last")]
    X5 = X.resample("5min").mean()
    E5 = extra()
    for c in E5.columns:
        if c not in X5 or X5[c].isna().mean() > 0.5:
            X5[c] = E5[c].reindex(X5.index)
    return X5.astype("float32")
def feats(X, L):
    g = lambda k: X[f"{L}.{k}"] if f"{L}.{k}" in X else pd.Series(np.nan, index=X.index, dtype="float32")
    G = lambda k: X[k] if k in X else pd.Series(np.nan, index=X.index, dtype="float32")
    w, tph, rpm = g("peso"), g("tph"), g("rpm")
    hi = g("w_slot").ffill() - g("w_delta").ffill().fillna(0)
    plim = g("p_slot").ffill() - g("p_delta").ffill().fillna(0)
    peb, ret = g("p_pv"), G(RET[L])
    cam = lambda k, a, b: g(k).where((g(k) > a) & (g(k) < b))
    gt = (g("g0_tph") * g("gm_tph").fillna(1)).ffill()
    F = pd.DataFrame({
        "w": w, "w_hi": w - hi, "w_dcs": w - g("peso_hi_dcs").ffill(), "w_tg": w - g("peso_tg").ffill(),
        "ss_w": g("w_ss") - w, "fut_w": g("w_fut") - w,
        "sl15": w - w.shift(3), "sl30": w - w.shift(6), "sl60": w - w.shift(12),
        "tph": tph, "tph_lim": tph - g("lim_oper").ffill(), "dtph15": tph - tph.shift(3), "dtph30": tph - tph.shift(6), "dtph60": tph - tph.shift(12),
        "rpm": rpm, "rpm_hol": g("rpm_hi").ffill() - rpm, "drpm15": rpm - rpm.shift(3), "drpm60": rpm - rpm.shift(12),
        "agua": g("agua"), "dag30": g("agua") - g("agua").shift(6),
        "peb": peb, "peb_hol": plim - peb, "dpeb15": peb - peb.shift(3), "dpeb30": peb - peb.shift(6),
        "ret": ret, "dret30": ret - ret.shift(6), "faja": G("faja"), "hopper": G("hopper"), "crkw": G("cr1").fillna(0) + G("cr2").fillna(0),
        "p80": cam("gr_p80", 5, 300), "finos": cam("gr_fin", 0, 100), "i2": cam("gr_i2", 0, 100), "axb": G("axb_al"),
        "gtau": gt * g("w_tau").ffill().fillna(40),
    })
    return F.astype("float32")
def main():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    import joblib
    log("inicio")
    X = base5(); log("datos", X.index[0], X.index[-1], len(X))
    modelos, met = {}, {"generado": f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}", "entreno": f"{X.index[0]:%d-%b-%Y} – 30-jun-2026",
                        "prueba": f"01-jul-2026 – {X.index[-1]:%d-%b-%Y}", "lineas": {}}
    for L in L2:
        F = feats(X, L); w = X[f"{L}.peso"]; on = X[f"{L}.tph"] > 2500
        hi = X[f"{L}.w_slot"].ffill() - X[f"{L}.w_delta"].ffill().fillna(0)
        met["lineas"][L] = {}
        for h in HZ:
            st = h // 5
            y = (w.shift(-st) - w)
            ymax = w[::-1].rolling(st, min_periods=1).max()[::-1].shift(-1) - w
            m = on & on.shift(-st, fill_value=False) & y.notna() & F["w"].notna() & F["ss_w"].notna()
            tr, te = m & (X.index < CORTE), m & (X.index >= CORTE)
            par = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=1.0)
            mod = {}
            for q in (0.1, 0.5, 0.9):
                mod[f"q{int(q*100)}"] = HGB(loss="quantile", quantile=q, **par).fit(F[tr], y[tr])
            mod["max90"] = HGB(loss="quantile", quantile=0.9, **par).fit(F[tr], ymax[tr])
            p = {k: pd.Series(v.predict(F[te]), index=F[te].index) for k, v in mod.items()}
            yt, ymt = y[te], ymax[te]
            mae = float((p["q50"] - yt).abs().mean()); per = float(yt.abs().mean())
            cob = float(((yt >= p["q10"]) & (yt <= p["q90"])).mean())
            big = yt.abs() > 15
            bajo = (F.loc[te, "w_hi"] <= -5)
            real = bajo & ((w[te] + ymt) >= hi[te])
            alar = bajo & ((w[te] + p["max90"]) >= hi[te])
            tp_, fp_, fn_ = int((real & alar).sum()), int((alar & ~real).sum()), int((real & ~alar).sum())
            cruz = (w >= hi) & (w.shift(1) < hi) & ((w < hi).astype(float).rolling(6).min() == 1).shift(1, fill_value=False)
            cruz = cruz[(X.index >= CORTE) & on.values]
            al_full = pd.Series(False, index=X.index); al_full.loc[alar.index] = alar.values
            ant = []
            for t in cruz[cruz].index:
                win = al_full.loc[t - pd.Timedelta(minutes=h): t - pd.Timedelta(minutes=5)]
                ant.append(int((t - win[win].index[0]).total_seconds() // 60) if win.any() else 0)
            ant = np.array(ant, dtype=float)
            met["lineas"][L][str(h)] = {
                "n_prueba": int(te.sum()), "mae_p50": round(mae, 1), "mae_persistencia": round(per, 1),
                "mejora_pct": round(100 * (1 - mae / per), 0) if per else None, "cobertura_p10_p90": round(100 * cob, 0),
                "mae_cambios_15t": round(float((p["q50"] - yt)[big].abs().mean()), 1), "persist_cambios_15t": round(float(yt[big].abs().mean()), 1),
                "signo": round(100 * float((np.sign(p["q50"]) == np.sign(yt))[yt.abs() > 5].mean()), 0),
                "alarma_limite": {"aciertos": tp_, "falsas": fp_, "perdidas": fn_,
                                  "precision": round(100 * tp_ / max(1, tp_ + fp_), 0), "recall": round(100 * tp_ / max(1, tp_ + fn_), 0)},
                "cruces_prueba": int(len(ant)), "cruces_anticipados": int((ant > 0).sum()),
                "anticipacion_mediana_min": int(np.median(ant[ant > 0])) if (ant > 0).any() else None,
            }
            modelos[(L, h)] = {"m": mod, "feats": list(F.columns), **met["lineas"][L][str(h)]}
            log(L, h, json.dumps(met["lineas"][L][str(h)], ensure_ascii=False))
        tph = X[f"{L}.tph"]; gt = (X[f"{L}.g0_tph"] * X[f"{L}.gm_tph"].fillna(1)).ffill(); tau = X[f"{L}.w_tau"].ffill().fillna(40)
        d_pre = tph.rolling(6).mean(); d_post = tph.shift(-12).rolling(6).mean()
        esc = (d_post - d_pre); paso = esc.abs() >= 80
        ev, ult = [], None
        for t in esc[paso & on & on.shift(-12, fill_value=False)].index:
            if ult is None or t - ult > pd.Timedelta("2h"):
                ev.append(t); ult = t
        ev = pd.DatetimeIndex(ev)
        obs = (w.shift(-12) - w).reindex(ev)
        ctrl = (w.shift(-12) - w)[on & (esc.abs() < 20)].median()
        pred = (gt * tau * esc * (1 - np.exp(-60 / tau))).reindex(ev)
        ok = obs.notna() & pred.notna() & (pred.abs() > 1)
        if ok.sum() >= 10:
            a = float(np.polyfit(pred[ok], obs[ok] - ctrl, 1)[0]); r = float(np.corrcoef(pred[ok], obs[ok] - ctrl)[0, 1])
        else:
            a = r = None
        met["lineas"][L]["que_pasa_si"] = {"n_escalones": int(ok.sum()), "pendiente_obs_vs_apc": None if a is None else round(a, 2),
                                           "correlacion": None if r is None else round(r, 2),
                                           "peso_60min_por_100tph_apc": round(float((gt * tau * 100 * (1 - np.exp(-60 / tau))).tail(2000).median()), 1),
                                           "factor_calibracion": None if a is None else round(a, 2)}
        log(L, "que_pasa_si", met["lineas"][L]["que_pasa_si"])
    joblib.dump(modelos, B / "modelos" / "peso_v2.joblib")
    json.dump(met, open(B / "app" / "peso_v2_metricas.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("fin")
if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("ERROR", traceback.format_exc()); raise