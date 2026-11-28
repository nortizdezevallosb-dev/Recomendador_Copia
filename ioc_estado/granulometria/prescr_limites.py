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
LOGF = open(B / "analisis" / "prescr_limites.log", "a")
FB = B / "analisis" / "restr_1min_base.parquet"
FX = B / "analisis" / "prescr_extra_1min.parquet"
ALIAS = ["tph", "status", "modo", "w_slot", "w_delta", "w_ss", "p_slot", "p_delta", "p_pv", "rpm", "rpm_hi", "lim_oper",
         "peso", "peso_hi_dcs", "peso_lo_dcs", "peso_tg", "opt"]
L2 = ("SAG1", "SAG2")
def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOGF, flush=True)
def bajar_extra():
    if FX.exists() and time.time() - FX.stat().st_mtime < 6 * 3600:
        return pd.read_parquet(FX)
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    from seeq import spy
    import apc
    N = apc.nombres()
    sub = {k: v for k, v in N.items() if k in ("hopper", "faja") or any(k == f"{L}.{a}" for L in L2 for a in ALIAS)}
    it = apc._buscar(spy, sub)
    inv = {v: k for k, v in sub.items()}
    tramos = [(pd.Timestamp("2024-01-01") + pd.DateOffset(months=m), pd.Timestamp("2024-01-01") + pd.DateOffset(months=m + 1)) for m in range(6)]
    tramos += [(pd.Timestamp("2026-10-27"), pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min"))]
    partes = []
    for a, b in tramos:
        R = None
        for _ in range(3):
            try:
                R = spy.pull(it, start=a.tz_localize(TZ), end=b.tz_localize(TZ), grid="1min", header="Name", quiet=True); break
            except Exception as e:
                log("reintento", a, str(e)[:200]); time.sleep(30)
                if len(sys.argv) > 1:
                    Sesion(sys.argv[1]).asegurar()
        if R is not None and len(R):
            R = R.loc[:, ~R.columns.duplicated()]
            R.index = R.index.tz_convert(TZ).tz_localize(None)
            R = R.apply(pd.to_numeric, errors="coerce").rename(columns=inv).astype("float32")
            partes.append(R)
            log("tramo", a.date(), b.date(), len(R), "cobertura tph SAG1", round(float(R.get("SAG1.tph", pd.Series(dtype=float)).notna().mean()), 2))
    X = pd.concat(partes).sort_index() if partes else pd.DataFrame()
    X.to_parquet(FX)
    return X
def analizar(X, L):
    g = lambda k: X[f"{L}.{k}"] if f"{L}.{k}" in X else pd.Series(np.nan, index=X.index)
    tph, rpm, rhi, w = g("tph"), g("rpm"), g("rpm_hi").ffill(), g("peso")
    whi = (g("w_slot").ffill() - g("w_delta").ffill().fillna(0))
    plim = g("p_slot").ffill() - g("p_delta").ffill().fillna(0)
    on = (tph > 2000) & (g("modo").ffill().round() == 1) & (g("status").ffill().round() == 1)
    pre = tph.rolling(30, min_periods=20).mean()
    post = tph.shift(-90).rolling(60, min_periods=40).mean()
    dT = post - pre
    dlim = g("lim_oper").ffill().shift(-90) - g("lim_oper").ffill()
    run_ok = on.rolling(30).min().fillna(0).astype(bool) & on[::-1].rolling(90).min()[::-1].fillna(0).astype(bool)
    fw = lambda s: s[::-1].rolling(90, min_periods=1).max()[::-1].shift(-1)
    r_dcs = fw((w >= g("peso_hi_dcs").ffill()).astype(float))
    r_peb = fw((g("p_pv") >= plim).astype(float))
    r_faja = fw((X["faja"] >= 1400).astype(float)) if "faja" in X else pd.Series(np.nan, index=X.index)
    caida = ((pre - tph) >= 150).astype(int).rolling(5).min()
    r_caida = fw(caida.astype(float))
    w_ata = (w.rolling(15).mean() >= whi - 10)
    v_ata = (rpm.rolling(15).mean() >= rhi - 0.03)
    hol_peb = (plim - g("p_pv").rolling(15).mean())
    hol_faja = 1400 - X["faja"].rolling(15).mean() if "faja" in X else pd.Series(np.nan, index=X.index)
    d_rhi, d_whi = rhi.diff(), whi.diff()
    quieto = (d_rhi.abs().rolling(120, min_periods=1).max().shift(-90).fillna(0) < 0.01) & \
             (d_whi.abs().rolling(120, min_periods=1).max().shift(-90).fillna(0) < 1)
    out = {}
    for nom, d, umbral, unidad, paso in (("velocidad", d_rhi, 0.05, "rpm", 0.1), ("peso", d_whi, 5.0, "t", 10.0)):
        ev = d[(d >= umbral) & run_ok & dT.notna()]
        sel, ult = [], None
        for t in ev.index:
            if ult is None or (t - ult) > pd.Timedelta("60min"):
                sel.append(t); ult = t
        ev = ev.loc[sel]
        ctrl_m = run_ok & quieto & dT.notna()
        res = {"n": int(len(ev)), "desde": f"{X.index[0]:%b-%Y}", "hasta": f"{X.index[-1]:%b-%Y}", "unidad": unidad}
        if len(ev) < 5:
            out[nom] = res; continue
        for clave, filtro in (("todos", pd.Series(True, index=ev.index)),
                              ("con_restriccion", (w_ata if nom == "velocidad" else v_ata | w_ata).reindex(ev.index).fillna(False)),
                              ("sin_cambio_target", (dlim.reindex(ev.index).abs() < 20))):
            e = ev[filtro.values]
            if len(e) < 5:
                res[clave] = {"n": int(len(e))}; continue
            st = w_ata
            c = dT[ctrl_m & (st == bool(st.reindex(e.index).mean() > 0.5))].iloc[::15]
            de, dc = dT.reindex(e.index).values, c.values
            efecto = float(np.nanmean(de) - np.nanmean(dc))
            r = np.random.default_rng(7)
            bs = [np.nanmean(r.choice(de, len(de))) - np.nanmean(r.choice(dc, min(len(dc), 3000))) for _ in range(1500)]
            tam_med = float(np.nanmedian(e.values))
            res[clave] = {
                "n": int(len(e)), "dTPH_evento": round(float(np.nanmean(de)), 0), "dTPH_control": round(float(np.nanmean(dc)), 0),
                "efecto_tph": round(efecto, 0), "ic90": [round(float(np.percentile(bs, 5)), 0), round(float(np.percentile(bs, 95)), 0)],
                "cambio_mediano": round(tam_med, 2), "efecto_por_paso": round(efecto / tam_med * paso, 0) if tam_med else None, "paso": paso,
                "pct_tph_sube": round(100 * float(np.nanmean(de > 0)), 0),
                "riesgo_evento": {k: round(100 * float(np.nanmean(s.reindex(e.index).values)), 1) for k, s in
                                  (("peso_dcs", r_dcs), ("pebbles", r_peb), ("faja", r_faja), ("caida_tph", r_caida))},
                "riesgo_control": {k: round(100 * float(np.nanmean(s[c.index].values)), 1) for k, s in
                                   (("peso_dcs", r_dcs), ("pebbles", r_peb), ("faja", r_faja), ("caida_tph", r_caida))},
            }
        seg = {}
        hp, hf = hol_peb.reindex(ev.index), hol_faja.reindex(ev.index)
        for k, f in (("pebbles_holgura_>=50", hp >= 50), ("pebbles_holgura_<50", hp < 50),
                     ("faja_holgura_>=100", hf >= 100), ("faja_holgura_<100", hf < 100)):
            e = ev[f.fillna(False).values]
            if len(e) >= 5:
                seg[k] = {"n": int(len(e)), "dTPH_evento": round(float(np.nanmean(dT.reindex(e.index))), 0),
                          "riesgo_peso_dcs": round(100 * float(np.nanmean(r_dcs.reindex(e.index))), 1),
                          "riesgo_caida": round(100 * float(np.nanmean(r_caida.reindex(e.index))), 1)}
        res["segmentos"] = seg
        res["por_anio"] = {str(y): int((ev.index.year == y).sum()) for y in sorted(set(ev.index.year))}
        out[nom] = res
    return out
def main():
    log("inicio")
    X = pd.read_parquet(FB)
    X = X[[c for c in X.columns if not c.startswith("__")]]
    try:
        E = bajar_extra()
        if len(E):
            X = pd.concat([E[E.index < X.index[0]], X, E[E.index > X.index[-1]]]).sort_index()
            X = X[~X.index.duplicated(keep="last")]
    except Exception as e:
        log("extra falló", str(e)[:300])
    X = X.astype("float32")
    log("datos", X.index[0], X.index[-1], len(X))
    out = {"generado": f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}", "periodo": f"{X.index[0]:%d-%b-%Y} – {X.index[-1]:%d-%b-%Y}",
           "metodo": "diferencia en diferencias",
           "cobertura_por_mes": {f"{k:%Y-%m}": round(float(v), 2) for k, v in X["SAG1.tph"].notna().resample("MS").mean().items()},
           "lineas": {L: analizar(X, L) for L in L2}}
    json.dump(out, open(B / "app" / "prescr_limites.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("fin")
if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("ERROR", traceback.format_exc()); raise