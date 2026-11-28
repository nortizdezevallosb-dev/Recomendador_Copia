import sys, json, time
import numpy as np, pandas as pd
from pathlib import Path
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "app"), str(B / "estado_molino")]
from sesion import Sesion
if len(sys.argv) > 1:
    Sesion(sys.argv[1]).asegurar()
from seeq import spy
import apc
N = apc.nombres()
SENS, JPMAX = 0.048, 36.5
ILIM = {"SAG1": 4000, "SAG2": 3950}
IEST = {"SAG1": "3ED263DB-FDDC-4B4E-AD4E-D194207A50BA", "SAG2": "54F94DAC-0FAB-47A7-824C-3C43E6994121"}
AXB = {"SAG1": "IOC.PILECAM.SAG1.AXB", "SAG2": "IOC.PILECAM.SAG2.AXB"}
LOG = open(B / "analisis" / "backtest_peso2.log", "a")
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
out = {}
for L in ("SAG1", "SAG2"):
    try:
        ks = ["tph", "peso", "peso_tg", "peso_hi_dcs", "peso_lo_dcs", "lim_oper", "rpm", "p_pv", "p_slot", "p_delta", "k_pv"]
        nm = {N[f"{L}.{k}"]: k for k in ks}; nm[N["hopper"]] = "hopper"; nm[AXB[L]] = "axb"
        q = spy.search(pd.DataFrame({"Name": list(nm)}), quiet=True).drop_duplicates("Name"); q = q[q.Name.isin(list(nm))]
        it = pd.concat([q[["ID"]], pd.DataFrame({"ID": [IEST[L]]})]).assign(Type="Signal").reset_index(drop=True)
        idn = dict(zip(q.ID, q.Name.map(nm))); idn[IEST[L]] = "I"
        partes = []
        for a, b in zip(pd.date_range("2024-01-01", periods=12, freq="QS"), pd.date_range("2024-04-01", periods=12, freq="QS")):
            if a > pd.Timestamp.now(): break
            R = spy.pull(it, start=a.tz_localize("America/Lima"), end=min(b, pd.Timestamp.now()).tz_localize("America/Lima"), grid="15min", header="ID", quiet=True)
            R = R.rename(columns=idn).apply(pd.to_numeric, errors="coerce"); R.index = R.index.tz_convert("America/Lima").tz_localize(None)
            partes.append(R); log(L, "leído", a.date(), len(R))
        R = pd.concat(partes).sort_index(); R = R[~R.index.duplicated()]
        for k in ("peso_tg", "peso_hi_dcs", "peso_lo_dcs", "lim_oper", "p_slot", "p_delta"):
            if k in R: R[k] = R[k].ffill()
        D = R.resample("1h").mean()
        C = pd.read_parquet(B / "analisis" / f"llenado_hist_{L}.parquet"); C.index = pd.to_datetime(C.index)
        C = C[~C.index.duplicated(keep="last")]
        ini_c = C.reset_index().groupby("CAMPANA")[C.index.name or "index"].min()
        D = D.join(C[["J", "Jb", "CAMPANA"]]); D["Jc"] = D.J * 100; D["Jb"] = D.Jb * 100
        D["dias"] = (D.index - D.CAMPANA.map(ini_c)).dt.total_seconds() / 86400
        D = D[(D.tph > 2500) & (D.rpm > 6) & (D.I > 2000) & (D.Jc > 15) & (D.Jc < 45)].dropna(subset=["Jc", "Jb", "tph", "k_pv", "peso", "axb", "dias"])
        D["ce"] = D.k_pv * 1000 / D.tph if D.k_pv.median() < 100 else D.k_pv / D.tph
        peb = D.p_pv > (D.p_slot - D.p_delta.fillna(0)) - 30
        D["sag"] = (D.tph < D.lim_oper - 50) & ~peb.fillna(False) & (D.hopper < 80)
        D = D.astype({c: float for c in ["axb", "Jb", "Jc", "dias", "tph", "ce", "peso"]})
        log(L, "horas en operación", len(D), "SAG manda %", round(100 * D.sag.mean(), 1))
        Z = D[["axb", "Jb", "dias"]].values; Z = (Z - Z.mean(0)) / Z.std(0)
        idx = D.index.values; sag = D.sag.values; Jc = D.Jc.values; tph = D.tph.values; ce = D.ce.values
        t0 = D.index.min() + pd.Timedelta(days=60)
        wr = np.full(len(D), np.nan)
        for i in np.where(D.index >= t0)[0]:
            m = (idx < idx[i] - np.timedelta64(24, "h")) & (sag == sag[i])
            if m.sum() < 150: continue
            j = np.where(m)[0]; d = ((Z[j] - Z[i]) ** 2).sum(1)
            nb = j[np.argsort(d)[:400]]
            bins = np.round(Jc[nb]); y = tph[nb] if sag[i] else ce[nb]
            best, val = None, None
            for bv in np.unique(bins):
                s = y[bins == bv]
                if len(s) < (10 if sag[i] else 25): continue
                v = s.mean()
                if best is None or (v > val if sag[i] else v < val): best, val = bv, v
            if best is None: continue
            r = D.iloc[i]
            w = r.peso + (best - r.Jc) / SENS
            w = min(w, r.peso + (JPMAX - r.Jc) / SENS - 60)
            if r.I > ILIM[L] - 150: w = min(w, r.peso - 10)
            if pd.notna(r.peso_hi_dcs): w = min(w, r.peso_hi_dcs - 30)
            if pd.notna(r.peso_lo_dcs): w = max(w, r.peso_lo_dcs + 5)
            wr[i] = w
        D["w_rec"] = wr
        T = D.dropna(subset=["w_rec"]).copy()
        T["Jc_rec"] = T.Jc + (T.w_rec - T.peso) * SENS; T["dist"] = (T.Jc - T.Jc_rec).abs()
        T.to_parquet(B / "analisis" / f"backtest_peso2_{L}.parquet")
        def valida(X):
            res = {}
            for reg, y in ((True, "tph"), (False, "ce")):
                Y = X[X.sag == reg]
                if len(Y) < 60: continue
                M = np.c_[np.ones(len(Y)), Y[["axb", "rpm", "Jb", "dias"]].values]
                bb, *_ = np.linalg.lstsq(M, Y[y].values, rcond=None); e = Y[y] - M @ bb
                c, l = e[Y.dist <= 0.5], e[Y.dist >= 1.5]
                res["SAG manda: TPH" if reg else "otro manda: kWh/t"] = {"horas": len(Y), "cerca_h": len(c), "lejos_h": len(l),
                    "cerca_menos_lejos": round(float(c.mean() - l.mean()), 3) if len(c) > 20 and len(l) > 20 else None,
                    "media": round(float(Y[y].mean()), 2)}
            return res
        out[L] = {"horas_prueba": len(T), "desde": str(T.index.min()), "pct_SAG_manda": round(100 * float(T.sag.mean()), 1),
                  "Jc_rec_mediana": round(float(T.Jc_rec.median()), 1), "Jc_real_mediana": round(float(T.Jc.median()), 1),
                  "w_rec_menos_target_mediana": round(float((T.w_rec - T.peso_tg).median()), 1),
                  "fuera_DCS_%": round(100 * float(((T.w_rec < T.peso_lo_dcs - 0.1) | (T.w_rec > T.peso_hi_dcs + 0.1)).mean()), 2),
                  "validacion_total": valida(T),
                  "por_campana": {c: {"horas": len(x), "Jc_real": round(float(x.Jc.median()), 1), "Jc_rec": round(float(x.Jc_rec.median()), 1), **valida(x)}
                                  for c, x in T.groupby("CAMPANA")}}
        log(L, "listo", json.dumps(out[L], default=str)[:300])
    except Exception:
        import traceback; log("ERROR", L, traceback.format_exc()[-1500:])
json.dump(out, open(B / "analisis" / "backtest_peso2.json", "w"), ensure_ascii=False, indent=1, default=str)
log("fin")