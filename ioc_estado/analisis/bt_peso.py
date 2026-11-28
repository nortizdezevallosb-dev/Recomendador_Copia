import sys, json
import numpy as np, pandas as pd
from seeq import spy
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
import apc
A = '/home/datalab/.ioc_estado/'
N = apc.nombres()
SENS = 0.048
JPMAX = 36.5
ILIM = {"SAG1": 4000, "SAG2": 3950}
INI = {"SAG1": "2026-10-17", "SAG2": "2026-07-21"}
IEST = {"SAG1": "3ED263DB-FDDC-4B4E-AD4E-D194207A50BA", "SAG2": "54F94DAC-0FAB-47A7-824C-3C43E6994121"}
out = {}
for L in ("SAG2", "SAG1"):
    ks = ["tph", "peso", "peso_tg", "peso_hi_dcs", "peso_lo_dcs", "lim_oper", "rpm", "p_pv", "p_slot", "p_delta", "k_pv"]
    nm = {N[f"{L}.{k}"]: k for k in ks}
    nm[N["hopper"]] = "hopper"; nm[N["axb_al"]] = "axb"
    q = spy.search(pd.DataFrame({"Name": list(nm)}), quiet=True).drop_duplicates("Name")
    q = q[q.Name.isin(list(nm))]
    it = pd.concat([q[["ID"]], pd.DataFrame({"ID": [IEST[L]]})]).assign(Type="Signal").reset_index(drop=True)
    idn = dict(zip(q.ID, q.Name.map(nm))); idn[IEST[L]] = "I"
    R = spy.pull(it, start=INI[L], end=pd.Timestamp.now(tz="America/Lima"), grid="15min", header="ID", quiet=True)
    R = R.rename(columns=idn).apply(pd.to_numeric, errors="coerce")
    R.index = R.index.tz_convert("America/Lima").tz_localize(None)
    for k in ("peso_tg", "peso_hi_dcs", "peso_lo_dcs", "lim_oper", "p_slot", "p_delta"):
        if k in R: R[k] = R[k].ffill()
    D = R.resample("1h").mean()
    C = pd.read_parquet(A + f"estado_molino/estado/llenado_campana_{L}.parquet"); C.index = pd.to_datetime(C.index)
    D = D.join(C[["J", "Jb"]]); D["Jc"] = D.J * 100; D["Jb"] = D.Jb * 100
    D = D[(D.tph > 2500) & (D.rpm > 6) & (D.I > 2000)].dropna(subset=["Jc", "tph", "k_pv", "peso", "axb"])
    D["ce"] = D.k_pv * 1000 / D.tph if D.k_pv.median() < 100 else D.k_pv / D.tph
    plim = D.p_slot - D.p_delta.fillna(0)
    peb_lim = D.p_pv > plim - 30
    D["sag"] = (D.tph < D.lim_oper - 50) & ~peb_lim & (D.hopper < 80)
    D[["axb", "Jb", "Jc"]] = D[["axb", "Jb", "Jc"]].astype(float)
    Z = D[["axb", "Jb"]]; mu, sd = Z.mean(), Z.std()
    Zs = (Z - mu) / sd
    rec = []
    t0 = D.index.min() + pd.Timedelta(days=21)
    for t, r in D[D.index >= t0].iterrows():
        Hh = D[(D.index < t - pd.Timedelta("24h")) & (D.sag == r.sag)]
        if len(Hh) < 80: rec.append((t, np.nan)); continue
        d = np.sqrt(((Zs.loc[Hh.index] - Zs.loc[t]) ** 2).sum(1)).astype(float)
        nb = Hh.loc[d.nsmallest(min(300, len(Hh))).index]
        g = nb.groupby(nb.Jc.round())["tph" if r.sag else "ce"].agg(["size", "mean"])
        g = g[g["size"] >= (8 if r.sag else 20)]
        if g.empty: rec.append((t, np.nan)); continue
        jr = float(g["mean"].idxmax() if r.sag else g["mean"].idxmin())
        w = r.peso + (jr - r.Jc) / SENS
        lo = r.peso_lo_dcs + 5 if pd.notna(r.peso_lo_dcs) else -1e9
        hi = r.peso_hi_dcs - 30 if pd.notna(r.peso_hi_dcs) else 1e9
        wpm = r.peso + (JPMAX - r.Jc) / SENS - 60
        w = min(max(w, lo), hi, wpm)
        if r.I > ILIM[L] - 150: w = min(w, r.peso - 10)
        rec.append((t, w))
    S = pd.Series(dict(rec)).rename("w_rec").astype(float)
    T = D.join(S, how="inner").dropna(subset=["w_rec"])
    T["Jc_rec"] = T.Jc + (T.w_rec - T.peso) * SENS
    T["dist"] = (T.Jc - T.Jc_rec).abs()
    T.to_parquet(A + f"analisis/backtest_peso_{L}.parquet")
    res = {}
    for reg, y in ((True, "tph"), (False, "ce")):
        X = T[T.sag == reg]
        if len(X) < 60: continue
        M = np.c_[np.ones(len(X)), X[["axb", "rpm", "Jb"]].values]
        b, *_ = np.linalg.lstsq(M, X[y].values, rcond=None); e = X[y] - M @ b
        cerca, lejos = e[X.dist <= 0.5], e[X.dist >= 1.5]
        res["SAG manda (TPH)" if reg else "otro manda (kWh/t)"] = {
            "horas": len(X), "cerca_h": len(cerca), "lejos_h": len(lejos),
            "cerca_menos_lejos": round(float(cerca.mean() - lejos.mean()), 3) if len(cerca) and len(lejos) else None,
            "media": round(float(X[y].mean()), 2)}
    seg = {"rec_fuera_DCS_%": round(100 * float(((T.w_rec < T.peso_lo_dcs) | (T.w_rec > T.peso_hi_dcs)).mean()), 2),
           "horas_real_a_<60t_Pmax": int((T.peso > T.peso + (JPMAX - T.Jc) / SENS - 60).sum()),
           "horas_I_cerca_limite": int((T.I > ILIM[L] - 150).sum()),
           "rec_en_esas_horas_vs_peso": round(float((T.w_rec - T.peso)[T.I > ILIM[L] - 150].mean()), 1) if (T.I > ILIM[L] - 150).any() else None}
    ev = {}
    for a, b in (("2026-10-25 17:00", "2026-10-26 12:00"), ("2026-10-28 13:00", "2026-10-28 18:00"), ("2026-11-05 00:00", "2026-11-06 16:00")):
        x = T.loc[a:b]
        if len(x): ev[f"{a[5:16]}→{b[5:16]}"] = {"target_real": round(float(x.peso_tg.mean()), 0), "peso": round(float(x.peso.mean()), 0),
                                                "w_rec": round(float(x.w_rec.mean()), 0), "Jc": round(float(x.Jc.mean()), 1), "Jc_rec": round(float(x.Jc_rec.mean()), 1)}
    out[L] = {"horas_prueba": len(T), "desde": str(T.index.min()), "pct_SAG_manda": round(100 * float(T.sag.mean()), 1),
              "Jc_rec_mediana": round(float(T.Jc_rec.median()), 1), "Jc_real_mediana": round(float(T.Jc.median()), 1),
              "w_rec_menos_target_mediana": round(float((T.w_rec - T.peso_tg).median()), 1),
              "validacion": res, "seguridad": seg, "eventos": ev,
              "Jc_rec_por_regimen": T.groupby("sag").Jc_rec.median().round(1).to_dict()}
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))