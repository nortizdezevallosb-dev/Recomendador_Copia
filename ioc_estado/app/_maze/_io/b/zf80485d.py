from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/peso2.py'
from pathlib import Path
import numpy as np
import pandas as pd
RUTA = Path("/home/datalab/.ioc_estado/modelos/peso_v2.joblib")
HZ = (15, 30, 60, 120)
RET = {"SAG1": "ret149", "SAG2": "ret178"}
_M = {}
def _carga():
    if "m" not in _M or _M.get("mt") != RUTA.stat().st_mtime:
        import joblib
        _M["m"], _M["mt"] = joblib.load(RUTA), RUTA.stat().st_mtime
    return _M["m"]
def feats(X, L):
    nan = pd.Series(np.nan, index=X.index, dtype="float32")
    g = lambda k: X[f"{L}.{k}"] if f"{L}.{k}" in X else nan
    G = lambda k: X[k] if k in X else nan
    w, tph, rpm = g("peso"), g("tph"), g("rpm")
    hi = g("w_slot").ffill() - g("w_delta").ffill().fillna(0)
    plim = g("p_slot").ffill() - g("p_delta").ffill().fillna(0)
    peb, ret = g("p_pv"), G(RET[L])
    cam = lambda k, a, b: g(k).where((g(k) > a) & (g(k) < b))
    gt = (g("g0_tph") * g("gm_tph").fillna(1)).ffill()
    return pd.DataFrame({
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
    }).astype("float32")
def predecir(X1: pd.DataFrame, L: str) -> dict:
    M = _carga()
    X5 = X1.iloc[-24 * 60:].resample("5min").mean()
    F = feats(X5, L)
    f = F.iloc[[-1]]
    if f["w"].isna().iloc[0] or f["ss_w"].isna().iloc[0]:
        return {"error": "sin peso o sin proyección del APC"}
    w = float(f["w"].iloc[0])
    t0 = X5.index[-1]
    out = {"t0": f"{t0:%Y-%m-%d %H:%M}", "peso": round(w, 1), "h": list(HZ), "t": [], "p10": [], "p50": [], "p90": []}
    for h in HZ:
        d = M.get((L, h))
        if not d:
            continue
        ff = f[d["feats"]]
        q = {k: float(d["m"][k].predict(ff)[0]) for k in ("q10", "q50", "q90")}
        lo, mi, hi = sorted([q["q10"], q["q50"], q["q90"]])
        out["t"].append(f"{t0 + pd.Timedelta(minutes=h):%Y-%m-%d %H:%M}")
        out["p10"].append(round(w + lo, 1)); out["p50"].append(round(w + mi, 1)); out["p90"].append(round(w + hi, 1))
    d15 = M.get((L, 15))
    if d15:
        mx = w + float(d15["m"]["max90"].predict(f[d15["feats"]])[0])
        dcs = X1[f"{L}.peso_hi_dcs"].dropna()
        hd = float(dcs.iloc[-1]) if len(dcs) else None
        out["max15_p90"] = round(mx, 1)
        out["hi_dcs"] = hd
        out["riesgo_dcs15"] = bool(hd is not None and mx >= hd and w < hd)
        out["valid"] = {"anticipa_pct": 88 if L == "SAG1" else 89, "aviso_min": 10, "aciertan_pct": 38 if L == "SAG1" else 35}
    return out