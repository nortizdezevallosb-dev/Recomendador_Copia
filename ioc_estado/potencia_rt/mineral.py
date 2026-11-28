from __future__ import annotations
import numpy as np
import pandas as pd
MAX_MIN = 60
CON_PROYECCION = ("Axb", "BWI")
SOSTENER = ("Cu alineado", "Cao alineado", "Cpy alineado", "publicable")
def completar(C: pd.DataFrame, max_min: int = MAX_MIN) -> tuple[pd.DataFrame, pd.Series]:
    C = C.copy()
    proy = pd.Series(0.0, index=C.index)
    ref = "Axb alineado" if "Axb alineado" in C else None
    if ref is None or C[ref].notna().sum() == 0:
        return C, proy
    t0 = C[ref].last_valid_index()
    if t0 == C.index[-1]:
        return C, proy
    if "publicable" in C and not (C.at[t0, "publicable"] >= 0.5):
        return C, proy
    cola = C.index[(C.index > t0) & (C.index <= t0 + pd.Timedelta(minutes=max_min))]
    if len(cola) == 0:
        return C, proy
    dt = ((cola - t0) / pd.Timedelta("1min")).to_numpy(float)
    for v in CON_PROYECCION:
        a = f"{v} alineado"
        if a not in C or pd.isna(C.at[t0, a]):
            continue
        x0 = float(C.at[t0, a])
        p60 = C.at[t0, f"{v} P60"] if f"{v} P60" in C else np.nan
        pend = 0.0 if pd.isna(p60) else (float(p60) - x0) / 60.0
        C.loc[cola, a] = C.loc[cola, a].where(C.loc[cola, a].notna(), x0 + pend * dt)
        p120 = C.at[t0, f"{v} P120"] if f"{v} P120" in C else np.nan
        if f"{v} P60" in C and pd.notna(p60):
            pend2 = 0.0 if pd.isna(p120) else (float(p120) - float(p60)) / 60.0
            C.loc[cola, f"{v} P60"] = C.loc[cola, f"{v} P60"].fillna(pd.Series(float(p60) + pend2 * dt, index=cola))
        if f"{v} P120" in C and pd.notna(p120):
            C.loc[cola, f"{v} P120"] = C.loc[cola, f"{v} P120"].fillna(float(p120))
    for c in SOSTENER:
        if c in C and pd.notna(C.at[t0, c]):
            C.loc[cola, c] = C.loc[cola, c].fillna(C.at[t0, c])
    proy.loc[cola] = dt
    return C, proy