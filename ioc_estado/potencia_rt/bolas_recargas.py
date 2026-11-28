from __future__ import annotations
import pandas as pd
UMB_RUIDO_KG = 20.0
GAP = pd.Timedelta("30min")
MASA_MIN_KG = 1000.0
COLS = ["id_evento", "molino", "inicio", "fin", "masa_kg",
        "n_saltos", "duracion_min", "estado", "t_base", "kg_base"]
def detectar_recargas(serie: pd.Series, molino: str,
                      ahora: pd.Timestamp | None = None,
                      umb_ruido: float = UMB_RUIDO_KG,
                      gap: pd.Timedelta = GAP,
                      masa_min: float = MASA_MIN_KG,
                      previo: tuple | None = None) -> pd.DataFrame:
    s = pd.to_numeric(serie, errors="coerce").dropna().sort_index()
    if previo is not None and (s.empty or previo[0] < s.index[0]):
        s = pd.concat([pd.Series([float(previo[1])], index=[previo[0]]), s])
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 2:
        return pd.DataFrame(columns=COLS)
    ahora = ahora if ahora is not None else s.index[-1]
    d = s.diff()
    inc = d.clip(lower=0)
    reset = d < -umb_ruido
    inc[reset] = s[reset]
    inc = inc.where(inc > umb_ruido, 0.0).fillna(0.0)
    pos = inc[inc > 0]
    if pos.empty:
        return pd.DataFrame(columns=COLS)
    grupo = (pos.index.to_series().diff() > gap).cumsum().to_numpy()
    _pos_i = s.index.get_indexer(pos.index)
    _base_t = s.index[_pos_i - 1]
    _base_v = s.to_numpy()[_pos_i - 1]
    e = pd.DataFrame({"t": pos.index, "masa": pos.to_numpy(), "g": grupo,
                      "tb": _base_t, "vb": _base_v})
    ev = (e.groupby("g")
           .agg(inicio=("t", "min"), fin=("t", "max"),
                masa_kg=("masa", "sum"), n_saltos=("masa", "size"),
                t_base=("tb", "first"), kg_base=("vb", "first"))
           .reset_index(drop=True))
    ev["duracion_min"] = (ev["fin"] - ev["inicio"]).dt.total_seconds() / 60
    ev["estado"] = ["abierto" if (ahora - f) < gap else "cerrado" for f in ev["fin"]]
    ev = ev[(ev["estado"] == "abierto") | (ev["masa_kg"] >= masa_min)]
    ev.insert(0, "molino", molino)
    ev.insert(0, "id_evento", molino + "|" + ev["inicio"].astype(str))
    return ev[COLS].reset_index(drop=True)
def actualizar_eventos(historico: pd.DataFrame, nuevos: pd.DataFrame) -> pd.DataFrame:
    if historico is None or historico.empty:
        return nuevos.copy()
    historico = historico[historico["estado"] != "abierto"]
    todo = pd.concat([historico, nuevos], ignore_index=True)
    return consolidar(todo.drop_duplicates("id_evento", keep="last"))
def consolidar(ev: pd.DataFrame, gap: pd.Timedelta = GAP) -> pd.DataFrame:
    if ev is None or ev.empty:
        return ev
    ev = ev.copy()
    ev["inicio"] = pd.to_datetime(ev["inicio"]); ev["fin"] = pd.to_datetime(ev["fin"])
    out = []
    for mol, g in ev.sort_values(["molino", "inicio"]).groupby("molino", sort=False):
        nuevo_grupo = g["inicio"] > (g["fin"].cummax().shift() + gap)
        for _, c in g.groupby(nuevo_grupo.cumsum()):
            r = c.loc[c["masa_kg"].idxmax()].copy()
            r["inicio"], r["fin"] = c["inicio"].min(), c["fin"].max()
            r["id_evento"] = f"{mol}|{r['inicio']}"
            if (c["estado"] == "abierto").any():
                r["estado"] = "abierto"
            out.append(r)
    return pd.DataFrame(out)[ev.columns].sort_values(["molino", "inicio"]).reset_index(drop=True)
def inicio_ventana(historico: pd.DataFrame, ultima_lectura: pd.Timestamp):
    if historico is not None and not historico.empty:
        abiertos = historico[historico["estado"] == "abierto"]
        if not abiertos.empty:
            fila = abiertos.sort_values("t_base").iloc[0]
            return fila["t_base"], None
    return ultima_lectura, None
def por_turno(eventos: pd.DataFrame, hora_inicio: int = 7,
              marca: str = "inicio") -> pd.DataFrame:
    ev = eventos[eventos["estado"] == "cerrado"].copy()
    off = pd.Timedelta(hours=hora_inicio)
    ev["turno_inicio"] = (ev[marca] - off).dt.floor("12h") + off
    return (ev.groupby(["turno_inicio", "molino"])
              .agg(recargas=("masa_kg", "size"), masa_kg=("masa_kg", "sum"))
              .reset_index())
VENTANAS_H = (4, 12, 24)
MARCA_RECARGA = "inicio"
def features_bolas(eventos: pd.DataFrame, idx: pd.DatetimeIndex,
                   molino: str, ventanas_h=VENTANAS_H,
                   marca: str = MARCA_RECARGA) -> pd.DataFrame:
    if marca not in ("inicio", "fin"):
        raise ValueError(f"marca debe ser 'inicio' o 'fin', no {marca!r}")
    idx = pd.DatetimeIndex(idx)
    freq = pd.Timedelta(idx[1] - idx[0])
    pre = molino.replace(" ", "")
    ev = eventos[eventos["molino"] == molino].sort_values(marca)
    out = pd.DataFrame(index=idx)
    fila = ev[marca].dt.floor(freq)
    out[f"{pre}_recarga_kg"] = (ev.groupby(fila)["masa_kg"].sum()
                                  .reindex(idx).fillna(0.0))
    out[f"{pre}_n_recargas"] = (ev.groupby(fila).size()
                                  .reindex(idx).fillna(0).astype("int16"))
    en = pd.Series(0, index=idx, dtype="int8")
    for a, b in zip(ev["inicio"].dt.floor(freq), ev["fin"].dt.floor(freq)):
        en.loc[a:b] = 1
    out[f"{pre}_en_recarga"] = en
    ult = pd.merge_asof(pd.DataFrame({"t": idx}),
                        ev[["masa_kg"]].assign(t=fila.values)
                          .groupby("t", as_index=False)["masa_kg"].sum(),
                        on="t", direction="backward")
    t_ult = pd.merge_asof(pd.DataFrame({"t": idx}),
                          pd.DataFrame({"t": fila.values, "t_ult": fila.values})
                            .drop_duplicates("t"),
                          on="t", direction="backward")["t_ult"]
    out[f"{pre}_kg_ultima_recarga"] = ult["masa_kg"].to_numpy()
    out[f"{pre}_min_desde_recarga"] = ((idx - pd.DatetimeIndex(t_ult))
                                       .total_seconds() / 60).to_numpy()
    for h in ventanas_h:
        out[f"{pre}_kg_ult_{h}h"] = (out[f"{pre}_recarga_kg"]
                                     .rolling(f"{h}h", closed="right").sum())
    return out
def agg_bolas(columnas) -> dict:
    reglas = {}
    for c in columnas:
        if c.endswith(("_recarga_kg", "_n_recargas")):
            reglas[c] = "sum"
        elif c.endswith("_en_recarga"):
            reglas[c] = "max"
        else:
            reglas[c] = "last"
    return reglas
if __name__ == "__main__":
    t0 = pd.Timestamp("2026-09-11 07:00")
    idx, val = [t0], [0.0]
    for k in range(1, 15):
        idx.append(t0 + pd.Timedelta(hours=1, minutes=k)); val.append(12069.7 * k / 14)
    for h in range(2, 9):
        idx.append(t0 + pd.Timedelta(hours=h)); val.append(12069.7)
    idx.append(t0 + pd.Timedelta(hours=9)); val.append(12069.7 + 102.2)
    for k in range(1, 12):
        idx.append(t0 + pd.Timedelta(hours=10, minutes=k)); val.append(12171.9 + 10000 * k / 11)
    s = pd.Series(val, index=idx)
    ev = detectar_recargas(s, "SAG 1")
    print(ev[["inicio", "masa_kg", "n_saltos", "estado"]])
    assert len(ev) == 2 and round(ev["masa_kg"].sum()) == 22070
    corte = t0 + pd.Timedelta(hours=10, minutes=5)
    h1 = detectar_recargas(s[:corte], "SAG 1", ahora=corte)
    assert h1["estado"].iloc[-1] == "abierto"
    desde, previo = inicio_ventana(h1, corte)
    h2 = actualizar_eventos(h1, detectar_recargas(s[desde:], "SAG 1", previo=previo))
    print(h2[["inicio", "masa_kg", "estado"]])
    assert len(h2) == 2 and round(h2["masa_kg"].sum()) == 22070
    corte2 = t0 + pd.Timedelta(hours=11)
    a = detectar_recargas(s[:corte2], "SAG 1", ahora=corte2)
    b = detectar_recargas(s[corte2:], "SAG 1", previo=(s[:corte2].index[-1], s[:corte2].iloc[-1]))
    assert len(actualizar_eventos(a, b)) == 2
    print(por_turno(h2))
    idx = pd.date_range(t0, t0 + pd.Timedelta(hours=24), freq="1min")
    X = features_bolas(h2, idx, "SAG 1")
    assert round(X["SAG1_recarga_kg"].sum()) == 22070
    assert (X["SAG1_recarga_kg"] > 0).sum() == 2 == X["SAG1_n_recargas"].sum()
    assert X.index[X["SAG1_recarga_kg"] > 0][0] == h2["inicio"].iloc[0]
    Xf = features_bolas(h2, idx, "SAG 1", marca="fin")
    assert Xf.index[Xf["SAG1_recarga_kg"] > 0][0] == h2["fin"].iloc[0]
    X10 = X.resample("10min").agg(agg_bolas(X.columns))
    assert round(X10["SAG1_recarga_kg"].sum()) == 22070
    X24 = X.resample("24h", offset="7h").agg(agg_bolas(X.columns))
    assert X24["SAG1_n_recargas"].iloc[0] == 2 and round(X24["SAG1_recarga_kg"].iloc[0]) == 22070
    print(X10.loc[X10["SAG1_recarga_kg"] > 0].T)
    print("✅ Sin doble conteo.")