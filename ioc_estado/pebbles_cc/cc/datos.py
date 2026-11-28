import os, time
import pandas as pd
def resolver_items(cfg):
    from seeq import spy
    filas = []
    for alias, nombre in cfg["tags"].items():
        r = spy.search({"Name": nombre, "Type": "StoredSignal"}, quiet=True)
        r = r[r["Name"] == nombre] if len(r) else r
        if r.empty:
            print(f"    aviso: no se encontró {nombre} ({alias}); se omite")
            continue
        orden = {d: i for i, d in enumerate(cfg["datasources"])}
        r = r.assign(_p=r["Datasource Name"].map(orden).fillna(99)).sort_values("_p")
        filas.append({"ID": r.iloc[0]["ID"], "Name": alias, "Type": "StoredSignal",
                      "tag": nombre, "fuente": r.iloc[0]["Datasource Name"]})
    return pd.DataFrame(filas)
def extraer(cfg, forzar=False):
    from seeq import spy
    tz = cfg["zona_horaria"]
    ini = pd.Timestamp(cfg["periodo"]["inicio"], tz=tz)
    fin = pd.Timestamp(cfg["periodo"]["fin"], tz=tz) if cfg["periodo"]["fin"] else pd.Timestamp.now(tz=tz).floor("h")
    cache = os.path.join(cfg["_salida"], "cache"); os.makedirs(cache, exist_ok=True)
    items = resolver_items(cfg)
    items.to_csv(os.path.join(cfg["_salida"], "tags_usados.csv"), index=False)
    partes = []
    hoy_mes = pd.Timestamp.now(tz=tz).normalize().replace(day=1)
    for a in pd.date_range(ini.normalize().replace(day=1), fin, freq="MS", tz=tz):
        b = min(a + pd.offsets.MonthBegin(1), fin)
        arch = os.path.join(cache, f"datos_{a:%Y%m}.pkl")
        if os.path.exists(arch) and b <= hoy_mes and not forzar:
            cache_mes = pd.read_pickle(arch)
            if set(items["Name"]) <= set(cache_mes.columns):
                partes.append(cache_mes); continue
        for intento in range(3):
            try:
                d = spy.pull(items[["ID", "Name", "Type"]], start=max(a, ini), end=b, grid=cfg["grilla"],
                             header="Name", quiet=True, tz_convert=tz).astype("float32")
                break
            except Exception as ex:
                if intento == 2:
                    raise
                print(f"    reintento {a:%Y-%m} ({type(ex).__name__})", flush=True); time.sleep(20)
        d.to_pickle(arch)
        partes.append(d)
        print(f"    {a:%Y-%m}: {len(d):,} filas", flush=True)
    df = pd.concat(partes).sort_index()
    df = df[~df.index.duplicated()]
    return df.astype("float64")