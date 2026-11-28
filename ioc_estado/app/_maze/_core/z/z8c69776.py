from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/seteos_peb.py'
import json
import time
from pathlib import Path
import pandas as pd
TZ = "America/Lima"
TAGS = {"CR001": {"mot": "PCS.P.CPE_CHANCADORAS.3220HY002_EM.DOL.FBKFWDOUT.VALUE", "pit": "PCS.P.CPE_CHANCADORAS.3220PIT621.PV.PV_OUT.VALUE"},
        "CR002": {"mot": "PCS.P.CPE_CHANCADORAS.3220HY002_EM2.DOL.FBKFWDOUT.VALUE", "pit": "PCS.P.CPE_CHANCADORAS.3220PIT821.PV.PV_OUT.VALUE"}}
PIT_LIBERADA_KPA = 2000
SESION = pd.Timedelta("45min")
UNION = pd.Timedelta("2h")
DIAS = 30
CACHE_S = 900
def _seteos(mot: pd.Series, pit: pd.Series) -> list[dict]:
    ev = []
    x = mot.dropna().astype(float)
    if len(x):
        ch = x[x.diff().fillna(1) != 0]
        ev += [(t, t) for t, v in ch.items() if v == 1]
    p = pit.dropna().astype(float)
    lib = p < PIT_LIBERADA_KPA
    if lib.any():
        ses = []
        for _, s in p[lib].groupby(lib.ne(lib.shift()).cumsum()[lib]):
            t0, t1 = s.index.min(), s.index.max()
            if ses and t0 - ses[-1][1] < SESION:
                ses[-1][1] = t1
            else:
                ses.append([t0, t1])
        ev += [tuple(s) for s in ses]
    out = []
    for t0, t1 in sorted(ev):
        if out and t0 - out[-1][0] <= UNION:
            out[-1][1] = max(out[-1][1], t1)
        else:
            out.append([t0, t1])
    return [{"t": f"{a:%Y-%m-%d %H:%M}", "min": max(1, int(round((b - a).total_seconds() / 60)))} for a, b in out
            if (b - a) <= pd.Timedelta("60min")]
def leer(spy, dir_estado: Path) -> dict:
    f = Path(dir_estado) / "seteos_pebbles.json"
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_S:
        return json.load(open(f))
    fin = pd.Timestamp.now(tz=TZ).floor("min")
    ini = (fin - pd.Timedelta(days=DIAS)).floor("D") + pd.Timedelta("7h")
    nombres = [n for d in TAGS.values() for n in d.values()]
    it = spy.search({"Datasource Name": "QVC-PHD-MES", "Name": "/3220(HY002_EM2?\\.DOL\\.FBKFWDOUT|PIT[68]21\\.PV\\.PV_OUT)/"}, quiet=True)
    it = it[it["Name"].isin(nombres)].drop_duplicates("Name")
    d = spy.pull(it, start=ini, end=fin, grid=None, header="Name", quiet=True)
    d.index = d.index.tz_convert(TZ).tz_localize(None)
    vacia = pd.Series(dtype=float)
    out = {"ini": f"{ini:%Y-%m-%d %H:%M}", "fin": f"{fin:%Y-%m-%d %H:%M}"}
    for cr, tg in TAGS.items():
        out[cr] = _seteos(d[tg["mot"]] if tg["mot"] in d else vacia, d[tg["pit"]] if tg["pit"] in d else vacia)
    json.dump(out, open(f, "w"), ensure_ascii=False)
    return out