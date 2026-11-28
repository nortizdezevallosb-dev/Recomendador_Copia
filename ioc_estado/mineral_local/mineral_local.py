from __future__ import annotations
import json
import logging
import os
import sys
import time
from pathlib import Path
import pandas as pd
import yaml
BASE = Path(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"))
PILE = BASE / "pile_v31"
AQUI = Path(__file__).resolve().parent
ARCH = AQUI / "mineral_1min.parquet"
DIAS = 10
TZ = "America/Lima"
UCS_MIN_MPA = 20
log = logging.getLogger("mineral_local")
_F = {}
def _cfg() -> dict:
    cfg = yaml.safe_load(open(PILE / "config.yaml", encoding="utf-8"))
    for k, v in cfg["rutas"].items():
        cfg["rutas"][k] = str((PILE / v).resolve()) if not os.path.isabs(v) else v
    cfg["servicio"]["modo"] = "shadow"
    return cfg
def _mods():
    if str(PILE) not in sys.path:
        sys.path.insert(0, str(PILE))
    import operacion
    from pile_v31 import ciclo
    from publicar import tabla_publicacion
    from fuente_seeq import FuenteSeeq
    return operacion, ciclo, tabla_publicacion, FuenteSeeq
def actualizar(fin=None, horas: int | None = None) -> dict:
    T0 = time.time()
    operacion, ciclo, tabla, FuenteSeeq = _mods()
    cfg = _cfg()
    if "f" not in _F:
        _F["f"] = FuenteSeeq(cfg)
    f, srv = _F["f"], cfg["servicio"]
    fin = pd.Timestamp(fin or pd.Timestamp.now(tz=TZ).tz_localize(None)).floor("min")
    if horas:
        d = f.leer(fin, horas)
    else:
        d = f.leer(fin, srv["ventana_h"], cache=cfg["rutas"]["cache"], relectura_h=srv.get("relectura_h", 6))
    if "UCS mina" in d.columns:
        d["UCS mina"] = d["UCS mina"].where(d["UCS mina"] >= UCS_MIN_MPA)
    from pile_v31 import sensor_pile as sp
    extra = [c for c in ("UCS mina",) if c in d.columns]
    out = ciclo.calcular(d, d_balance=operacion.leer_balance(f, fin, cfg, False), con_finos=True, guardas=cfg.get("guardas"),
                         variables=sp.MINA + extra)
    T = tabla(out, cfg, len(out))
    H = pd.read_parquet(ARCH) if ARCH.exists() else None
    if H is not None and len(H):
        H = pd.concat([H[H.index < T.index.min()], T])
        H = H[~H.index.duplicated(keep="last")].sort_index()
    else:
        H = T
    H = H.loc[fin - pd.Timedelta(days=DIAS):]
    tmp = ARCH.with_suffix(f".{os.getpid()}.tmp")
    H.to_parquet(tmp)
    os.replace(tmp, ARCH)
    u = ciclo.ultima(out)
    r = {"ts": str(out.index[-1]), "filas": len(H), "desde": str(H.index[0]), "segundos": round(time.time() - T0, 1),
         "salud": u.get("salud"), "publicable": u.get("publicable")}
    json.dump({**r, **{k: v for k, v in u.items() if isinstance(v, (int, float, str)) or v is None}},
              open(AQUI / "ahora.json", "w"), indent=1, default=str, ensure_ascii=False)
    return r
def leer(nombres, desde, hasta) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(desde).floor("min"), pd.Timestamp(hasta).floor("min"), freq="1min")
    if not ARCH.exists():
        log.warning("sin mineral local todavía (%s)", ARCH)
        return pd.DataFrame(index=idx, columns=list(nombres), dtype=float)
    H = pd.read_parquet(ARCH)
    return H.reindex(columns=list(nombres)).reindex(idx).astype(float)