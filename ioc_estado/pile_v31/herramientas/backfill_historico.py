import os, sys, time, logging, yaml, pandas as pd, numpy as np
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AQUI not in sys.path: sys.path.insert(0, AQUI)
from pile_v31 import ciclo
from pile_v31.columnas import REQUERIDAS
from fuente_seeq import FuenteSeeq
import publicar as pub
log = logging.getLogger('pile.backfill')
SALIDA = os.path.join(AQUI, 'salida', 'historico')
def _cfg():
    return yaml.safe_load(open(os.path.join(AQUI, 'config.yaml')))
def leer(desde, hasta, spy=None, bloque='15D', log_fn=print):
    cfg = _cfg(); cfg['tags'] = {k: v for k, v in cfg['tags'].items() if k in REQUERIDAS}
    f = FuenteSeeq(cfg, spy=spy)
    cortes = list(pd.date_range(desde, hasta, freq=bloque)) + [pd.Timestamp(hasta)]
    partes = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        if a >= b: continue
        x = f._pull(a, b, '1min'); partes.append(x.astype('float32')); log_fn(f'lectura {a:%Y-%m-%d} {x.shape}')
    d = pd.concat(partes); return d[~d.index.duplicated(keep='last')].sort_index()
def calcular_historico(desde, hasta, spy=None, d=None, paso='7D', log_fn=print):
    cfg = _cfg(); g = cfg.get('guardas')
    t0 = pd.Timestamp(desde); t1 = pd.Timestamp(hasta)
    if d is None: d = leer(t0 - pd.Timedelta('8D'), t1, spy=spy, log_fn=log_fn)
    salidas = []
    for a in pd.date_range(t0, t1, freq=paso, inclusive='left'):
        b = min(a + pd.Timedelta(paso), t1); T = time.time()
        dw = d.loc[a - pd.Timedelta('48h'): b - pd.Timedelta('1min')]
        db = d.loc[a - pd.Timedelta('7D'): b - pd.Timedelta('1min')].resample('10min').mean()
        out = ciclo.calcular(dw, d_balance=db, con_finos=True, guardas=g)
        salidas.append(out.loc[a: b - pd.Timedelta('1min')].astype('float32'))
        log_fn(f'ventana {a:%Y-%m-%d} → {b:%Y-%m-%d}  {len(salidas[-1])} min  {time.time()-T:.0f} s')
    out = pd.concat(salidas); out = out[~out.index.duplicated()]
    os.makedirs(SALIDA, exist_ok=True)
    out.to_parquet(os.path.join(SALIDA, f'pile31_{t0:%Y%m%d}_{t1:%Y%m%d}.parquet'), compression='zstd')
    return out
def publicar_historico(out, hasta, bloque='14D', log_fn=print):
    cfg = _cfg(); hasta = pd.Timestamp(hasta)
    out = out.loc[: hasta - pd.Timedelta('1min')]
    total = []
    for a in pd.date_range(out.index.min().floor('D'), out.index.max(), freq=bloque):
        trozo = out.loc[a: a + pd.Timedelta(bloque) - pd.Timedelta('1min')]
        if not len(trozo): continue
        cols = pub.publicar(trozo, cfg, minutos=len(trozo))
        total.append(len(trozo)); log_fn(f'publicado {a:%Y-%m-%d} {len(trozo)} min × {len(cols)} señales')
    return sum(total)