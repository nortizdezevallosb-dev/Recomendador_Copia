import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
B = Path('/home/datalab/.ioc_estado')
sys.path[:0] = [str(B / 'app'), str(B / 'granulometria')]
import sesion
ses = sesion.Sesion(B / '.seeq_token.json'); ses.asegurar()
from seeq import spy
import sombra_pebbles as SP, criterio_pebbles as CP, mc_pebbles as MC
OUT = B / 'analisis' / 'bt_mc_peb.json'
t0 = time.time()
fin = pd.Timestamp.now(tz=SP.TZ).tz_localize(None).floor('10min')
H = SP.construir(SP.leer(spy, fin, horas=24 * 30)).ffill()
H.to_parquet(B / 'analisis' / 'H_peb_30d.parquet')
P = MC.preparar(H)
LIM = 1375.0
Q10 = np.array([-59, -68, -83, -70, -80, -80, -85, -83, -82, -88, -100, -95.]); Q90 = np.array([77, 74, 83, 95, 95, 97, 106, 95, 104, 112, 99, 110.])
R = []
for i0 in range(30, len(H) - 14, 2):
    if not P['valido'][i0]:
        continue
    yF = H.F.values[i0 + 1:i0 + 13].astype(float)
    try:
        S = MC.simular(H, P, i0, N=200, seed=i0, excluir=144)
        if S is None:
            continue
        cte = CP._sim(H, i0, {}).faja.values
    except Exception as e:
        print('err', i0, e); continue
    f = S['faja']; q = np.quantile(f, [.1, .5, .9], axis=0)
    R.append({'i0': i0, 'F0': float(H.F.iloc[i0]), 'yF': yF, 'cte': cte, 'q10': q[0], 'q50': q[1], 'q90': q[2],
              'p_lim': float(np.mean(f.max(1) > LIM)), 'tray': f[:3].copy()})
    if len(R) % 100 == 0:
        OUT.write_text(json.dumps({'progreso': len(R), 'seg': round(time.time() - t0)}))
y = np.array([r['yF'] for r in R]); F0 = np.array([r['F0'] for r in R])
cte = np.array([r['cte'] for r in R]); q10, q50, q90 = (np.array([r[k] for r in R]) for k in ('q10', 'q50', 'q90'))
ev = (y.max(1) > LIM).astype(float); pm = np.array([r['p_lim'] for r in R])
regla = ((cte.max(1) + 100) > LIM).astype(float); banda = ((cte + Q90).max(1) > LIM).astype(float)
def bri(p): return float(np.mean((p - ev) ** 2))
def alar(p, u):
    a = p >= u; return {'aciertos': float(np.mean(a[ev == 1])) if ev.sum() else None, 'falsas': float(np.mean(a[ev == 0])), 'alarmas_pct': float(np.mean(a))}
tr = np.array([r['tray'] for r in R])
S = {'n': len(R), 'eventos_faja_lim': int(ev.sum()), 'seg': round(time.time() - t0),
     'cobertura80_mc': {'60': float(np.mean((y[:, 5] >= q10[:, 5]) & (y[:, 5] <= q90[:, 5]))), '120': float(np.mean((y[:, 11] >= q10[:, 11]) & (y[:, 11] <= q90[:, 11])))},
     'cobertura80_banda_fija': {'60': float(np.mean((y[:, 5] >= cte[:, 5] + Q10[5]) & (y[:, 5] <= cte[:, 5] + Q90[5]))), '120': float(np.mean((y[:, 11] >= cte[:, 11] + Q10[11]) & (y[:, 11] <= cte[:, 11] + Q90[11])))},
     'ancho80_mc_120': {'p10': float(np.quantile(q90[:, 11] - q10[:, 11], .1)), 'p50': float(np.median(q90[:, 11] - q10[:, 11])), 'p90': float(np.quantile(q90[:, 11] - q10[:, 11], .9))},
     'mae120': {'cte': float(np.mean(np.abs(cte[:, 11] - y[:, 11]))), 'mc_p50': float(np.mean(np.abs(q50[:, 11] - y[:, 11])))},
     'mae60': {'cte': float(np.mean(np.abs(cte[:, 5] - y[:, 5]))), 'mc_p50': float(np.mean(np.abs(q50[:, 5] - y[:, 5])))},
     'corr_d120': {'cte': float(np.corrcoef(cte[:, 11] - F0, y[:, 11] - F0)[0, 1]), 'mc_p50': float(np.corrcoef(q50[:, 11] - F0, y[:, 11] - F0)[0, 1])},
     'variab_10min': {'real': float(np.std(np.diff(y, axis=1))), 'trayectoria_mc': float(np.std(np.diff(tr, axis=2))), 'cte': float(np.std(np.diff(cte, axis=1)))},
     'sd_d120': {'real': float(np.std(y[:, 11] - F0)), 'trayectoria_mc': float(np.std(tr[:, :, 11] - F0[:, None]))},
     'brier_lim': {'mc': bri(pm), 'regla_actual': bri(regla), 'banda_fija': bri(banda), 'base_tasa': bri(np.full_like(ev, ev.mean()))},
     'alarma': {'mc_p>=0.3': alar(pm, .3), 'mc_p>=0.5': alar(pm, .5), 'regla_actual': alar(regla, .5), 'banda_fija': alar(banda, .5)}}
OUT.write_text(json.dumps(S, indent=1))
print('listo')