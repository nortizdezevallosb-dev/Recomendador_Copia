import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion; Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import apc, equipos as eq
TZ = 'America/Lima'
N = apc.nombres()
ks = [k for k in N if k.split('.')[-1] in ('tph', 'peso', 'w_slot', 'w_delta', 'p_pv', 'p_slot', 'p_delta', 'rpm', 'rpm_hi', 'lim_oper', 'modo', 'status', 'peso_hi_dcs') or k in ('hopper', 'faja')]
sub = {k: N[k] for k in ks}
it = apc._buscar(spy, sub); inv = {v: k for k, v in sub.items()}
ini, fin = pd.Timestamp('2026-11-08 19:00', tz=TZ), pd.Timestamp('2026-11-10 05:00', tz=TZ)
X = spy.pull(it, start=ini, end=fin, grid='1min', header='Name', quiet=True)
X = X.loc[:, ~X.columns.duplicated()].rename(columns=inv).apply(pd.to_numeric, errors='coerce')
X.index = X.index.tz_convert(TZ).tz_localize(None)
crk = [k for k in eq.TAGS if k.startswith(('CR001', 'CR002')) and k.endswith(('.kw', '.run'))]
try:
    C = eq._pull(spy, crk, ini, fin)
    C.index = C.index.tz_convert(TZ).tz_localize(None)
    C = C.apply(pd.to_numeric, errors='coerce').resample('1min').last().ffill()
    X = X.join(C)
except Exception as e:
    print('cr', e)
for c in X.columns:
    if any(s in c for s in ('w_slot', 'w_delta', 'p_slot', 'p_delta', 'rpm_hi', 'lim_oper', 'modo', 'status', 'peso_hi_dcs', '.run')):
        X[c] = X[c].ffill()
X.to_parquet('/home/datalab/.ioc_estado/analisis/ayer_9nov_1min.parquet')
O = {'cols': list(X.columns), 'n': len(X)}
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    tph, peso, tg = g('tph'), g('peso'), g('lim_oper')
    hi = g('w_slot') - g('w_delta').fillna(0); pl = g('p_slot') - g('p_delta').fillna(0)
    on = tph > 1500
    pesoLim = (peso >= hi - 5); pebLim = (g('p_pv') >= pl - 25); faja = X['faja']; fajaLim = faja >= 0.95 * 1400
    hop = X['hopper']
    sob = peso >= g('peso_hi_dcs')
    est = pd.Series('EN EL TARGET', index=X.index)
    est[(tg - tph) > 50] = 'SUBIR'
    est[(pl - g('p_pv')) < 30] = 'NO SUBIR'
    est[hop >= 78] = 'NO SUBIR'
    est[fajaLim] = 'NO SUBIR'
    est[hop >= 84] = 'BAJAR'
    est[pesoLim & (pebLim | fajaLim)] = 'BAJAR'
    est[sob] = 'BAJAR'
    est[~on] = 'DETENIDO'
    sev = est.map({'BAJAR': 3, 'NO SUBIR': 2}).fillna(1)
    est_h = est.copy(); cur, tc = est.iloc[0], None
    vals = est.values; sv = sev.values; out = []
    for i in range(len(vals)):
        if vals[i] == cur or sv[i] >= {'BAJAR': 3, 'NO SUBIR': 2}.get(cur, 1):
            cur, tc = vals[i], None
        else:
            tc = i if tc is None or vals[tc] != vals[i] else tc
            if i - tc >= 5:
                cur, tc = vals[i], None
        out.append(cur)
    est_h = pd.Series(out, index=X.index)
    D = X.index >= '2026-11-09'
    dD = est_h[D & (X.index < '2026-11-10')]
    cambios = int((dD != dD.shift()).sum())
    gap = (tg - tph).clip(lower=0)
    causa = pd.Series('otra', index=X.index)
    causa[pebLim] = 'pebbles línea al límite'
    causa[pesoLim] = 'peso al límite'
    causa[pesoLim & pebLim] = 'peso + pebbles al límite'
    causa[fajaLim] = 'faja CV-001 alta'
    causa[hop >= 78] = 'hopper alto'
    causa[~on] = 'detenido'
    m = D & (X.index < '2026-11-10')
    G = pd.DataFrame({'gap': gap[m], 'causa': causa[m]})
    H = X[m].resample('1h').mean()
    O[L] = {'tarjeta_pct': (dD.value_counts(normalize=True) * 100).round(0).to_dict(), 'cambios_tarjeta': cambios,
            'tph_medio': round(float(tph[m & on].mean())), 'target_medio': round(float(tg[m & on].mean())),
            'causa_pct_tiempo': (G.causa.value_counts(normalize=True) * 100).round(0).to_dict(),
            't_perdidas_vs_target_por_causa': (G.groupby('causa').gap.sum() / 60).round(0).to_dict(),
            'horario': {f'{t:%H}': [round(H.loc[t, f'{L}.tph']), round(H.loc[t, f'{L}.lim_oper']), round(H.loc[t, f'{L}.peso'] - (H.loc[t, f'{L}.w_slot'] - H.loc[t, f'{L}.w_delta'])), round(H.loc[t, f'{L}.p_pv'] - (H.loc[t, f'{L}.p_slot'] - H.loc[t, f'{L}.p_delta'])), round(H.loc[t, f'{L}.rpm'], 2), round(H.loc[t, f'{L}.rpm_hi'], 2)] for t in H.index}}
Hh = X[(X.index >= '2026-11-09') & (X.index < '2026-11-10')].resample('1h').mean()
O['planta_horario'] = {f'{t:%H}': [round(Hh.loc[t, 'hopper']), round(Hh.loc[t, 'faja'])] + [round(Hh.loc[t, c]) for c in Hh.columns if c.endswith('.kw')] for t in Hh.index}
json.dump(O, open('/home/datalab/.ioc_estado/analisis/ayer_9nov.json', 'w'), ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))