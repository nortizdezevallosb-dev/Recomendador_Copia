import json, os
import numpy as np
import pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
O = D + 'holistico/'
INI = '2026-05-07'
POT_MAX = {"SAG1": 19.7, "SAG2": 22.0}
K = json.load(open('/home/datalab/.ioc_estado/modelos/k_hol.json'))['k_hol']
X = pd.read_parquet(D + 'restr_1min_base.parquet')
X = X[X.index >= INI]
_lc = [c for c in X.columns if any(k in c for k in ('peso_tg', 'peso_hi_dcs', 'peso_lo_dcs', 'lim_oper', 'rpm_hi', 'w_slot', 'w_delta', 'p_slot', 'p_delta', 'g0_', 'gm_', 'w_tau', 'modo', 'status', 'opt'))]
X[_lc] = X[_lc].ffill(limit=1440)
P = pd.read_parquet(D + 'planta_pile_1min_2026.parquet')
P = P[~P.index.duplicated()].reindex(X.index)
FE = {'SAG1': [1, 2, 3, 4], 'SAG2': [5, 6, 7, 8]}
OUT = {'periodo': [str(X.index[0]), str(X.index[-1])]}
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    tph, lim = g('tph'), g('lim_oper')
    on = (tph > 2500) & (g('modo').round() == 1) & (g('status').round() == 1)
    gain = g('g0_tph') * g('gm_tph').fillna(1); tau = g('w_tau').fillna(40)
    hi = g('w_slot') - g('w_delta').fillna(0)
    plim = g('p_slot') - g('p_delta').fillna(0)
    cap = pd.DataFrame({'lim': lim, 'peso': tph + (K[L] * (hi - g('w_ss')) / (gain * tau)).clip(-300, 300),
                        'peb': tph + ((plim - g('p_pv')) / 0.5).clip(-300, 300),
                        'pot': (tph * POT_MAX[L] / g('k_pv').where(g('k_pv') > 5)).clip(upper=tph + 300)})
    techo = cap.min(1).rolling(10, center=True, min_periods=5).median()
    tph_s = tph.rolling(10, center=True, min_periods=5).median()
    h0 = on & (tph_s < techo - 60)
    hueco = h0.astype(float).rolling(10, min_periods=10).min().shift(-9).fillna(0).astype(bool)
    hueco = hueco | hueco.shift(1).fillna(False).astype(float).rolling(10, min_periods=1).max().astype(bool) & h0
    arr = (tph < 2500).astype(float).rolling(120, min_periods=1).max().astype(bool) | (~on).astype(float).rolling(60, min_periods=1).max().astype(bool)
    rampa = (lim - lim.shift(30)) >= 20
    opt = g('opt')
    optim = (opt < lim - 30) & (tph >= opt - 60)
    sp = pd.DataFrame({i: P[f'Feeder {i}'] * (P[f'RunStop Feeder {i}'] > 0.5) for i in FE[L]})
    run = pd.DataFrame({i: (P[f'RunStop Feeder {i}'] > 0.5) & (P[f'Feeder {i}'] > 5) for i in FE[L]})
    p99 = {i: float(sp[i][run[i] & on].quantile(0.99)) for i in FE[L]}
    sat = pd.DataFrame({i: run[i] & (sp[i] >= 0.95 * p99[i]) for i in FE[L]})
    n_run, n_sat = run.sum(1), sat.sum(1)
    fe_max = (n_run > 0) & (n_sat == n_run)
    fe_pocos = (n_run <= 2) & P['Feeder 1'].notna()
    pila = P['Nivel Stock Pile']
    pila_baja = pila < pila[on].quantile(0.10)
    peso_cerca = (hi - g('w_ss')) <= 10
    peb_cerca = g('p_pv') > plim - 40
    causa = pd.Series('otro', index=X.index)
    for nom, m in [('peb_cerca', peb_cerca), ('peso_cerca (techo sobreestimado)', peso_cerca), ('pila baja', pila_baja),
                   ('alimentadores: ≤ 2 en marcha', fe_pocos), ('alimentadores al máximo', fe_max), ('optimizador de planta', optim),
                   ('target TPH recién subido (rampa)', rampa), ('arranque / APC recién en automático', arr)]:
        causa = causa.where(~m.fillna(False), nom)
    H = pd.DataFrame({'causa': causa, 'perd_techo': (techo - tph_s), 'perd_lim': (lim - tph_s), 'hop': X.hopper, 'faja': X.faja, 'peb_tot': X['SAG1.p_pv'] + X['SAG2.p_pv'], 'opt_gap': lim - opt, 'n_run': n_run, 'n_sat': n_sat,
                      'pila': pila, 'axb': X.get('axb_al') if 'axb_al' in X else np.nan, 'tph': tph})[hueco]
    tot = int(on.sum())
    res = H.groupby('causa').agg(min=('tph', 'size'), perd_techo=('perd_techo', 'mean'), perd_lim=('perd_lim', 'mean'),
                                 feeders_en_marcha=('n_run', 'mean'), feeders_al_max=('n_sat', 'mean'), pila=('pila', 'mean'), hopper=('hop', 'mean'), faja=('faja', 'mean'), peb_tot=('peb_tot', 'mean'), lim_menos_opt=('opt_gap', 'mean'))
    res['pct_del_tiempo'] = 100 * res['min'] / tot
    res['tph_perdido_prom_periodo'] = res['min'] * res.perd_lim / tot
    res = res.sort_values('min', ascending=False).round(1)
    ref = dict(feeders_en_marcha=round(float(n_run[on & ~hueco].mean()), 2), feeders_al_max=round(float(n_sat[on & ~hueco].mean()), 2),
               pila=round(float(pila[on & ~hueco].mean()), 1), hopper=round(float(X.hopper[on & ~hueco].mean()), 1), faja=round(float(X.faja[on & ~hueco].mean())), peb_tot=round(float((X['SAG1.p_pv'] + X['SAG2.p_pv'])[on & ~hueco].mean())), optimizador_activo_pct=round(100 * float(optim[on].mean()), 1))
    gq = (hueco != hueco.shift()).cumsum()
    dur = hueco.groupby(gq).sum(); dur = dur[dur > 0]
    OUT[L] = dict(minutos_en_marcha=tot, hueco_pct=round(100 * hueco.sum() / tot, 1), causas=res.reset_index().to_dict('records'), referencia_en_techo=ref,
                  episodios=dict(n=int(len(dur)), mediana_min=float(dur.median()), p90_min=float(dur.quantile(.9)), pct_min_en_episodios_mayores_30min=round(100 * float(dur[dur > 30].sum() / dur.sum()), 0)))
    H.to_parquet(O + f'hueco_{L}.parquet')
json.dump(OUT, open(O + 'hueco_resumen.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(OUT, ensure_ascii=False, default=str))