import json, os
import numpy as np
import pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
O = D + 'holistico/'
os.makedirs(O, exist_ok=True)
INI, CORTE = '2026-05-07', '2026-09-01'
rng = np.random.default_rng(1)
POT_MAX = {"SAG1": 19.7, "SAG2": 22.0}
K = json.load(open('/home/datalab/.ioc_estado/modelos/k_hol.json'))['k_hol']
S_PEB = 0.5
X = pd.read_parquet(D + 'restr_1min_base.parquet')
X = X[X.index >= INI]
_lc = [c for c in X.columns if any(k in c for k in ('peso_tg', 'peso_hi_dcs', 'peso_lo_dcs', 'lim_oper', 'rpm_hi', 'w_slot', 'w_delta', 'p_slot', 'p_delta', 'g0_', 'gm_', 'w_tau', 'modo', 'status'))]
X[_lc] = X[_lc].ffill(limit=1440)
AXB = {L_: pd.read_parquet(D + f'backtest_peso2_{L_}.parquet')['axb'].sort_index().pipe(lambda s: s[~s.index.duplicated()]) for L_ in ('SAG1', 'SAG2')}
A = pd.read_parquet(D + 'apc_5min_365d.parquet', columns=['axb_al'])
SO = pd.read_pickle(D + 'solidos_1h.pkl')
ncr = (X.cr1 > 450).astype(int) + (X.cr2 > 450).astype(int)
OUT = {'periodo': [str(X.index[0]), str(X.index[-1])], 'corte_prueba': CORTE}
STEP = {'rpm': 0.25, 'tg': 10.0, 'sol': 0.5, 'lim': 50.0, 'ncr': 1.0}
BL = []
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    tph, lim = g('tph'), g('lim_oper')
    on = (tph > 2500) & (g('modo').round() == 1) & (g('status').round() == 1)
    gain = g('g0_tph') * g('gm_tph').fillna(1); tau = g('w_tau').fillna(40)
    hi = g('w_slot') - g('w_delta').fillna(0)
    cap = pd.DataFrame({'lim': lim,
                        'peso': tph + (K[L] * (hi - g('w_ss')) / (gain * tau)).clip(-300, 300),
                        'peb': tph + ((g('p_slot') - g('p_delta').fillna(0) - g('p_pv')) / S_PEB).clip(-300, 300),
                        'pot': (tph * POT_MAX[L] / g('k_pv').where(g('k_pv') > 5)).clip(upper=tph + 300)})
    techo = cap.min(1)
    b = cap.idxmin(1)
    b = b.where(~((b == 'peb') & (g('p_delta') > 60)), 'peb_hopper')
    b = b.where(~(g('rpm') >= g('rpm_hi') - 0.02) | (b == 'lim'), b + '+rpm_max')
    b = b.where(tph >= techo - 60, 'sin_restr')
    second = np.sort(cap.fillna(1e9).values, axis=1)[:, 1]
    libera = pd.Series(np.clip(second - techo.values, 0, 400), index=X.index)
    M = pd.DataFrame({'tph': tph, 'lim': lim, 'techo': techo, 'b': b, 'on': on, 'libera': libera, 'rpm': g('rpm'),
                      'rpm_hi': g('rpm_hi'), 'tg': g('peso_tg'), 'peso': g('peso'), 'hi_dcs': g('peso_hi_dcs'), 'lo_dcs': g('peso_lo_dcs'),
                      'p_pv': g('p_pv'), 'plim': g('p_slot') - g('p_delta').fillna(0), 'k': g('k_pv'), 'hopper': X.hopper, 'ncr': ncr,
                      'cap_lim': cap['lim'], 'cap_peso': cap.peso, 'cap_peb': cap.peb, 'cap_pot': cap.pot})
    m_on = M[M.on]
    part = (m_on.b.value_counts(normalize=True) * 100).round(1).to_dict()
    perd = (m_on.lim - m_on.tph).clip(lower=0).groupby(m_on.b).mean().round(0).to_dict()
    lib = m_on.groupby('b').libera.mean().round(0).to_dict()
    OUT.setdefault('restricciones_1min', {})[L] = dict(minutos=int(len(m_on)), participacion_pct=part, brecha_al_target_tph=perd, libera_si_se_levanta=lib,
                                                       tph_medio=round(float(m_on.tph.mean())), techo_medio=round(float(m_on.techo.mean())))
    nume = M.drop(columns=['b']).resample('30min').median()
    nume['b'] = M.b.resample('30min').agg(lambda s: s.mode().iloc[0] if len(s.dropna()) else None)
    nume['on'] = M.on.resample('30min').mean() > 0.8
    nume['axb'] = AXB[L].resample('30min').mean().interpolate(limit=2).reindex(nume.index)
    so = SO[L]['sp'] if 'sp' in SO[L] else SO[L].iloc[:, 0]
    nume['sol'] = so.resample('30min').ffill().reindex(nume.index).ffill(limit=4)
    h = 6
    nume['y_tph'] = nume.tph.shift(-5).rolling(2).mean().shift(-1) - nume.tph
    for k in ('rpm', 'tg', 'sol', 'lim', 'ncr'):
        nume['d_' + k] = nume[k].shift(-1) - nume[k]
    nume['d_axb'] = nume.axb.shift(-6) - nume.axb
    nume['on_f'] = nume.on.astype(float).rolling(7).min().shift(-6) == 1
    nume['L'] = L
    BL.append(nume)
B = pd.concat(BL)
B = B[B.on & (B.on_f == True)].dropna(subset=['y_tph', 'd_rpm', 'd_tg', 'd_lim'])
B['d_sol'] = B.d_sol.fillna(0); B['d_axb'] = B.d_axb.fillna(0); B['d_ncr'] = B.d_ncr.fillna(0)
B = B[(B.d_rpm.abs() < 1) & (B.d_tg.abs() < 60) & (B.d_lim.abs() < 400) & (B.d_sol.abs() < 3)]
B['grp'] = B.b.str.replace('+rpm_max', '', regex=False)
VARS = ['d_rpm', 'd_tg', 'd_sol', 'd_lim', 'd_ncr', 'd_axb']
def fit(S, nb=200):
    Xm = np.c_[np.ones(len(S)), S[VARS].values]; y = S.y_tph.values
    beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    bs = np.array([np.linalg.lstsq(Xm[j], y[j], rcond=None)[0] for j in (rng.integers(0, len(S), len(S)) for _ in range(nb))])
    return beta[1:], np.percentile(bs, 10, 0)[1:], np.percentile(bs, 90, 0)[1:]
EF = {}
for L in ('SAG1', 'SAG2'):
    for grp in B.grp.unique():
        S = B[(B.L == L) & (B.grp == grp) & (B.index < CORTE)]
        if len(S) < 150:
            continue
        be, lo, hi_ = fit(S)
        EF[(L, grp)] = (be, lo, hi_, len(S))
OUT['efectos_por_restriccion'] = {f'{L}|{g_}': {'n': n, **{v: [round(float(be[i] * STEP[v[2:]]), 1), round(float(lo[i] * STEP[v[2:]]), 1), round(float(hi_[i] * STEP[v[2:]]), 1)]
                                                          for i, v in enumerate(VARS) if v != 'd_axb'}}
                                  for (L, g_), (be, lo, hi_, n) in EF.items()}
OUT['unidades_efectos'] = 't/h de TPH a 3 h por paso: rpm +0.25, target peso +10 t, sólidos +0.5 %, target TPH DCS +50 t/h, +1 chancadora; [central, p10, p90] (entrenado hasta ' + CORTE + ')'
def candidatos(r):
    c = []
    if r.rpm + 0.25 <= max(r.rpm_hi, r.rpm) + 1e-6 and r.p_pv < r.plim - 40:
        c.append(('rpm', 1))
    if r.rpm - 0.25 >= 8.0:
        c.append(('rpm', -1))
    if r.tg + 10 + 15 <= r.hi_dcs - 30:
        c.append(('tg', 1))
    if r.tg - 10 >= r.lo_dcs + 5:
        c.append(('tg', -1))
    if pd.notna(r.sol):
        if r.sol + 0.5 <= 78:
            c.append(('sol', 1))
        if r.sol - 0.5 >= 74:
            c.append(('sol', -1))
    if r.grp == 'lim':
        c.append(('lim', 1))
    if r.ncr < 2 and r.hopper > 60:
        c.append(('ncr', 1))
    return c
rec = []
for i, r in B.iterrows():
    e = EF.get((r.L, r.grp))
    if e is None:
        rec.append((None, 0.0, 0.0)); continue
    be, lo, hi_e, _ = e
    best = (None, 0.0, 0.0)
    for k, s in candidatos(r):
        j = VARS.index('d_' + k)
        st = STEP[k] * s
        if k == 'lim':
            st = min(STEP['lim'], max(0.0, min(r.cap_peso, r.cap_peb, r.cap_pot) - r.lim - 30))
            if st < 20:
                continue
        g_c, g_l = be[j] * st, (lo[j] if s > 0 else hi_e[j]) * st
        if g_l > 5 and g_c > best[1]:
            best = (f'{k}{"+" if s > 0 else "-"}', g_c, g_l)
    rec.append(best)
B['rec'], B['gan'], B['gan_p10'] = [x[0] for x in rec], [x[1] for x in rec], [x[2] for x in rec]
def hizo(r):
    if not r.rec:
        return None
    k, s = r.rec[:-1], 1 if r.rec[-1] == '+' else -1
    d = r['d_' + k]; thr = {'rpm': 0.1, 'tg': 5, 'sol': 0.25, 'lim': 20, 'ncr': 1}[k]
    return 'igual' if d * s >= thr else ('contrario' if d * s <= -thr else 'no movió')
B['hizo'] = B.apply(hizo, axis=1)
B['prueba'] = B.index >= CORTE
res = {}
for L in ('SAG1', 'SAG2'):
    S = B[B.L == L]
    T = S[S.prueba & S.rec.notna()]
    val = T.groupby('hizo').agg(n=('y_tph', 'size'), d_tph_3h=('y_tph', 'mean'), d_axb=('d_axb', 'mean')).round(1).reset_index().to_dict('records')
    res[L] = dict(
        bloques=len(S), con_recomendacion_pct=round(100 * S.rec.notna().mean()),
        palancas=(S.rec.value_counts(normalize=True) * 100).round(0).to_dict(),
        palanca_por_restriccion={g_: (s.rec.value_counts().head(3)).to_dict() for g_, s in S.groupby('grp')},
        ganancia_media_cuando_recomienda=round(float(S.gan[S.rec.notna()].mean()), 0),
        ganancia_promedio_periodo=round(float(S.gan.sum() / len(S)), 0),
        prueba_fuera_muestra=val)
OUT['replay'] = res
json.dump(OUT, open(O + 'resumen.json', 'w'), indent=1, ensure_ascii=False, default=str)
B.to_parquet(O + 'bloques.parquet')
print(json.dumps(OUT, ensure_ascii=False, default=str)[:6000])