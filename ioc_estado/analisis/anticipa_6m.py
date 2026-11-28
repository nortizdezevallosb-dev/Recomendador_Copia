import json
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
INI = '2026-05-07'
cols = ['hopper', 'cr1', 'cr2'] + [f'{L}.{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'peso', 'w_slot', 'w_delta', 'rpm', 'rpm_hi', 'modo', 'status', 'lim_oper')]
X = pd.read_parquet(D + 'restr_1min_base.parquet', columns=cols)
X = X[X.index >= INI].sort_index()
X = X[~X.index.duplicated()].asfreq('1min')
for c in X.columns:
    if any(k in c for k in ('w_slot', 'w_delta', 'rpm_hi', 'modo', 'status', 'lim_oper')):
        X[c] = X[c].ffill(limit=1440)
OUT = {'periodo': [str(X.index[0]), str(X.index[-1])]}
def eventos(cond, pre):
    c = cond.fillna(False).values.astype(bool)
    prev = pd.Series(c.astype(float)).shift(1).rolling(pre, min_periods=pre).max().values
    return np.where(c & (prev == 0))[0]
def perfil(v, idx, a, b, ref=None):
    o = []
    for i in idx:
        if i + a < 0 or i + b >= len(v):
            continue
        w = v[i + a:i + b + 1]
        o.append(w - (v[i + ref] if ref is not None else 0))
    return np.array(o)
def q(x, p=50):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return None if not len(x) else round(float(np.percentile(x, p)), 2)
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    on = ((g('tph') > 2500) & (g('modo').round() == 1) & (g('status').round() == 1))
    on_v = on.values
    tph, peso, rpm, rhi = g('tph').values, g('peso').values, g('rpm').values, g('rpm_hi').values
    hi = (g('w_slot') - g('w_delta').fillna(0)).values
    tph10 = pd.Series(tph).rolling(10, min_periods=5).mean().values
    O = {}
    ev = [i for i in eventos(pd.Series(peso >= hi, index=X.index) & on, 30) if i > 90 and i + 90 < len(X) and on_v[i - 60:i + 60].all()]
    R = perfil(rpm, ev, -60, 60, ref=-60); T = perfil(tph10, ev, -60, 60, ref=0); P = perfil(peso - hi, ev, -60, 60)
    m_r, m_t = np.nanmedian(R, 0), np.nanmedian(T, 0)
    t_rpm = next((k - 60 for k in range(121) if m_r[k] >= 0.05), None)
    t_tph = next((k - 60 for k in range(60, 121) if m_t[k] <= -20), None)
    lead = []
    for i in ev:
        w = peso[i - 90:i] - hi[i - 90:i]
        b = np.where(w < -15)[0]
        if len(b):
            lead.append(90 - b[-1])
    O['toques'] = {'n': len(ev), 'min_rpm_sube_0.05': t_rpm, 'min_tph_baja_20': t_tph,
                   'perfil_rpm_med': {str(k): round(float(m_r[k + 60]), 3) for k in (-30, -15, -5, 0, 5, 10, 15, 20, 30, 45, 60)},
                   'perfil_tph_med': {str(k): round(float(m_t[k + 60])) for k in (0, 5, 10, 15, 20, 30, 45, 60)},
                   'perfil_peso_sobre_lim': {str(k): round(float(np.nanmedian(P[:, k + 60]))) for k in (-30, -15, -5, 0, 10, 20, 30, 60)},
                   'aviso_disponible_min_(lim-15)': {'p25': q(lead, 25), 'p50': q(lead), 'p75': q(lead, 75)},
                   'tph_perdido_60min_med': q(-np.nanmin(T[:, 60:], 1))}
    dr5 = pd.Series(rpm).diff(5).values
    st = eventos(pd.Series(dr5 >= 0.1, index=X.index) & on, 30)
    st = [i for i in st if i > 60 and i + 90 < len(X) and on_v[i - 30:i + 90].all()]
    Pw = perfil(peso, st, -30, 90, ref=0)
    pre = np.nanmedian((Pw[:, 30] - Pw[:, 15]) / 15.0) if len(Pw) else np.nan
    dP = Pw[:, 30:] - (pre * np.arange(0, 91))
    md = np.nanmedian(dP, 0)
    imin = int(np.nanargmin(md)) if len(md) else None
    O['rpm_a_peso'] = {'n': len(st), 'pendiente_previa_t_min': round(float(pre), 2),
                       'efecto_peso_med_vs_tendencia': {str(k): round(float(md[k]), 1) for k in (5, 10, 15, 20, 30, 45, 60, 90)},
                       'min_al_efecto_max': imin, 'efecto_max_t': round(float(md[imin]), 1) if imin is not None else None,
                       'min_50pct_efecto': next((k for k in range(91) if md[k] <= 0.5 * md[imin]), None) if imin else None}
    ap = eventos(pd.Series(peso >= hi - 15, index=X.index) & on, 30)
    rows = []
    for i in ap:
        if i < 30 or i + 90 >= len(X) or not on_v[i:i + 90].all() or not np.isfinite(rhi[i]) or rpm[i] > rhi[i] - 0.1:
            continue
        sl = (peso[i] - peso[i - 15]) / 15.0
        early = (np.nanmax(rpm[i:i + 16]) - rpm[i]) >= 0.08
        toca = bool(np.nanmax(peso[i + 1:i + 61] - hi[i + 1:i + 61]) >= 0)
        perd = tph10[i] - np.nanmin(tph10[i + 10:i + 91])
        rows.append((sl, early, toca, perd))
    V = pd.DataFrame(rows, columns=['sl', 'early', 'toca', 'perd'])
    V['est'] = pd.qcut(V.sl, 3, labels=['lenta', 'media', 'rapida'])
    tab = V.groupby(['est', 'early'], observed=True).agg(n=('toca', 'size'), p_toca=('toca', 'mean'), perd=('perd', 'median')).round(2)
    w = V.groupby('est', observed=True).size()
    eff = {}
    for k in ('p_toca', 'perd'):
        d = (tab[k].xs(True, level='early') - tab[k].xs(False, level='early'))
        eff[k] = round(float((d * w / w.sum()).sum()), 3)
    O['validacion_rpm_temprano'] = {'n': len(V), 'pct_temprano': round(float(V.early.mean()) * 100, 1),
                                    'tabla': {f'{a}|{"temprano" if b else "no"}': r.to_dict() for (a, b), r in tab.iterrows()},
                                    'efecto_ajustado_temprano_menos_no': {'prob_tocar': eff['p_toca'], 'tph_perdido_t_h': eff['perd']}}
    OUT[L] = O
ncr = ((X.cr1 > 450).astype(int) + (X.cr2 > 450).astype(int)).values
hop = X.hopper.values
tt = (X['SAG1.tph'].fillna(0) + X['SAG2.tph'].fillna(0)).rolling(10, min_periods=5).mean().values
onb = ((X['SAG1.tph'] > 2500) & (X['SAG2.tph'] > 2500)).values
c2 = pd.Series(ncr == 2, index=X.index)
ld = [i for i in eventos(c2, 30) if i > 60 and i + 120 < len(X) and (ncr[i:i + 30] == 2).all() and (ncr[i - 30:i] == 1).all() and onb[i - 30:i + 120].all()]
H = perfil(hop, ld, -30, 120, ref=0)
mh = np.nanmedian(H, 0)
ipk = int(np.nanargmax(mh[30:]))
OUT['hopper_carga_2a'] = {'n': len(ld), 'hopper_inicial_med': q(hop[ld]),
                          'perfil_hopper_med': {str(k): round(float(mh[k + 30]), 1) for k in (-30, -15, 0, 5, 10, 15, 20, 30, 45, 60, 90, 120)},
                          'min_al_pico': ipk, 'sube_aun_hasta_pico': round(float(mh[30 + ipk]), 1),
                          'min_a_volver_al_inicial': next((k for k in range(ipk, 121) if mh[30 + k] <= 0), None)}
ev = eventos(pd.Series(hop >= 65, index=X.index), 60)
rows = []
for i in ev:
    if i < 30 or i + 120 >= len(X) or ncr[i] != 1 or not onb[i:i + 120].all():
        continue
    k2 = np.where(ncr[i:i + 121] == 2)[0]
    t2 = int(k2[0]) if len(k2) else None
    cls = 'temprano_0-15' if t2 is not None and t2 <= 15 else ('tarde_16-60' if t2 is not None and t2 <= 60 else 'sin_o_>60')
    sl = (hop[i] - hop[i - 30]) / 30.0
    rows.append((cls, sl, float(np.nanmax(hop[i:i + 121])), bool(np.nanmax(hop[i:i + 121]) >= 78), bool(np.nanmax(hop[i:i + 121]) >= 84),
                 float(tt[i] - np.nanmin(tt[i + 10:i + 121]))))
V = pd.DataFrame(rows, columns=['cls', 'sl', 'hmax', 'a78', 'a84', 'perd'])
V['est'] = pd.qcut(V.sl, 2, labels=['lenta', 'rapida'])
tab = V.groupby(['est', 'cls'], observed=True).agg(n=('hmax', 'size'), hop_max=('hmax', 'median'), p78=('a78', 'mean'), p84=('a84', 'mean'),
                                                    tph_perdido=('perd', 'median')).round(2)
OUT['validacion_2a_chancadora'] = {'n': len(V), 'reparto': V.cls.value_counts().to_dict(),
                                   'tabla': {f'{a}|{b}': r.to_dict() for (a, b), r in tab.iterrows()},
                                   'global': V.groupby('cls').agg(n=('hmax', 'size'), hop_max=('hmax', 'median'), p78=('a78', 'mean'), p84=('a84', 'mean'),
                                                                  tph_perdido=('perd', 'median')).round(2).to_dict('index')}
json.dump(OUT, open(D + 'anticipa_6m.json', 'w'), indent=1, default=str)
print('listo')