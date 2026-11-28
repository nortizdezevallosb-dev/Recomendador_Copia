import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
X = pd.read_parquet(D + 'restr_1min_base.parquet', columns=[f'{L}.{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'status', 'modo')])
X = X[~X.index.duplicated()].sort_index()
if X.index.tz is not None: X.index = X.index.tz_convert('America/Lima').tz_localize(None)
for c in X.columns:
    if 'status' in c or 'modo' in c: X[c] = X[c].ffill(limit=1440)
names = [f'IOC.PILECAM.SAG{n}.{v}' for n in (1, 2) for v in ('AXB', 'FRAC_HYA', 'FRAC_HYB', 'FRAC_SSA', 'FRAC_SSB')] + ['IOC.PILE31.CU_ALINEADO', 'IOC.PILE31.CUCN_ALINEADO']
q = spy.search(pd.DataFrame({'Name': names}), quiet=True, all_properties=False)
q = q[q.Name.isin(names)].drop_duplicates('Name')
fin = X.index.max(); ini = fin - pd.Timedelta(days=200)
M = spy.pull(q, start=ini.tz_localize('America/Lima'), end=fin.tz_localize('America/Lima'), grid='1h', header='Name', quiet=True)
M = M.apply(pd.to_numeric, errors='coerce'); M.index = M.index.tz_convert('America/Lima').tz_localize(None)
O = {'tags': sorted(M.columns.tolist()), 'mineral_desde': str(M.dropna(how='all').index.min()), 'mineral_hasta': str(M.dropna(how='all').index.max())}
BINS = [0, 35, 40, 45, 50, 200]; LAB = ['< 35', '35–40', '40–45', '45–50', '≥ 50']
for n in (1, 2):
    L = f'SAG{n}'
    on = (X[f'{L}.tph'] > 2500) & (np.round(X[f'{L}.status']) == 1) & (np.round(X[f'{L}.modo']) == 1)
    T = X[f'{L}.tph'].where(on).resample('1h').mean()
    ok = on.resample('1h').mean() >= 0.9
    g = lambda v: M.get(f'IOC.PILECAM.SAG{n}.{v}')
    hip = g('FRAC_HYA').fillna(0) + g('FRAC_HYB').fillna(0); sup = g('FRAC_SSA').fillna(0) + g('FRAC_SSB').fillna(0)
    tot = (hip + sup).replace(0, np.nan)
    H = pd.DataFrame({'tph': T, 'ok': ok}).join(pd.DataFrame({'axb': g('AXB'), 'hip': hip / tot}), how='inner')
    H = H[H.ok.fillna(False).astype(bool)].dropna(subset=['tph', 'axb', 'hip'])
    rat = (M['IOC.PILE31.CUCN_ALINEADO'] / M['IOC.PILE31.CU_ALINEADO']).reindex(H.index)
    H['rat'] = rat
    H = H[H.rat.notna()]
    O.setdefault('corr_hip_rat', {})[L] = round(float(H.hip.corr(H.rat)), 2)
    O.setdefault('cruce', {})[L] = pd.crosstab(np.where(H.hip >= 0.6, 'hip', np.where(H.hip <= 0.4, 'sup', 'mix')), np.where(H.rat < 0.56, 'P<0.56', 'S>=0.56')).to_dict()
    H['tipo'] = np.where(H.hip >= 0.6, 'Primario', np.where(H.hip <= 0.4, 'Secundario', 'Mixto'))
    H['rango'] = pd.cut(H.axb, BINS, labels=LAB, right=False)
    o = {'n_h': len(H), 'n_tipo': H.tipo.value_counts().to_dict(), 'cajas': []}
    for t in ('Primario', 'Secundario', 'Mixto'):
        for r in LAB:
            v = H[(H.tipo == t) & (H.rango == r)].tph
            if len(v) >= 10:
                o['cajas'].append({'tipo': t, 'rango': r, 'n': int(len(v)), 'p10': float(v.quantile(.1)), 'q1': float(v.quantile(.25)), 'med': float(v.median()),
                                   'q3': float(v.quantile(.75)), 'p90': float(v.quantile(.9)), 'axb_med': round(float(H[(H.tipo == t) & (H.rango == r)].axb.median()), 1)})
    o['resumen_tipo'] = {t: {'axb_med': round(float(G.axb.median()), 1), 'tph_med': round(float(G.tph.median())), 'tph_iqr': round(float(G.tph.quantile(.75) - G.tph.quantile(.25)))} for t, G in H.groupby('tipo')}
    O[L] = o
json.dump(O, open(D + 'tph_axb_tipo_mismaventana.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps({'corr':O['corr_hip_rat'],'cruce':O['cruce'],**{L:{'n_tipo':O[L]['n_tipo'],'res':O[L]['resumen_tipo']} for L in ('SAG1','SAG2')}}, ensure_ascii=False, default=str))