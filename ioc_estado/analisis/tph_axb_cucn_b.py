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
names = [f'IOC.PILECAM.SAG{n}.AXB' for n in (1, 2)] + ['IOC.PILE31.CU_ALINEADO', 'IOC.PILE31.CUCN_ALINEADO', 'IOC.PILE31.AXB_ALINEADO'] + ['PCS.P.ML1_DESCARGA.3210FIT604.PV.PV_OUT.VALUE', 'PCS.P.ML1_DESCARGA.3210FIT624.PV.PV_OUT.VALUE', 'PCS.P.ML2_DESCARGA.3210FIT704.PV.PV_OUT.VALUE', 'PCS.P.ML2_DESCARGA.3210FIT724.PV.PV_OUT.VALUE']
q = spy.search(pd.DataFrame({'Name': names}), quiet=True, all_properties=False)
q = q[q.Name.isin(names)].sort_values('Datasource Name').drop_duplicates('Name')
fin = X.index.max(); ini = fin - pd.Timedelta(days=200)
M = spy.pull(q, start=ini.tz_localize('America/Lima'), end=fin.tz_localize('America/Lima'), grid='1h', header='Name', quiet=True)
M = M.apply(pd.to_numeric, errors='coerce'); M.index = M.index.tz_convert('America/Lima').tz_localize(None)
O = {'tags': sorted(M.columns.tolist()), 'mineral_desde': str(M.dropna(how='all').index.min()), 'mineral_hasta': str(M.dropna(how='all').index.max())}
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.56
BINS = [0, 35, 40, 45, 50, 200]; LAB = ['< 35', '35–40', '40–45', '45–50', '≥ 50']
for n in (1, 2):
    L = f'SAG{n}'
    on = (X[f'{L}.tph'] > 2500) & (np.round(X[f'{L}.status']) == 1) & (np.round(X[f'{L}.modo']) == 1)
    T = X[f'{L}.tph'].where(on).resample('1h').mean()
    ok = on.resample('1h').mean() >= 0.9
    g = lambda v: M.get(f'IOC.PILECAM.SAG{n}.{v}')
    rat = M['IOC.PILE31.CUCN_ALINEADO'] / M['IOC.PILE31.CU_ALINEADO'].where(M['IOC.PILE31.CU_ALINEADO'] > 0.05)
    ax = g('AXB') if g('AXB') is not None else M['IOC.PILE31.AXB_ALINEADO']
    H = pd.DataFrame({'tph': T, 'ok': ok}).join(pd.DataFrame({'axb': ax, 'rat': rat}), how='inner')
    BB = {1: ('3210FIT604', 'ML1'), 2: ('3210FIT704', 'ML2')}
    pa = M[f'PCS.P.ML{n}_DESCARGA.32{"10FIT604" if n == 1 else "10FIT704"}.PV.PV_OUT.VALUE'] if False else None
    b1 = M[[c for c in M.columns if f'ML{n}_DESCARGA' in c]].min(axis=1)
    H = H.join(b1.rename('bomba_min'), how='left')
    H = H[H.ok.fillna(False).astype(bool) & (H.bomba_min > 5400)].dropna(subset=['tph', 'axb', 'rat'])
    o0 = {'rat_p10_p50_p90': [round(float(H.rat.quantile(p)), 2) for p in (.1, .5, .9)]}
    o0['sens'] = {}
    for th in (0.56, 0.66):
        P_, S_ = H[H.rat < th], H[H.rat >= th]
        o0['sens'][str(th)] = {'n_p': len(P_), 'n_s': len(S_), 'tph_p': round(float(P_.tph.median())) if len(P_) else None, 'tph_s': round(float(S_.tph.median())) if len(S_) else None,
                               'iqr_p': round(float(P_.tph.quantile(.75) - P_.tph.quantile(.25))) if len(P_) else None, 'iqr_s': round(float(S_.tph.quantile(.75) - S_.tph.quantile(.25))) if len(S_) else None,
                               'axb_p': round(float(P_.axb.median()), 1) if len(P_) else None, 'axb_s': round(float(S_.axb.median()), 1) if len(S_) else None}
    H['tipo'] = np.where(H.rat < TH, 'Primario', 'Secundario')
    H['rango'] = pd.cut(H.axb, BINS, labels=LAB, right=False)
    o = {**o0, 'periodo_usado': [str(H.index.min()), str(H.index.max())], 'dias_con_datos': int(H.index.normalize().nunique()), 'meses': H.index.to_period('M').astype(str).value_counts().sort_index().to_dict(), 'n_h': len(H), 'n_tipo': H.tipo.value_counts().to_dict(), 'cajas': []}
    for t in ('Primario', 'Secundario'):
        for r in LAB:
            v = H[(H.tipo == t) & (H.rango == r)].tph
            if len(v) >= 10:
                o['cajas'].append({'tipo': t, 'rango': r, 'n': int(len(v)), 'p10': float(v.quantile(.1)), 'q1': float(v.quantile(.25)), 'med': float(v.median()),
                                   'q3': float(v.quantile(.75)), 'p90': float(v.quantile(.9)), 'axb_med': round(float(H[(H.tipo == t) & (H.rango == r)].axb.median()), 1)})
    o['resumen_tipo'] = {t: {'axb_med': round(float(G.axb.median()), 1), 'tph_med': round(float(G.tph.median())), 'tph_iqr': round(float(G.tph.quantile(.75) - G.tph.quantile(.25)))} for t, G in H.groupby('tipo')}
    O[L] = o
json.dump(O, open(D + f'tph_axb_cucn_bombas_{TH}.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps({'desde':O['mineral_desde'],'hasta':O['mineral_hasta'],**{L:{k:O[L][k] for k in ('periodo_usado','dias_con_datos','meses','rat_p10_p50_p90','sens','n_h','n_tipo')} for L in ('SAG1','SAG2')},'cajas':{L:[[c['tipo'][0],c['rango'],c['n'],round(c['p10']),round(c['q1']),round(c['med']),round(c['q3']),round(c['p90'])] for c in O[L]['cajas']] for L in ('SAG1','SAG2')}}, ensure_ascii=False, default=str))