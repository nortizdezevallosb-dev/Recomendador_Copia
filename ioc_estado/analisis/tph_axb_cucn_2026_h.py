import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
T = {'tph1': 'PCS.P.ML1_ALIMENTACION.3140WIT118.PV.PV_OUT.VALUE', 'tph2': 'PCS.P.ML2_ALIMENTACION.3140WIT318.PV.PV_OUT.VALUE',
     'b1a': 'PCS.P.ML1_DESCARGA.3210FIT604.PV.PV_OUT.VALUE', 'b1b': 'PCS.P.ML1_DESCARGA.3210FIT624.PV.PV_OUT.VALUE',
     'b2a': 'PCS.P.ML2_DESCARGA.3210FIT704.PV.PV_OUT.VALUE', 'b2b': 'PCS.P.ML2_DESCARGA.3210FIT724.PV.PV_OUT.VALUE'}
for n in (1, 2):
    for v in ('CU', 'CUCN', 'AXB'):
        T[f'{v.lower()}{n}'] = f'IOC.PILECAM.SAG{n}.{v}'
q = spy.search(pd.DataFrame({'Name': list(T.values())}), quiet=True, all_properties=False)
q = q[q.Name.isin(T.values())].copy()
q['_p'] = ((q.Name.str.contains('3140WIT')) & (q['Datasource Name'] == 'QVC-PHD-MES')).astype(int)
q = q.sort_values(['_p', 'Datasource Name'], ascending=[False, True]).drop_duplicates('Name').drop(columns='_p').reset_index(drop=True)
ini, fin = pd.Timestamp('2026-01-01', tz='America/Lima'), pd.Timestamp.now(tz='America/Lima').floor('h')
parts = []
for a in pd.date_range(ini, fin, freq='MS', tz='America/Lima').union([ini, fin]).unique().sort_values()[:-1]:
    b = min(a + pd.offsets.MonthBegin(1), fin)
    parts.append(spy.pull(q, start=a, end=b, grid='1min', header='Name', quiet=True))
R = pd.concat(parts); R = R[~R.index.duplicated()]
R = R.apply(pd.to_numeric, errors='coerce').rename(columns={v: k for k, v in T.items()})
R.index = R.index.tz_convert('America/Lima').tz_localize(None)
R.to_parquet(D + 'tph_axb_cucn_2026_1min.parquet')
BINS = [0, 35, 40, 45, 50, 200]; LAB = ['< 35', '35–40', '40–45', '45–50', '≥ 50']
O = {'periodo_pull': [str(ini), str(fin)], 'tags_faltantes': sorted(set(T) - set(R.columns))}
for n in (1, 2):
    L = f'SAG{n}'
    okm = (R[f'tph{n}'] > 2500) & (R[f'b{n}a'] > 5400) & (R[f'b{n}b'] > 5400)
    H = pd.DataFrame({'tph': R[f'tph{n}'], 'cu': R[f'cu{n}'], 'cucn': R[f'cucn{n}'], 'axb': R[f'axb{n}'], 'ok': okm.astype(float)}).resample('1h').mean()
    cnt = pd.Series(1.0, index=R.index).resample('1h').sum()
    H = H[(H.ok >= 0.9) & (cnt.reindex(H.index) >= 54) & (H.cu > 0.05)].dropna(subset=['tph', 'cucn', 'axb'])
    H['rat'] = H.cucn / H.cu
    o = {'periodo_usado': [str(H.index.min()), str(H.index.max())], 'n_h': len(H),
         'h_por_mes': H.index.to_period('M').astype(str).value_counts().sort_index().to_dict(),
         'rat_p10_p50_p90': [round(float(H.rat.quantile(p)), 2) for p in (.1, .5, .9)], 'umbral': {}}
    for th in (0.56, 0.66):
        P_, S_ = H[H.rat < th], H[H.rat >= th]
        u = {'n_p': len(P_), 'n_s': len(S_), 'tph_p': round(float(P_.tph.median())), 'tph_s': round(float(S_.tph.median())),
             'iqr_p': round(float(P_.tph.quantile(.75) - P_.tph.quantile(.25))), 'iqr_s': round(float(S_.tph.quantile(.75) - S_.tph.quantile(.25))),
             'axb_p': round(float(P_.axb.median()), 1), 'axb_s': round(float(S_.axb.median()), 1),
             'tph_mes': {m: [round(float(g[g.rat < th].tph.median())) if (g.rat < th).sum() >= 10 else None,
                             round(float(g[g.rat >= th].tph.median())) if (g.rat >= th).sum() >= 10 else None]
                         for m, g in H.groupby(H.index.to_period('M').astype(str))}, 'cajas': []}
        rng = pd.cut(H.axb, BINS, labels=LAB, right=False)
        for t, G in (('P', H.rat < th), ('S', H.rat >= th)):
            for r in LAB:
                v = H[G & (rng == r)].tph
                if len(v) >= 10:
                    u['cajas'].append([t, r, int(len(v)), round(float(v.quantile(.1))), round(float(v.quantile(.25))), round(float(v.median())),
                                       round(float(v.quantile(.75))), round(float(v.quantile(.9)))])
        o['umbral'][str(th)] = u
    O[L] = o
json.dump(O, open(D + 'tph_axb_cucn_2026_h.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))