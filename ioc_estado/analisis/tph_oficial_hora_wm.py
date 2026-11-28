import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
N = {'cucnh': 'LIMS.3310.SA301.SA25.CUCNH.LAB', 'cuaah': 'LIMS.3310.SA301.SA25.CUAAH.LAB'}
q = spy.search(pd.DataFrame({'Name': list(N.values())}), quiet=True, all_properties=False)
q = q[q.Name.isin(N.values())].drop_duplicates('Name').reset_index(drop=True)
L4 = spy.pull(q, start='2026-01-01T00:00:00-05:00', end=pd.Timestamp.now(tz='America/Lima'), grid=None, header='Name', quiet=True)
L4 = L4.rename(columns={v: k for k, v in N.items()}).apply(pd.to_numeric, errors='coerce')
L4.index = L4.index.tz_convert('America/Lima').tz_localize(None)
L4 = L4.groupby(L4.index.floor('h')).mean()
M = pd.read_parquet(D + 'tph_axb_cucn_2026_1min.parquet')
G = pd.read_parquet(D + 'oficial_guardia.parquet')
W = {}
for n in (1, 2):
    nm = f'PUB_AQP.SUM.SH.S.AQP.P.P1STCKP_SGML{n}P.SLD.WM.T.ADJ'
    qq = spy.search({'Name': nm, 'Datasource Name': 'QVC-PHD-MES'}, quiet=True, all_properties=False); qq = qq[qq.Name == nm].iloc[[0]]
    r = spy.pull(qq, start='2026-01-01T07:00:00-05:00', end=pd.Timestamp.now(tz='America/Lima'), grid=None, header='Name', quiet=True)
    s_ = pd.to_numeric(r.iloc[:, 0], errors='coerce').dropna(); s_.index = s_.index.tz_convert('America/Lima').tz_localize(None)
    W[n] = s_
g = lambda idx: (idx - pd.Timedelta(hours=7)).floor('12h') + pd.Timedelta(hours=7)
BINS = [0, 35, 40, 45, 50, 200]; LAB = ['< 35', '35–40', '40–45', '45–50', '≥ 50']
for n in (1, 2):
    G[f'w{n}'] = W[n].groupby(g(W[n].index)).max()
O = {'humedad_mediana_pct': {n: round(float((1 - G[f't{n}'] / G[f'w{n}']).median() * 100), 2) for n in (1, 2)}, 'lims_4h_muestras': {k: int(L4[k].notna().sum()) for k in L4}}
for n in (1, 2):
    L = f'SAG{n}'
    okm = (M[f'tph{n}'] > 2500) & (M[f'b{n}a'] > 5400) & (M[f'b{n}b'] > 5400)
    H = pd.DataFrame({'ok': okm.astype(float), 'tph': M[f'tph{n}'], 'axb': M[f'axb{n}']}).resample('1h').mean()
    H['cnt'] = pd.Series(1.0, index=M.index).resample('1h').sum()
    tinst = (H.tph.fillna(0) * H.cnt / 60).groupby(g(H.index)).sum()
    fac = (G[f'w{n}'] / tinst).replace([np.inf, -np.inf], np.nan)
    H['fac'] = fac.reindex(g(H.index)).values
    lab = L4.reindex(pd.date_range(L4.index.min(), H.index.max(), freq='h')).ffill(limit=3)
    H['rat'] = (lab.cucnh / lab.cuaah).reindex(H.index)
    H = H[(H.ok >= 0.9) & (H.cnt >= 54)].dropna(subset=['tph', 'axb', 'rat', 'fac'])
    H = H[(H.fac > 0.8) & (H.fac < 1.2)]
    H['tph_of'] = H.tph * H.fac
    o = {'n_h': len(H), 'periodo': [str(H.index.min()), str(H.index.max())],
         'factor_balance_p10_p50_p90': [round(float(H.fac.quantile(p)), 3) for p in (.1, .5, .9)]}
    for th in (0.56, 0.66):
        P_, S_ = H[H.rat < th], H[H.rat >= th]
        o[str(th)] = {'n_p': len(P_), 'n_s': len(S_), 'tph_p': round(float(P_.tph_of.median())), 'tph_s': round(float(S_.tph_of.median())),
                      'iqr_p': round(float(P_.tph_of.quantile(.75) - P_.tph_of.quantile(.25))), 'iqr_s': round(float(S_.tph_of.quantile(.75) - S_.tph_of.quantile(.25))),
                      'axb_p': round(float(P_.axb.median()), 1), 'axb_s': round(float(S_.axb.median()), 1)}
    rng = pd.cut(H.axb, BINS, labels=LAB, right=False); c = []
    for tt, Mk in (('P', H.rat < 0.56), ('S', H.rat >= 0.56)):
        for r in LAB:
            v = H[Mk & (rng == r)].tph_of
            if len(v) >= 10: c.append([tt, r, int(len(v))] + [round(float(v.quantile(p))) for p in (.1, .25, .5, .75, .9)])
    o['cajas'] = c
    O[L] = o
json.dump(O, open(D + 'tph_oficial_hora_wm.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))