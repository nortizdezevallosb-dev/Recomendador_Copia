import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
T = {'t1': ('PUB_AQP.SUM.SH.S.AQP.P.P1STCKP_SGML1P.SLD.DM.T.ADJ', 'QVC-PHD-MES'),
     't2': ('PUB_AQP.SUM.SH.S.AQP.P.P1STCKP_SGML2P.SLD.DM.T.ADJ', 'QVC-PHD-MES'),
     'sd1': ('PUB_AQP.SUM.SH.S.AQP.P.P1STCKP_SGML1P.DOP.SHUTDOWN.SDN', 'QVC-PHD-MES'),
     'sd2': ('PUB_AQP.SUM.SH.S.AQP.P.P1STCKP_SGML2P.DOP.SHUTDOWN.SDN', 'QVC-PHD-MES'),
     'cucn': ('LIMS.3310.SA301.SA25.CUCN1.LAB', None), 'cut': ('LIMS.3310.SA301.SA25.CUAA1.LAB', None),
     'cub': ('PUB_AQP.SUM.SH.S.AQP.P.GRNDP_FLTTNP.SLD.CU.PCT.B', 'QVC-PHD-MES')}
rows = []
for k, (nm, ds) in T.items():
    q = spy.search({'Name': nm}, quiet=True, all_properties=False)
    q = q[q.Name == nm]
    if ds: q = q[q['Datasource Name'] == ds]
    if len(q): rows.append(q.iloc[[0]].assign(k=k))
Q = pd.concat(rows).reset_index(drop=True)
ini, fin = pd.Timestamp('2026-01-01 07:00', tz='America/Lima'), pd.Timestamp.now(tz='America/Lima').floor('h')
R = spy.pull(Q[['ID', 'Name', 'Type']], start=ini, end=fin, grid=None, header='ID', quiet=True)
R = R.rename(columns=dict(zip(Q.ID, Q.k))).apply(pd.to_numeric, errors='coerce')
R.index = R.index.tz_convert('America/Lima').tz_localize(None)
R.to_parquet(D + 'oficial_raw.parquet')
O = {'tags': {k: v[0] for k, v in T.items() if k in R.columns}, 'faltan': [k for k in T if k not in R.columns]}
g = lambda idx: (idx - pd.Timedelta(hours=7)).floor('12h') + pd.Timedelta(hours=7)
G = pd.DataFrame(index=pd.date_range(ini.tz_localize(None), fin.tz_localize(None), freq='12h'))
for n in (1, 2):
    s = R[f't{n}'].dropna()
    G[f't{n}'] = s.groupby(g(s.index)).max()
    if f'sd{n}' in R: G[f'sd{n}'] = R[f'sd{n}'].dropna().groupby(g(R[f'sd{n}'].dropna().index)).max()
for k in ('cucn', 'cut', 'cub'):
    if k in R:
        s = R[k].dropna(); G[k] = s.groupby(g(s.index)).mean()
G['rat'] = G.cucn / G.cut
O['muestras_raw'] = {k: int(R[k].notna().sum()) for k in R.columns}
O['ejemplo_t1'] = [[str(i), float(v)] for i, v in R['t1'].dropna().iloc[:30:3].items()] if 't1' in R else None
M = pd.read_parquet(D + 'tph_axb_cucn_2026_1min.parquet')
for n in (1, 2):
    okm = (M[f'tph{n}'] > 2500) & (M[f'b{n}a'] > 5400) & (M[f'b{n}b'] > 5400)
    Hh = pd.DataFrame({'ok': okm.astype(float), 'tph': M[f'tph{n}'], 'cu': M[f'cu{n}'], 'cucn': M[f'cucn{n}'], 'axb': M[f'axb{n}']}).resample('1h').mean()
    Hh['v'] = (Hh.ok >= 0.9).astype(float)
    Hh['tcu'], Hh['tcn'], Hh['tax'] = Hh.tph * Hh.cu, Hh.tph * Hh.cucn, Hh.tph * Hh.axb
    gg = Hh.groupby(g(Hh.index))
    G[f'hv{n}'] = gg.v.sum(); G[f'tph_inst{n}'] = gg.tph.mean()
    G[f'rat_pc{n}'] = gg.tcn.sum() / gg.tcu.sum(); G[f'axb{n}'] = gg.tax.sum() / gg.tph.sum()
G.to_parquet(D + 'oficial_guardia.parquet')
O['guardias'] = int(len(G)); O['con_tonelaje'] = {n: int(G[f't{n}'].notna().sum()) for n in (1, 2)}
O['con_lims'] = int(G.rat.notna().sum())
O['rat_lims_p10_p50_p90'] = [round(float(G.rat.quantile(p)), 2) for p in (.1, .5, .9)]
O['corr_cut_lims_vs_balance'] = round(float(G.cut.corr(G.cub)), 2) if 'cub' in G else None
for n in (1, 2):
    L = f'SAG{n}'
    Z = G[(G[f'hv{n}'] >= 11) & G[f't{n}'].notna() & G.rat.notna()].copy()
    Z['tph'] = Z[f't{n}'] / 12.0
    o = {'n': len(Z), 'tph_oficial_vs_inst': [round(float(Z.tph.median())), round(float(Z[f'tph_inst{n}'].median()))],
         'corr_rat_lims_vs_pilecam': round(float(Z.rat.corr(Z[f'rat_pc{n}'])), 2)}
    for th in (0.56, 0.66):
        P_, S_ = Z[Z.rat < th], Z[Z.rat >= th]
        acu = float(((Z.rat < th) == (Z[f'rat_pc{n}'] < th)).mean())
        o[str(th)] = {'n_p': len(P_), 'n_s': len(S_), 'tph_p': round(float(P_.tph.median())) if len(P_) else None, 'tph_s': round(float(S_.tph.median())) if len(S_) else None,
                      'iqr_p': round(float(P_.tph.quantile(.75) - P_.tph.quantile(.25))) if len(P_) else None, 'iqr_s': round(float(S_.tph.quantile(.75) - S_.tph.quantile(.25))) if len(S_) else None,
                      'axb_p': round(float(P_[f'axb{n}'].median()), 1) if len(P_) else None, 'axb_s': round(float(S_[f'axb{n}'].median()), 1) if len(S_) else None,
                      'coincide_clasif_lims_vs_pilecam': round(acu, 2),
                      'cruce': pd.crosstab(np.where(Z.rat < th, 'P_lims', 'S_lims'), np.where(Z[f'rat_pc{n}'] < th, 'P_pilecam', 'S_pilecam')).to_dict()}
    O[L] = o
json.dump(O, open(D + 'tph_oficial_cucn.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))