import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
T = {'t1': 'PCS.P.CPE_CHANCADORAS.3220WI001.PV.PV_OUT.VALUE', 't2': 'PCS.P.CPE_CHANCADORAS.3220WI101.PV.PV_OUT.VALUE',
     'v1': 'PCS.P.CPE_CHANCADORAS.3220FE001MO1.DRV.RBKOUT.VALUE', 'v2': 'PCS.P.CPE_CHANCADORAS.3220FE002MO1.DRV.RBKOUT.VALUE',
     'r1': 'PCS.P.CPE_CHANCADORAS.3220FE001MO1.RATIO_FEEDER1.SP_OUT.VALUE', 'r2': 'PCS.P.CPE_CHANCADORAS.3220FE002MO1.RATIO_FEEDER2.SP_OUT.VALUE',
     'sp1': 'PCS.P.CPE_CHANCADORAS.3220FE001MO1.MVC_MV.SP_TGOUT.VALUE',
     'kw1': 'PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE', 'kw2': 'PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE',
     'ret': 'PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE', 'ret_hh': 'PCS.P.CPE_RETORNO.3220WIT148.PV.PV_LIM1.VALUE',
     'ret_l4': 'PCS.P.CPE_RETORNO.3220WIT148.PV.PV_LIM4.VALUE',
     'faja': 'PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE', 'hop': 'PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE',
     'cv3kw': 'PCS.P.CPE_RETORNO.3220CV003MO1.DOL.POWER.VALUE'}
q = spy.search(pd.DataFrame({'Name': list(T.values())}), quiet=True, all_properties=False)
q = q[q.Name.isin(T.values())].sort_values('Datasource Name').drop_duplicates('Name')
fin = pd.Timestamp.now(tz='America/Lima').floor('10min'); ini = fin - pd.Timedelta(days=45)
R = spy.pull(q, start=ini, end=fin, grid='2min', header='Name', quiet=True)
R = R.apply(pd.to_numeric, errors='coerce').rename(columns={v: k for k, v in T.items()})
for c in ('r1', 'r2', 'sp1', 'ret_hh', 'ret_l4'):
    if c in R: R[c] = R[c].ffill()
R.to_parquet(D + 'prioridad_cr_2min.parquet')
O = {'tags_ok': sorted(R.columns.tolist()), 'periodo': [str(ini), str(fin)]}
d = R.copy()
on1, on2 = d.t1 > 100, d.t2 > 100
both = on1 & on2
O['frac'] = {'ambas': round(float(both.mean()), 3), 'solo_cr2': round(float((on2 & ~on1).mean()), 3), 'solo_cr1': round(float((on1 & ~on2).mean()), 3)}
q_ = lambda s: {p: round(float(s.quantile(p / 100)), 0) for p in (10, 50, 90, 99)} if s.notna().sum() > 30 else None
O['t2_ambas'] = q_(d.t2[both]); O['t1_ambas'] = q_(d.t1[both]); O['kw1_ambas'] = q_(d.kw1[both]); O['kw2_ambas'] = q_(d.kw2[both])
O['ratio1'] = q_(d.r1) if 'r1' in d else None; O['ratio2'] = q_(d.r2) if 'r2' in d else None
O['ret_hh_valores'] = sorted(set(d.ret_hh.dropna().round(0).tolist()))[:10] if 'ret_hh' in d else None
O['ret_l4_valores'] = sorted(set(d.ret_l4.dropna().round(0).tolist()))[:10] if 'ret_l4' in d else None
O['ret_ambas'] = q_(d.ret[both])
d['hol3'] = d.ret_hh - d.ret
d['dh'] = d.hop.diff(8)
sube = both & (d.hop >= 70) & (d.dh > 0.5)
O['n_sube'] = int(sube.sum())
O['hol3_sube'] = q_(d.hol3[sube])
O['frac_sube_faja3_saturada_(hol<50)'] = round(float((d.hol3[sube] < 50).mean()), 3)
O['frac_sube_faja3_con_holgura_>=100'] = round(float((d.hol3[sube] >= 100).mean()), 3)
O['frac_sube_cr1_parcial_y_hol>=100'] = round(float(((d.hol3 >= 100) & (d.kw1 < 500))[sube].mean()), 3)
O['t1_sube'] = q_(d.t1[sube]); O['t2_sube'] = q_(d.t2[sube]); O['kw1_sube'] = q_(d.kw1[sube])
m = both & d.ret_hh.notna()
O['corr_t1_vs_(hh-t2)'] = round(float(d.t1[m].corr((d.ret_hh - d.t2)[m])), 2)
O['corr_t1_vs_t2'] = round(float(d.t1[m].corr(d.t2[m])), 2)
O['suma_menos_ret'] = q_((d.t1 + d.t2 - d.ret)[both])
r30 = d.ret.rolling(15, min_periods=12).mean()
O['ret30_max_p95_sube'] = round(float(r30[sube].quantile(.95)), 0) if sube.any() else None
b = pd.cut(d.hol3[sube], [-1e9, 0, 50, 100, 200, 1e9], labels=['<0', '0–50', '50–100', '100–200', '>200'])
O['t1_por_holgura_sube'] = {str(k): [int(v.count()), round(float(v.median()), 0)] for k, v in d.t1[sube].groupby(b)}
O['ahora'] = {k: (None if pd.isna(v) else round(float(v), 1)) for k, v in d.iloc[-3:].mean().items()}
json.dump(O, open(D + 'prioridad_cr.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))