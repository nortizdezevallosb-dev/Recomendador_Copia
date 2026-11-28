import sys, json, copy, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app'); sys.path.insert(0, '/home/datalab/.ioc_estado/granulometria')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingRegressor
G = '/home/datalab/.ioc_estado/granulometria/'; D = '/home/datalab/.ioc_estado/analisis/'
TPH_REF = 900.0
H = pd.read_parquet(G + 'H_peb_30d.parquet')
T = {'tf1': 'PCS.P.CPE_CHANCADORAS.3220WI001.PV.PV_OUT.VALUE', 'tf2': 'PCS.P.CPE_CHANCADORAS.3220WI101.PV.PV_OUT.VALUE',
     'ret_hh': 'PCS.P.CPE_RETORNO.3220WIT148.PV.PV_LIM1.VALUE'}
q = spy.search(pd.DataFrame({'Name': list(T.values())}), quiet=True, all_properties=False)
q = q[q.Name.isin(T.values())].sort_values('Datasource Name').drop_duplicates('Name')
R = spy.pull(q, start=(H.index.min() - pd.Timedelta('1h')).tz_localize('America/Lima'), end=(H.index.max() + pd.Timedelta('1h')).tz_localize('America/Lima'),
             grid='1min', header='Name', quiet=True)
R = R.apply(pd.to_numeric, errors='coerce').rename(columns={v: k for k, v in T.items()}); R.index = R.index.tz_convert('America/Lima').tz_localize(None)
R['ret_hh'] = R['ret_hh'].ffill()
R10 = R.resample('10min').mean()
H = H.join(R10, how='left')
M2 = joblib.load(G + 'modelo_dinamico_pebbles_v2.joblib')
XC = M2['XC']
def feats(H, Lv):
    X = pd.DataFrame(index=H.index)
    X['C'], X['C_l1'], X['F'], X['F_l1'] = H.C, H.C.shift(1), H.F, H.F.shift(1)
    X['hopper'], X['dHh'] = H.hopper, H.hopper - H.hopper.shift(1)
    X['A1n'], X['A2n'] = H.A1b, H.A2b
    X['capn'] = H.A1b * M2['CAP']['CR001'] + H.A2b * M2['CAP']['CR002']
    X['taza1'], X['taza2'] = H.taza1, H.taza2
    X['L1'], X['L2'] = Lv
    return X[XC]
L_old = (H.L1, H.L2)
L_new = ((H.tf1 / TPH_REF).clip(0, 1.2).fillna(H.L1), (H.tf2 / TPH_REF).clip(0, 1.2).fillna(H.L2))
y = H.C.shift(-1)
on = (H.t1 > 2500) & (H.t2 > 2500)
corte = H.index.max() - pd.Timedelta(days=9)
O = {'periodo': [str(H.index.min()), str(H.index.max())], 'corte_test': str(corte), 'TPH_REF': TPH_REF,
     'cobertura_tonelaje': round(float(H.tf1.notna().mean()), 3)}
Xo, Xn = feats(H, L_old), feats(H, L_new)
ok = on & Xn.notna().all(1) & y.notna()
tr, te = ok & (H.index < corte), ok & (H.index >= corte)
mn = HistGradientBoostingRegressor(**{k: v for k, v in M2['C'].get_params().items()}, )
mn.set_params(random_state=7)
mn.fit(Xn[tr].values, y[tr].values)
O['n_train'], O['n_test'] = int(tr.sum()), int(te.sum())
pv2 = M2['C'].predict(Xo[te].fillna(0).values); pv3 = mn.predict(Xn[te].values)
O['mae_C_10min'] = {'v2': round(float(np.mean(np.abs(pv2 - y[te]))), 1), 'v3': round(float(np.mean(np.abs(pv3 - y[te]))), 1),
                    'persistencia': round(float(np.mean(np.abs(H.C[te] - y[te]))), 1)}
lim3 = (H.ret_hh - 75).values
def tray(model, X, i, cap3):
    C, C1, Hh, Hp = H.C.iloc[i], H.C.iloc[i - 1], H.hopper.iloc[i], H.hopper.iloc[i - 1]
    for j in range(12):
        x = X.iloc[i + j].copy(); x['C'], x['C_l1'], x['hopper'], x['dHh'] = C, C1, Hh, Hh - Hp
        Cn = float(model.predict(x.values.reshape(1, -1))[0])
        if cap3 and np.isfinite(lim3[i]): Cn = min(Cn, lim3[i])
        Hn = float(np.clip(Hh + M2['kH'] * (H.F.iloc[i + j] - C), 0, 100))
        C1, C, Hp, Hh = C, Cn, Hh, Hn
    return Hh
idx = [i for i in np.where(te.values)[0][::3] if i + 12 < len(H) and ok.iloc[i:i + 13].all()]
e2, e3, e3c, eP = [], [], [], []
for i in idx:
    real = H.hopper.iloc[i + 12]
    e2.append(tray(M2['C'], Xo.fillna(0), i, False) - real); e3.append(tray(mn, Xn, i, False) - real); e3c.append(tray(mn, Xn, i, True) - real)
    eP.append(H.hopper.iloc[i] - real)
f = lambda e: {'mae': round(float(np.mean(np.abs(e))), 2), 'sesgo': round(float(np.mean(e)), 2)}
O['hopper_2h'] = {'n': len(idx), 'v2': f(e2), 'v3': f(e3), 'v3_con_tope_faja3': f(e3c), 'persistencia': f(eP)}
alto = [i for i in idx if H.hopper.iloc[i] >= 70]
d = []
for i in alto[:150]:
    X2 = Xn.copy(); X2.iloc[i:i + 13, XC.index('L1')] = X2.iloc[i:i + 13, XC.index('L1')] + 100 / TPH_REF
    d.append(tray(mn, X2, i, True) - tray(mn, Xn, i, True))
O['efecto_FE001_mas100_hopper_2h'] = {'n': len(d), 'media_%': round(float(np.mean(d)), 2) if d else None}
M3 = copy.copy(M2); M3['C'] = mn; M3['L_DEF'] = f'tonelaje alimentador / {TPH_REF:.0f} t/h (3220WI001, 3220WI101)'; M3['TPH_REF'] = TPH_REF
joblib.dump(M3, G + 'modelo_dinamico_pebbles_v3.joblib')
json.dump(O, open(D + 'reentreno_criterio_v3.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(O, ensure_ascii=False, default=str))