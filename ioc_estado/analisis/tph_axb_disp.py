import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
X = pd.read_parquet(D + 'restr_1min_base.parquet', columns=[f'{L}.{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'peso', 'rpm', 'status', 'modo', 'w_slot', 'w_delta', 'lim_oper')])
X = X[~X.index.duplicated()].sort_index()
if X.index.tz is not None: X.index = X.index.tz_convert('America/Lima').tz_localize(None)
for c in X.columns:
    if any(k in c for k in ('status', 'modo', 'w_slot', 'w_delta', 'lim_oper')): X[c] = X[c].ffill(limit=1440)
ini, fin = X.index.min(), X.index.max()
q = spy.search({'Name': '/^IOC\\.PILE31\\.(AXB|BWI|UCS)_ALINEADO$/', 'Datasource Name': 'IOC Stockpile v3.1'}, quiet=True, all_properties=False).drop_duplicates('Name')
M = spy.pull(q, start=ini.tz_localize('America/Lima'), end=fin.tz_localize('America/Lima'), grid='1h', header='Name', quiet=True)
M = M.apply(pd.to_numeric, errors='coerce'); M.index = M.index.tz_convert('America/Lima').tz_localize(None)
M.columns = [c.split('.')[-1].replace('_ALINEADO', '').lower() for c in M.columns]
O = {'periodo': [str(ini), str(fin)], 'n_mineral_h': int(M.axb.notna().sum())}
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    on = (g('tph') > 2500) & (np.round(g('status')) == 1) & (np.round(g('modo')) == 1)
    lim = g('w_slot') - g('w_delta').fillna(0)
    d = pd.DataFrame({'tph': g('tph').where(on), 'peso': g('peso').where(on), 'rpm': g('rpm').where(on),
                      'enlim': ((g('peso') >= lim - 5) & on).astype(float).where(on), 'lim_oper': g('lim_oper').where(on),
                      'gap': (g('lim_oper') - g('tph')).where(on)})
    H = d.resample('1h').mean().join(M, how='inner').dropna(subset=['tph', 'axb', 'peso'])
    H = H[on.resample('1h').mean().reindex(H.index) >= 0.9]
    o = {'n_h': len(H)}
    o['corr'] = {k: round(float(H.tph.corr(H[k])), 2) for k in ('axb', 'peso', 'rpm', 'bwi', 'ucs') if k in H}
    o['corr_axb_peso'] = round(float(H.axb.corr(H.peso)), 2)
    o['corr_axb_enlim'] = round(float(H.axb.corr(H.enlim)), 2)
    b = pd.qcut(H.axb, 5)
    G = H.groupby(b).agg(axb=('axb', 'mean'), tph=('tph', 'mean'), peso=('peso', 'mean'), rpm=('rpm', 'mean'), enlim=('enlim', 'mean'), gap=('gap', 'mean'), n=('tph', 'size'))
    o['por_quintil_axb'] = [{k: (round(float(v), 2) if k in ('axb', 'rpm', 'enlim') else round(float(v))) for k, v in r.items()} for _, r in G.iterrows()]
    bp = pd.qcut(H.peso, 5)
    Gp = H.groupby(bp).agg(peso=('peso', 'mean'), tph=('tph', 'mean'), axb=('axb', 'mean'), n=('tph', 'size'))
    o['por_quintil_peso'] = [{k: (round(float(v), 1) if k == 'axb' else round(float(v))) for k, v in r.items()} for _, r in Gp.iterrows()]
    Z = H[['tph', 'axb', 'peso', 'rpm']].dropna()
    A = np.c_[np.ones(len(Z)), Z.axb, Z.peso, Z.rpm]
    beta, *_ = np.linalg.lstsq(A, Z.tph.values, rcond=None)
    pred = A @ beta
    o['reg'] = {'t_h_por_1_axb': round(float(beta[1]), 1), 't_h_por_10_t_peso': round(float(beta[2] * 10), 1), 't_h_por_0p1_rpm': round(float(beta[3] * 0.1), 1),
                'r2': round(float(1 - ((Z.tph - pred) ** 2).sum() / ((Z.tph - Z.tph.mean()) ** 2).sum()), 2)}
    Hl = H[H.enlim >= 0.5]
    o['en_limite'] = {'n_h': len(Hl), 'corr_tph_axb': round(float(Hl.tph.corr(Hl.axb)), 2) if len(Hl) > 30 else None}
    o['dispersion'] = []
    for k, Gq in H.groupby(b):
        p25, p75 = Gq.tph.quantile(.25), Gq.tph.quantile(.75)
        top, bot = Gq[Gq.tph >= p75], Gq[Gq.tph <= p25]
        o['dispersion'].append({'axb': round(float(Gq.axb.mean()), 1), 'p10': round(float(Gq.tph.quantile(.1))), 'p25': round(float(p25)), 'p50': round(float(Gq.tph.median())),
                                'p75': round(float(p75)), 'p90': round(float(Gq.tph.quantile(.9))),
                                'top': {'tph': round(float(top.tph.mean())), 'peso': round(float(top.peso.mean())), 'rpm': round(float(top.rpm.mean()), 2), 'enlim': round(float(top.enlim.mean()), 2), 'target': round(float(top.lim_oper.mean()))},
                                'bot': {'tph': round(float(bot.tph.mean())), 'peso': round(float(bot.peso.mean())), 'rpm': round(float(bot.rpm.mean()), 2), 'enlim': round(float(bot.enlim.mean()), 2), 'target': round(float(bot.lim_oper.mean()))}})
    O[L] = o
json.dump(O, open(D + 'tph_axb_disp.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps({L:O[L]['dispersion'] for L in ('SAG1','SAG2')}, ensure_ascii=False))