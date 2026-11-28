import json
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
rng = np.random.default_rng(7)
cols = ['hopper', 'cr1', 'cr2'] + [f'{L}.{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'peso', 'w_slot', 'w_delta', 'modo', 'status', 'lim_oper')]
X0 = pd.read_parquet(D + 'restr_1min_base.parquet', columns=cols).sort_index()
X0 = X0[~X0.index.duplicated()].asfreq('1min')
for c in X0.columns:
    if any(k in c for k in ('w_slot', 'w_delta', 'modo', 'status', 'lim_oper')):
        X0[c] = X0[c].ffill(limit=1440)
OUT = {'nota': 't/h = toneladas perdidas / horas con APC en automático'}
def eventos(c, pre):
    c = np.nan_to_num(np.asarray(c, float)).astype(bool)
    prev = pd.Series(c.astype(float)).shift(1).rolling(pre, min_periods=pre).max().values
    return np.where(c & (prev == 0))[0]
X = X0[X0.index >= '2026-05-07']
H = 60
A = {}
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}'].values
    tph = g('tph'); peso = g('peso'); hi = g('w_slot') - np.nan_to_num(g('w_delta'))
    on = (tph > 2500) & (np.round(g('modo')) == 1) & (np.round(g('status')) == 1)
    t10 = pd.Series(tph).rolling(10, min_periods=5).mean().values
    def perdida(i):
        ref = np.nanmean(tph[i - 15:i - 4])
        w = t10[i:i + H]
        return float(np.nansum(np.clip(ref - w, 0, None)) / 60.0)
    ev = [i for i in eventos((peso >= hi) & on, 30) if 30 < i < len(X) - H and on[i - 30:i + H].all()]
    lt = np.array([perdida(i) for i in ev])
    lejos = pd.Series(((peso < hi - 30) & on).astype(float)).rolling(H + 30, min_periods=H + 30).min().shift(-H).values == 1
    cand = np.where(lejos)[0]; cand = cand[(cand > 30) & (cand < len(X) - H)]
    pl = np.array([perdida(i) for i in rng.choice(cand, min(3000, len(cand)), replace=False)])
    horas = on.sum() / 60.0
    neta = lt.mean() - pl.mean()
    idx = X.index[ev]
    gu = ((idx - pd.Timedelta(hours=7)).floor('12h'))
    sh = pd.Series(lt - pl.mean(), index=gu).groupby(level=0).sum()
    hs = pd.Series(on.astype(float), index=(X.index - pd.Timedelta(hours=7)).floor('12h')).groupby(level=0).sum() / 60
    hs = hs[hs >= 10]
    sh = sh.reindex(hs.index).fillna(0)
    A[L] = dict(toques=len(ev), toques_por_guardia=round(len(ev) / len(hs), 2), horas_auto=round(horas),
                t_por_toque=round(float(lt.mean()), 1), t_por_toque_med=round(float(np.median(lt)), 1),
                t_placebo=round(float(pl.mean()), 1), t_neta_por_toque=round(float(neta), 1),
                th_equiv=round(float(neta * len(ev) / horas), 1),
                kt_anio=round(float(neta * len(ev) / horas * 8760 * (horas / (len(X) / 60)) / 1000), 0),
                guardias=len(hs), t_guardia_media=round(float(sh.mean()), 0), t_guardia_sd=round(float(sh.std()), 0),
                tph_medio=round(float(np.nanmean(tph[on]))), techo_medio=round(float(np.nanmean(g('lim_oper')[on]))),
                disponibilidad_auto=round(float(horas / (len(X) / 60)), 2))
    bs = [rng.choice(lt, len(lt)).mean() - rng.choice(pl, len(pl)).mean() for _ in range(500)]
    A[L]['t_neta_ic80'] = [round(float(np.percentile(bs, 10)), 1), round(float(np.percentile(bs, 90)), 1)]
OUT['premio_frenazos'] = A
Y = X0
hop = Y.hopper.values; ncr = (np.nan_to_num(Y.cr1.values) > 0.5).astype(int) + (np.nan_to_num(Y.cr2.values) > 0.5).astype(int)
tt = np.nansum(np.c_[Y['SAG1.tph'].values, Y['SAG2.tph'].values], 1)
okm = (Y['SAG1.tph'].values > 2000) & (Y['SAG2.tph'].values > 2000)
ev = eventos((hop >= 65) & (ncr < 2), 60)
rows = []
for i in ev:
    if i < 60 or i + 240 >= len(Y) or not okm[i - 30:i].all():
        continue
    w = np.where(ncr[i:i + 61] == 2)[0]
    if not len(w):
        continue
    dly = int(w[0])
    pre = np.nanmean(tt[i - 15:i])
    post = tt[i:i + 180]
    rows.append(dict(i=i, t=str(Y.index[i]), dly=dly, slope=float(hop[i] - hop[i - 30]), tph0=float(pre),
                     t_perdidas=float(np.nansum(np.clip(pre - post, 0, None)) / 60), hop_max=float(np.nanmax(hop[i:i + 180]))))
E = pd.DataFrame(rows)
E['grupo'] = np.where(E.dly <= 15, 'temprano', np.where(E.dly >= 16, 'tarde', None))
E['sq'] = pd.qcut(E.slope, 3, labels=False, duplicates='drop'); E['tq'] = pd.qcut(E.tph0, 3, labels=False, duplicates='drop')
dif, ws, det = [], [], []
for (a, b), S in E.groupby(['sq', 'tq']):
    e, l = S[S.grupo == 'temprano'], S[S.grupo == 'tarde']
    if len(e) >= 2 and len(l) >= 2:
        dif.append(l.t_perdidas.mean() - e.t_perdidas.mean()); ws.append(min(len(e), len(l)))
        det.append([int(a), int(b), len(e), len(l), round(float(e.t_perdidas.mean())), round(float(l.t_perdidas.mean()))])
ws = np.array(ws, float)
efecto = float(np.sum(np.array(dif) * ws) / ws.sum()) if len(ws) else None
bs = []
for _ in range(500):
    Eb = E.sample(len(E), replace=True, random_state=int(rng.integers(1e9)))
    d_, w_ = [], []
    for _k, S in Eb.groupby(['sq', 'tq']):
        e, l = S[S.grupo == 'temprano'], S[S.grupo == 'tarde']
        if len(e) >= 2 and len(l) >= 2:
            d_.append(l.t_perdidas.mean() - e.t_perdidas.mean()); w_.append(min(len(e), len(l)))
    if w_:
        bs.append(np.sum(np.array(d_) * np.array(w_)) / np.sum(w_))
dias = (Y.index[-1] - Y.index[0]).days
ntarde = int((E.grupo == 'tarde').sum())
OUT['chancadora'] = dict(periodo=[str(Y.index[0]), str(Y.index[-1])], n_temprano=int((E.grupo == 'temprano').sum()), n_tarde=ntarde,
                         t_perdidas_crudo={'temprano': round(float(E[E.grupo == 'temprano'].t_perdidas.mean())), 'tarde': round(float(E[E.grupo == 'tarde'].t_perdidas.mean()))},
                         hop78_pct={'temprano': round(100 * float((E[E.grupo == 'temprano'].hop_max >= 78).mean())), 'tarde': round(100 * float((E[E.grupo == 'tarde'].hop_max >= 78).mean()))},
                         efecto_emparejado_t=None if efecto is None else round(efecto), ic80=[round(float(np.percentile(bs, 10))), round(float(np.percentile(bs, 90)))] if bs else None,
                         estratos=det, eventos_tarde_por_anio=round(ntarde / dias * 365),
                         th_equiv=None if efecto is None else round(efecto * ntarde / (dias * 24), 1))
P = {}
for L in A:
    sd, m = A[L]['t_guardia_sd'], A[L]['t_guardia_media']
    for red in (0.3, 0.5):
        d = red * m
        n = int(np.ceil(2 * (1.96 + 0.84) ** 2 * sd ** 2 / d ** 2)) if d > 0 else None
        P[f'{L}_red{int(red * 100)}'] = dict(guardias_por_brazo=n, semanas=None if n is None else round(2 * n / 14, 1))
OUT['piloto'] = P
json.dump(OUT, open(D + 'ejecutivo_6m.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(OUT, ensure_ascii=False, default=str))