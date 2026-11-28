import json
import numpy as np
import pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
O = D + 'holistico/'
INI = '2026-05-07'
POT_MAX = {"SAG1": 19.7, "SAG2": 22.0}
K = json.load(open('/home/datalab/.ioc_estado/modelos/k_hol.json'))['k_hol']
X = pd.read_parquet(D + 'restr_1min_base.parquet')
X = X[X.index >= INI]
_lc = [c for c in X.columns if any(k in c for k in ('peso_tg', 'peso_hi_dcs', 'peso_lo_dcs', 'lim_oper', 'rpm_hi', 'w_slot', 'w_delta', 'p_slot', 'p_delta', 'g0_', 'gm_', 'w_tau', 'modo', 'status', 'opt'))]
X[_lc] = X[_lc].ffill(limit=1440)
AXB = {L: pd.read_parquet(D + f'backtest_peso2_{L}.parquet')[['axb', 'Jc']].sort_index().pipe(lambda s: s[~s.index.duplicated()]) for L in ('SAG1', 'SAG2')}
ncr = (X.cr1 > 450).astype(int) + (X.cr2 > 450).astype(int)
OUT = {'periodo': [str(X.index[0]), str(X.index[-1])]}
Z = {}
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}']
    tph, lim = g('tph'), g('lim_oper')
    on = (tph > 2500) & (g('modo').round() == 1) & (g('status').round() == 1)
    gain = g('g0_tph') * g('gm_tph').fillna(1); tau = g('w_tau').fillna(40)
    hi = g('w_slot') - g('w_delta').fillna(0); plim = g('p_slot') - g('p_delta').fillna(0)
    cap = pd.DataFrame({'lim': lim, 'peso': tph + (K[L] * (hi - g('w_ss')) / (gain * tau)).clip(-300, 300),
                        'peb': tph + ((plim - g('p_pv')) / 0.5).clip(-300, 300),
                        'pot': (tph * POT_MAX[L] / g('k_pv').where(g('k_pv') > 5)).clip(upper=tph + 300)})
    b = cap.idxmin(1)
    rmax = g('rpm') >= g('rpm_hi') - 0.02
    Z[L] = pd.DataFrame({'tph': tph, 'lim': lim, 'on': on, 'b': b, 'rmax': rmax, 'rpm': g('rpm'), 'rpm_hi': g('rpm_hi'),
                         'hol_peb': (plim - g('p_pv')), 'hol_pot': POT_MAX[L] - g('k_pv'), 'hol_peso_t': hi - g('w_ss'),
                         'opt': g('opt'), 'p_pv': g('p_pv'), 'peso': g('peso'), 'tg': g('peso_tg')})
    Z[L]['axb'] = AXB[L].axb.reindex(X.index, method='ffill', limit=120)
    Z[L]['Jc'] = AXB[L].Jc.reindex(X.index, method='ffill', limit=120)
A = {}
for L in ('SAG1', 'SAG2'):
    z = Z[L]; m = z.on & (z.b == 'peso') & z.rmax; n = z.on & (z.b == 'peso') & ~z.rmax; o = z.on & (z.b == 'lim')
    desc = lambda s: dict(pct=round(100 * float(s.sum() / z.on.sum()), 1), tph=round(float(z.tph[s].mean())), brecha=round(float((z.lim - z.tph)[s].mean())),
                          rpm=round(float(z.rpm[s].mean()), 2), rpm_hi=round(float(z.rpm_hi[s].mean()), 2), hol_pebbles_t_h=round(float(z.hol_peb[s].mean())),
                          hol_potencia_MW=round(float(z.hol_pot[s].mean()), 2), axb=round(float(z.axb[s].mean()), 1), Jc=round(float(z.Jc[s].mean()), 1),
                          pebbles=round(float(z.p_pv[s].mean())))
    h = z.resample('5min').median(numeric_only=True)
    st = (z.on & (z.b == 'peso') & z.rmax).resample('5min').mean() > 0.6
    d_hi = h.rpm_hi.shift(-1) - h.rpm_hi
    ev = h.index[(d_hi >= 0.1) & st]
    rows = []
    last = None
    for t in ev:
        if last is not None and t - last < pd.Timedelta('2h'):
            continue
        last = t
        a0 = h.loc[t - pd.Timedelta('30min'):t]; a1 = h.loc[t + pd.Timedelta('90min'):t + pd.Timedelta('150min')]
        if len(a0) < 4 or len(a1) < 8 or a1.tph.min() < 2500:
            continue
        rows.append(dict(t=str(t), d_rpm_hi=float(d_hi.loc[t]), d_rpm=float(a1.rpm.mean() - a0.rpm.mean()), d_tph=float(a1.tph.mean() - a0.tph.mean()),
                         d_peb=float(a1.p_pv.mean() - a0.p_pv.mean()), d_axb=float(a1.axb.mean() - a0.axb.mean())))
    E = pd.DataFrame(rows)
    ctl = h.index[st & (d_hi.abs() < 0.01)][::24]
    cr = []
    for t in ctl:
        a0 = h.loc[t - pd.Timedelta('30min'):t]; a1 = h.loc[t + pd.Timedelta('90min'):t + pd.Timedelta('150min')]
        if len(a0) < 4 or len(a1) < 8 or a1.tph.min() < 2500:
            continue
        cr.append(dict(d_tph=float(a1.tph.mean() - a0.tph.mean()), d_peb=float(a1.p_pv.mean() - a0.p_pv.mean()), d_axb=float(a1.axb.mean() - a0.axb.mean())))
    C = pd.DataFrame(cr)
    A[L] = dict(peso_con_rpm_max=desc(m), peso_sin_rpm_max=desc(n), en_target=desc(o),
                subidas_limite_rpm=dict(n=len(E), **({k: round(float(E[k].mean()), 2) for k in ('d_rpm_hi', 'd_rpm', 'd_tph', 'd_peb', 'd_axb')} if len(E) else {})),
                control_sin_cambio=dict(n=len(C), **({k: round(float(C[k].mean()), 1) for k in ('d_tph', 'd_peb', 'd_axb')} if len(C) else {})))
OUT['A_peso_rpm_max'] = A
B = {}
for L in ('SAG1', 'SAG2'):
    z = Z[L]
    tp = z.tph.rolling(5, center=True, min_periods=3).median()
    para = tp < 1000
    p_run = para.astype(int).groupby((para != para.shift()).cumsum()).transform('size')
    fin = z.index[(para.shift(1) == True) & (~para) & (p_run.shift(1) >= 30)]
    rows = []
    for t0 in fin:
        w = z.loc[t0:t0 + pd.Timedelta('8h')]
        tw = tp.loc[t0:t0 + pd.Timedelta('8h')]
        if len(w) < 300 or (tw.iloc[60:] < 1000).any():
            continue
        lim0 = float(w.lim.iloc[60:180].median())
        if not np.isfinite(lim0) or lim0 < 2800:
            continue
        r90 = tw[tw >= lim0 - 60]
        t90 = (r90.index[0] - t0).total_seconds() / 60 if len(r90) else np.nan
        on_t = w.on[w.on].index
        t_on = (on_t[0] - t0).total_seconds() / 60 if len(on_t) else np.nan
        perd = float((lim0 - tw.iloc[:int(t90) if np.isfinite(t90) else len(tw)]).clip(lower=0).sum() / 60)
        post = w.iloc[int(t90):int(t90) + 60] if np.isfinite(t90) else w.iloc[0:0]
        rows.append(dict(t0=str(t0), min_hasta_target=t90, min_hasta_apc_auto=t_on, t_perdidas=perd, lim=lim0,
                         peso_al_limite_despues=bool((post.b == 'peso').mean() > 0.5) if len(post) else None,
                         caida_despues=bool((tp.loc[post.index] < lim0 - 200).mean() > 0.3) if len(post) else None,
                         axb=float(w.axb.iloc[:120].mean()), Jc0=float(w.Jc.iloc[:30].mean())))
    R = pd.DataFrame(rows)
    if len(R):
        q = R.min_hasta_target.quantile([.25, .5, .75])
        R['grupo'] = np.where(R.min_hasta_target <= q[.25], 'rápida (p25)', np.where(R.min_hasta_target >= q[.75], 'lenta (p75)', 'media'))
        cmp_ = R.groupby('grupo').agg(n=('lim', 'size'), min_target=('min_hasta_target', 'median'), min_apc=('min_hasta_apc_auto', 'median'),
                                      t_perdidas=('t_perdidas', 'mean'), peso_al_limite=('peso_al_limite_despues', 'mean'), caida=('caida_despues', 'mean'),
                                      axb=('axb', 'mean'), Jc0=('Jc0', 'mean')).round(2)
        gap = float((R.t_perdidas - R.t_perdidas.where(R.min_hasta_target <= q[.5], np.nan).fillna(R.t_perdidas[R.min_hasta_target <= q[.5]].mean())).clip(lower=0).sum())
        dias = (X.index[-1] - X.index[0]).total_seconds() / 86400
        B[L] = dict(arranques=len(R), min_hasta_target=dict(p25=round(float(q[.25])), p50=round(float(q[.5])), p75=round(float(q[.75]))),
                    min_hasta_apc_auto_mediana=round(float(R.min_hasta_apc_auto.median())), t_perdidas_por_arranque=round(float(R.t_perdidas.mean())),
                    comparacion=cmp_.reset_index().to_dict('records'),
                    potencial_si_lentas_como_mediana_t_h_prom=round(gap / (dias * 24), 1))
        R.to_csv(O + f'rampas_{L}.csv', index=False)
OUT['B_rampas'] = B
C = {}
h = pd.DataFrame({'hop': X.hopper, 'faja': X.faja, 'ncr': ncr, 'peb_tot': X['SAG1.p_pv'] + X['SAG2.p_pv'],
                  **{f'{L}_{k}': Z[L][k] for L in ('SAG1', 'SAG2') for k in ('tph', 'lim', 'opt', 'on', 'hol_peb', 'b')}}).resample('5min').agg(
    {**{c: 'median' for c in ['hop', 'faja', 'ncr', 'peb_tot'] + [f'{L}_{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'lim', 'opt', 'hol_peb')]},
     **{f'{L}_on': 'mean' for L in ('SAG1', 'SAG2')}, **{f'{L}_b': (lambda s: s.mode().iloc[0] if len(s.dropna()) else None) for L in ('SAG1', 'SAG2')}})
h['opt_tot'] = h.SAG1_opt + h.SAG2_opt; h['lim_tot'] = h.SAG1_lim + h.SAG2_lim
for L in ('SAG1', 'SAG2'):
    o = h[f'{L}_on'] > 0.9
    baja = o & (h[f'{L}_opt'] < h[f'{L}_lim'] - 30)
    frena = baja & (h[f'{L}_tph'] >= h[f'{L}_opt'] - 60)
    nb = o & ~baja
    var = ['hop', 'faja', 'ncr', 'peb_tot', f'{L}_hol_peb', 'opt_tot', 'lim_tot']
    comp = pd.DataFrame({'optimizador_frena': h.loc[frena, var].mean(), 'optimizador_bajo_sin_frenar': h.loc[baja & ~frena, var].mean(), 'sin_optimizador': h.loc[nb, var].mean()}).round(1)
    d = h[f'{L}_opt'] - h[f'{L}_opt'].shift(6)
    caida = o & (d <= -50)
    pre = pd.DataFrame({v: (h[v] - h[v].shift(6))[caida].mean() for v in ['hop', 'faja', 'peb_tot', f'{L}_hol_peb']}, index=['antes_de_bajar']).T
    base = pd.DataFrame({v: (h[v] - h[v].shift(6))[o & (d.abs() < 10)].mean() for v in ['hop', 'faja', 'peb_tot', f'{L}_hol_peb']}, index=['normal']).T
    C[L] = dict(pct_tiempo_objetivo_bajo_target=round(100 * float(baja[o].mean()), 1), pct_tiempo_frenando=round(100 * float(frena[o].mean()), 1),
                comparacion=comp.to_dict(), cambio_30min_antes_de_que_baje=pd.concat([pre, base], axis=1).round(1).to_dict(),
                corr_objetivo_vs=dict(hopper=round(float(h.loc[o, f'{L}_opt'].corr(h.loc[o, 'hop'])), 2), pebbles_total=round(float(h.loc[o, f'{L}_opt'].corr(h.loc[o, 'peb_tot'])), 2),
                                      faja=round(float(h.loc[o, f'{L}_opt'].corr(h.loc[o, 'faja'])), 2), otra_linea_tph=round(float(h.loc[o, f'{L}_opt'].corr(h.loc[o, ('SAG2' if L == 'SAG1' else 'SAG1') + '_tph'])), 2)),
                bajo_hopper_alto_pct=round(100 * float((h.hop[frena] > 70).mean()), 0), bajo_peb_cerca_pct=round(100 * float((h[f'{L}_hol_peb'][frena] < 60).mean()), 0))
both = (h.SAG1_on > 0.9) & (h.SAG2_on > 0.9)
C['suma_objetivos'] = dict(opt_tot_p10_p50_p90=[round(float(x)) for x in h.opt_tot[both].quantile([.1, .5, .9])],
                           lim_tot_p50=round(float(h.lim_tot[both].median())),
                           corr_opt1_opt2=round(float(h.SAG1_opt[both].corr(h.SAG2_opt[both])), 2))
OUT['C_optimizador'] = C
json.dump(OUT, open(O + 'tres_huecos.json', 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(OUT, ensure_ascii=False, default=str))