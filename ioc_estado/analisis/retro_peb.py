import json, os
import numpy as np
import pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
O = D + 'retro_peb/'
os.makedirs(O, exist_ok=True)
INI = '2026-05-07'
rng = np.random.default_rng(0)
CH = pd.read_parquet(D + 'chancado_peb_1h_css.parquet')
SO = pd.read_pickle(D + 'solidos_1h.pkl')
OUT = {'periodo': INI}
VARS = ['d_rpm', 'd_tg', 'd_sol', 'd_css', 'd_axb', 'd_tph']
def ols(Y, X, nb=300):
    A = np.c_[np.ones(len(X)), X]
    b = np.linalg.lstsq(A, Y, rcond=None)[0][1:]
    bs = []
    for _ in range(nb):
        j = rng.integers(0, len(Y), len(Y)); bs.append(np.linalg.lstsq(A[j], Y[j], rcond=None)[0][1:])
    bs = np.array(bs)
    return b, np.percentile(bs, 5, 0), np.percentile(bs, 95, 0)
for L in ('SAG1', 'SAG2'):
    X = pd.read_parquet(D + f'backtest_peso2_{L}.parquet').sort_index()
    X = X[~X.index.duplicated()]
    x = X[X.index >= INI].asfreq('1h')
    x = x.join(CH[['p1', 'p2', 'css', 'g']], how='left').join(SO[L][['sol', 'sp']].rename(columns={'sp': 'sol_sp'}), how='left')
    x['plim'] = x.p_slot - x.p_delta.fillna(0)
    x['rp'] = 100 * x.p_pv / x.tph
    x['n_cr'] = (x.p1 > 450).astype(int) + (x.p2 > 450).astype(int)
    ok = (x.tph > 2500)
    k = 3
    d = pd.DataFrame({'d_rpm': x.rpm.shift(-k) - x.rpm, 'd_tg': x.peso_tg.shift(-k) - x.peso_tg, 'd_sol': x.sol_sp.shift(-k) - x.sol_sp,
                      'd_css': x.css.shift(-k) - x.css, 'd_axb': x.axb.shift(-k) - x.axb, 'd_tph': x.tph.shift(-k) - x.tph,
                      'y_peb': x.p_pv.shift(-k) - x.p_pv, 'y_rp': x.rp.shift(-k) - x.rp})
    d = d[ok & ok.shift(-k).fillna(False)].dropna()
    d = d[(d.d_rpm.abs() < 1) & (d.d_tg.abs() < 80) & (d.d_sol.abs() < 3) & (d.d_css.abs() < 6)]
    ef = {}
    for y in ('y_peb', 'y_rp'):
        b, lo, hi = ols(d[y].values, d[VARS].values)
        ef[y] = {v: [round(float(b[i]), 3), round(float(lo[i]), 3), round(float(hi[i]), 3)] for i, v in enumerate(VARS)}
    ef['n'] = len(d)
    ef['unidades'] = 'por +1 rpm, +1 t de target, +1 % sólidos, +1 mm CSS, +1 Axb, +1 t/h; y_peb en t/h, y_rp en % de la alimentación'
    alto = (x.p_pv > x.plim - 50) & ok
    on = alto & ~alto.shift(1).fillna(False) & ~alto.shift(2).fillna(False) & ~alto.shift(3).fillna(False)
    ep = []
    g = (alto != alto.shift()).cumsum()
    dur = alto.groupby(g).transform('sum')
    for t0 in x.index[on.fillna(False)]:
        i = x.index.get_loc(t0)
        if i < 4 or i + 3 >= len(x):
            continue
        pre, at = x.iloc[i - 4:i - 1], x.iloc[i]
        s = x.iloc[i:i + int(dur.iloc[i])]
        ep.append(dict(t0=str(t0), horas=int(dur.iloc[i]), peb_pico=round(float(s.p_pv.max())), plim=round(float(at.plim)),
                       exceso=round(float((s.p_pv - (s.plim - 50)).clip(lower=0).sum())),
                       d_axb=at.axb - pre.axb.mean(), d_tph=at.tph - pre.tph.mean(), d_peso=at.peso - pre.peso.mean(),
                       d_rpm=at.rpm - pre.rpm.mean(), d_sol=at.sol_sp - pre.sol_sp.mean(), d_css=at.css - pre.css.mean(),
                       hopper=at.hopper, n_cr=int(at.n_cr), rpm=at.rpm, axb=at.axb, tph=at.tph,
                       a_rpm_pre=x.rpm.iloc[i] - x.rpm.iloc[i - 2], a_tg_pre=x.peso_tg.iloc[i] - x.peso_tg.iloc[i - 2],
                       a_sol_pre=x.sol_sp.iloc[i] - x.sol_sp.iloc[i - 2],
                       a_rpm_pos=x.rpm.iloc[i + 2] - x.rpm.iloc[i], a_tg_pos=x.peso_tg.iloc[i + 2] - x.peso_tg.iloc[i],
                       a_sol_pos=x.sol_sp.iloc[i + 2] - x.sol_sp.iloc[i], a_tph_pos=x.tph.iloc[i + 2] - x.tph.iloc[i]))
    E = pd.DataFrame(ep)
    nor = ok & ~alto.rolling(9, center=True, min_periods=1).max().astype(bool)
    base = {}
    for v, s in (('d_axb', x.axb), ('d_tph', x.tph), ('d_peso', x.peso), ('d_rpm', x.rpm), ('d_sol', x.sol_sp), ('d_css', x.css)):
        dd = (s - s.shift(1).rolling(3).mean().shift(1))[nor].dropna()
        base[v] = round(float(dd.mean()), 3)
    aviso = {v: dict(antes_de_episodio=round(float(E[v].mean()), 3), normal=base[v]) for v in base} if len(E) else {}
    rp_ = ef['y_peb']
    if len(E):
        E['baja_pre'] = (E.a_rpm_pre * rp_['d_rpm'][0] + E.a_tg_pre * rp_['d_tg'][0] + E.a_sol_pre * rp_['d_sol'][0])
        E['grupo'] = np.where(E.baja_pre <= -5, 'movió antes (baja pebbles)', np.where(E.baja_pre >= 5, 'movió antes (sube pebbles)', 'no movió antes'))
        comp = E.groupby('grupo').agg(n=('horas', 'size'), horas=('horas', 'mean'), exceso=('exceso', 'mean'), pico_sobre_lim=('peb_pico', 'mean')).round(1)
        cf = []
        for _, e in E.iterrows():
            dr = -0.25 if e.rpm - 0.25 >= 8.0 else 0.0
            dpk = dr * rp_['d_rpm'][0] + (-20) * rp_['d_tg'][0] + (-0.5) * rp_['d_sol'][0] + ((-1) * rp_['d_css'][0] if (pd.notna(e.d_css) and x.css.get(pd.Timestamp(e.t0), np.nan) > 16) else 0)
            dtph = dr * 0
            cf.append(dict(baja_peb=round(float(dpk)), evita=bool(e.peb_pico + dpk < e.plim - 50)))
        CF = pd.DataFrame(cf)
        E = pd.concat([E.reset_index(drop=True), CF], axis=1)
        resumen_cf = dict(baja_peb_mediana=round(float(CF.baja_peb.median())), evitaria_pct=round(100 * float(CF.evita.mean())))
    else:
        comp, resumen_cf = pd.DataFrame(), {}
    disp = {}
    if len(E):
        for v, thr in (('d_axb', -3), ('d_tph', 80), ('d_peso', 15), ('d_rpm', 0.15), ('d_sol', 0.5)):
            disp[v] = round(100 * float(((E[v] <= thr) if thr < 0 else (E[v] >= thr)).mean()))
    OUT[L] = dict(efectos=ef, episodios=len(E), horas_altas=int(alto.sum()), horas_validas=int(ok.sum()),
                  aviso_3h=aviso, disparadores_pct=disp, actuar_antes=comp.reset_index().to_dict('records') if len(comp) else [],
                  contrafactual=resumen_cf,
                  durante=dict(subieron_rpm=int((E.a_rpm_pos >= 0.1).sum()) if len(E) else 0, bajaron_rpm=int((E.a_rpm_pos <= -0.1).sum()) if len(E) else 0,
                               bajaron_tg=int((E.a_tg_pos <= -5).sum()) if len(E) else 0, subieron_tg=int((E.a_tg_pos >= 5).sum()) if len(E) else 0,
                               bajaron_sol=int((E.a_sol_pos <= -0.25).sum()) if len(E) else 0, subieron_sol=int((E.a_sol_pos >= 0.25).sum()) if len(E) else 0,
                               bajaron_tph=int((E.a_tph_pos <= -50).sum()) if len(E) else 0),
                  top=E.sort_values('exceso', ascending=False).head(6)[['t0', 'horas', 'peb_pico', 'plim', 'exceso', 'axb', 'rpm', 'n_cr', 'd_axb', 'd_tph', 'baja_peb']].round(2).to_dict('records') if len(E) else [])
    E.to_csv(O + f'episodios_{L}.csv', index=False)
H = pd.read_parquet(D + 'backtest_peso2_SAG1.parquet')[['hopper']].sort_index()
H = H[~H.index.duplicated()]
H = H[H.index >= INI].asfreq('1h').join(CH[['p1', 'p2', 'g', 'css']], how='left')
H['n_cr'] = (H.p1 > 450).astype(int) + (H.p2 > 450).astype(int)
hi = H.hopper > 72
on = hi & ~hi.shift(1).fillna(False) & ~hi.shift(2).fillna(False)
rows = []
for t0 in H.index[on.fillna(False)]:
    i = H.index.get_loc(t0)
    if i < 4:
        continue
    rows.append(dict(t0=str(t0), n_cr=int(H.n_cr.iloc[i]), n_cr_pre=int(H.n_cr.iloc[i - 3]), d_g=float(H.g.iloc[i] - H.g.iloc[i - 3:i].mean()),
                     css=float(H.css.iloc[i]) if pd.notna(H.css.iloc[i]) else None))
R = pd.DataFrame(rows)
OUT['hopper'] = dict(episodios=len(R), una_cr_al_inicio_pct=round(100 * float((R.n_cr < 2).mean())) if len(R) else None,
                     bajo_carga_de_cr_pct=round(100 * float((R.n_cr < R.n_cr_pre).mean())) if len(R) else None,
                     sube_generacion_t_h=round(float(R.d_g.median())) if len(R) else None, horas=int(hi.sum()))
json.dump(OUT, open(O + 'resumen.json', 'w'), indent=1, ensure_ascii=False, default=str)
print('ok')