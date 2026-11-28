import json, os
import numpy as np
import pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
O = D + 'retro_6m/'
os.makedirs(O, exist_ok=True)
INI, UMBRAL, REF = '2026-05-07', 3100.0, 3300.0
SENS_J = 0.048
RPMMAX = {'SAG1': 9.2, 'SAG2': 9.3}
ILIM = {'SAG1': 4000, 'SAG2': 3950}
SENS = {"SAG1": {"rpm+": dict(tph=20, ce=0.21, peb=39), "rpm-": dict(tph=-22, ce=-0.20, peb=-35),
                 "peso+": dict(tph=2, ce=0.05, peb=4), "peso-": dict(tph=-1, ce=-0.06, peb=-24)},
        "SAG2": {"rpm+": dict(tph=36, ce=0.21, peb=79), "rpm-": dict(tph=-40, ce=-0.22, peb=-57),
                 "peso+": dict(tph=-26, ce=0.08, peb=5), "peso-": dict(tph=21, ce=-0.09, peb=4)}}
CAL = {"SAG1": {("rpm", "peb"): 0.074}, "SAG2": {("rpm", "peb"): 0.52, ("peso", "ce"): 0.47}}
SOL_EF = {"SAG1": dict(tph=4, ce=0.0, peb=5.0), "SAG2": dict(tph=17, ce=-0.063, peb=6.5)}
PEB_TPH = 0.25
CAUSAS = ['chancado', 'pebbles', 'peso', 'corriente', 'rpm_max', 'target', 'duro']
NOM = {'chancado': 'chancado / hopper (una chancadora o hopper > 75 %)', 'pebbles': 'pebbles de la línea en su límite',
       'peso': 'peso en su límite', 'corriente': 'corriente cerca del límite', 'rpm_max': 'velocidad al máximo',
       'target': 'target de TPH del operador bajo', 'duro': 'mineral duro (Axb < 40) sin otra restricción', 'otro': 'sin restricción identificada'}
def efecto(L, dr, dw, ds):
    c = CAL[L]; o = {"tph": 0.0, "ce": 0.0, "peb": 0.0}
    if dr:
        e = SENS[L]["rpm+" if dr > 0 else "rpm-"]
        for q in o:
            o[q] += e[q] * abs(dr) / 0.25 * c.get(("rpm", q), 1.0)
    if dw:
        for q in o:
            o[q] += (SENS[L]["peso+"][q] - SENS[L]["peso-"][q]) / 40.0 * dw * c.get(("peso", q), 1.0)
    if ds:
        for q in o:
            o[q] += SOL_EF[L][q] * ds
    return o
CH = pd.read_parquet(D + 'chancado_peb_1h_css.parquet')
SO = pd.read_pickle(D + 'solidos_1h.pkl')
R = {}
HORAS = []
EPIS = []
for L in ('SAG1', 'SAG2'):
    X = pd.read_parquet(D + f'backtest_peso2_{L}.parquet').sort_index()
    X = X[~X.index.duplicated()]
    lib = X.dropna(subset=['axb', 'Jb', 'dias', 'Jc', 'rpm'])
    Z = lib[['axb', 'Jb', 'dias']].values.astype(float); mu, sd = Z.mean(0), Z.std(0); Zs = (Z - mu) / sd
    LJc, Lrpm = lib.Jc.values, lib.rpm.values
    x = X[X.index >= INI].asfreq('1h')
    x = x.join(CH[['p1', 'p2', 'css']], how='left').join(SO[L][['sol', 'sp']].rename(columns={'sp': 'sol_sp'}), how='left')
    x['n_cr'] = (x.p1 > 450).astype(int) + (x.p2 > 450).astype(int)
    x['plim'] = x.p_slot - x.p_delta.fillna(0)
    f = pd.DataFrame(index=x.index)
    f['chancado'] = x.hopper > 72
    f['pebbles'] = x.p_pv > x.plim - 30
    f['peso'] = x.peso > x.peso_hi_dcs - 60
    f['corriente'] = x.I > ILIM[L] - 150
    f['rpm_max'] = x.rpm >= RPMMAX[L] - 0.1
    f['target'] = (x.lim_oper < 3150) & (x.tph >= x.lim_oper - 60)
    f['duro'] = x.axb < 40
    causa = pd.Series('otro', index=x.index)
    for c in reversed(CAUSAS):
        causa[f[c].fillna(False)] = c
    low = (x.tph < UMBRAL) & (x.tph >= 2500)
    fut = lambda s, k: s.shift(-k)
    x['d_tg'] = fut(x.peso_tg, 3) - x.peso_tg
    x['d_rpm'] = x.rpm.shift(-1).rolling(3).mean().shift(-2) - x.rpm
    x['d_sol'] = fut(x.sol_sp, 3) - x.sol_sp
    x['d_ncr'] = fut(x.n_cr, 2) - x.n_cr
    x['d_lim'] = fut(x.lim_oper, 3) - x.lim_oper
    x['tph_3a5'] = pd.concat([fut(x.tph, k) for k in (3, 4, 5)], axis=1).mean(1)
    x['d_tph'] = x.tph_3a5 - x.tph
    x['recupera'] = (fut(x.tph, 4) >= UMBRAL).astype(float).where(fut(x.tph, 4).notna())
    rec = []
    for t in x.index[low.fillna(False)]:
        r = x.loc[t]; cz = causa[t]
        if pd.isna(r.rpm) or pd.isna(r.peso_tg):
            rec.append((t, None)); continue
        z = (np.array([r.axb, r.Jb, r.dias], float) - mu) / sd
        nbi = np.argsort(((Zs - z) ** 2).sum(1))[:400] if np.all(np.isfinite(z)) else None
        Rr = [0.0] + ([-0.25] if r.rpm - 0.25 >= 8.0 else []) + ([0.25] if (r.rpm + 0.25 <= RPMMAX[L] + 1e-6 and not f.corriente[t]) else [])
        W = [0.0]
        for dw in (-20.0, -10.0, 10.0, 20.0):
            w = r.peso_tg + dw
            if dw > 0 and (f.peso[t] or f.corriente[t] or w > r.peso_hi_dcs - 30):
                continue
            if w < r.peso_tg - 40:
                continue
            W.append(dw)
        Dd = [0.0]
        if pd.notna(r.sol_sp):
            if r.sol_sp + 0.5 <= 78 and not (f.pebbles[t] or f.chancado[t]):
                Dd.append(0.5)
            if r.sol_sp - 0.5 >= 74:
                Dd.append(-0.5)
        reg_peb = cz in ('chancado', 'pebbles')
        best = None
        for dr in Rr:
            for dw in W:
                for ds in Dd:
                    n = (dr != 0) + (dw != 0) + (ds != 0)
                    if not n:
                        continue
                    if nbi is not None:
                        Jn = r.Jc + dw * SENS_J; rn = r.rpm + dr
                        k = int(((np.abs(LJc[nbi] - Jn) <= 1.0) & (np.abs(Lrpm[nbi] - rn) <= 0.2)).sum())
                        if k < 15:
                            continue
                    e = efecto(L, dr, dw, ds)
                    if reg_peb:
                        g = -e['peb'] / PEB_TPH
                    else:
                        if pd.notna(r.plim) and r.p_pv + e['peb'] > r.plim - 30 and e['peb'] > 0:
                            continue
                        g = e['tph']
                    sc = g - 5 * n
                    if best is None or sc > best[0]:
                        best = (sc, dict(r_rpm=dr, r_peso=dw, r_sol=ds, gan=round(g), r_tph=round(e['tph']), r_peb=round(e['peb']), r_ce=round(e['ce'], 2)))
        rec.append((t, best[1] if best and best[1]['gan'] >= 10 else None))
    RC = pd.DataFrame([dict(t=t, **(v or {})) for t, v in rec]).set_index('t') if rec else pd.DataFrame()
    H = x.loc[low.fillna(False)].copy()
    H['causa'] = causa[H.index]
    for c in CAUSAS:
        H['f_' + c] = f.loc[H.index, c].fillna(False)
    H = H.join(RC, how='left')
    H['L'] = L
    H['def_umbral'] = UMBRAL - H.tph
    H['def_target'] = (H.lim_oper.clip(upper=3500) - H.tph).clip(lower=0)
    HORAS.append(H)
    g = (low != low.shift()).cumsum()
    for _, s in x[low.fillna(False)].groupby(g[low.fillna(False)]):
        cz = causa[s.index].value_counts()
        EPIS.append(dict(L=L, inicio=str(s.index[0]), fin=str(s.index[-1]), horas=len(s), tph_min=round(s.tph.min()), tph_med=round(s.tph.mean()),
                         t_bajo_3100=round((UMBRAL - s.tph).sum()), causa=cz.index[0], causa_pct=round(100 * cz.iloc[0] / len(s)),
                         hopper_max=round(s.hopper.max()), una_cr_h=int((s.n_cr < 2).sum()), axb_med=round(s.axb.mean(), 1),
                         d_tg=round(s.peso_tg.iloc[-1] - s.peso_tg.iloc[0]), d_rpm=round(s.rpm.iloc[-1] - s.rpm.iloc[0], 2),
                         d_lim=round(s.lim_oper.iloc[-1] - s.lim_oper.iloc[0])))
H = pd.concat(HORAS)
E = pd.DataFrame(EPIS).sort_values('t_bajo_3100', ascending=False)
H.to_parquet(O + 'horas.parquet'); E.to_csv(O + 'episodios.csv', index=False)
rng = np.random.default_rng(0)
out = {'periodo': [INI, str(H.index.max())], 'umbral': UMBRAL}
for L in ('SAG1', 'SAG2'):
    h = H[H.L == L]
    tot = int(((pd.read_parquet(D + f'backtest_peso2_{L}.parquet').index >= INI)).sum())
    cz = h.groupby('causa').agg(horas=('tph', 'size'), t_bajo=('def_umbral', 'sum'), tph=('tph', 'mean'), hopper=('hopper', 'mean'), axb=('axb', 'mean'))
    cz['pct'] = 100 * cz.horas / len(h)
    cz = cz.sort_values('horas', ascending=False).round(1)
    hr = h[h.gan.notna()] if 'gan' in h else h.iloc[:0]
    lev = {}
    for k, nom in (('r_peso', 'peso'), ('r_rpm', 'rpm'), ('r_sol', 'sólidos')):
        if k in hr:
            v = hr[k].fillna(0)
            lev[nom] = {'sube': int((v > 0).sum()), 'baja': int((v < 0).sum())}
    porcausa_rec = {}
    for c, s in h.groupby('causa'):
        sr = s[s.gan.notna()] if 'gan' in s else s.iloc[:0]
        porcausa_rec[c] = dict(horas=len(s), con_rec=len(sr), gan_med=None if not len(sr) else round(float(sr.gan.median())),
                               peso=None if not len(sr) else round(float(sr.r_peso.mean()), 1), rpm=None if not len(sr) else round(float(sr.r_rpm.mean()), 2),
                               sol=None if not len(sr) else round(float(sr.r_sol.mean()), 2),
                               una_cr_pct=round(100 * float((s.n_cr < 2).mean())), target_bajo_pct=round(100 * float(s.f_target.mean())))
    val = {}
    for k, act, thr in (('r_peso', 'd_tg', 5), ('r_rpm', 'd_rpm', 0.1), ('r_sol', 'd_sol', 0.25)):
        if k not in hr:
            continue
        s = hr[(hr[k].fillna(0) != 0) & hr.d_tph.notna()].copy()
        if len(s) < 20:
            continue
        sg = np.sign(s[k]); a = s[act]
        s['grupo'] = np.where((np.sign(a) == sg) & (a.abs() >= thr), 'siguió', np.where((np.sign(a) == -sg) & (a.abs() >= thr), 'contrario', 'no movió'))
        tb = s.groupby('grupo').agg(n=('d_tph', 'size'), d_tph=('d_tph', 'mean'), recupera=('recupera', 'mean')).round(2)
        def dif(ss):
            num = den = 0.0
            for c, q in ss.groupby('causa'):
                A, B = q[q.grupo == 'siguió'].d_tph, q[q.grupo == 'no movió'].d_tph
                if len(A) >= 3 and len(B) >= 3:
                    w = min(len(A), len(B)); num += w * (A.mean() - B.mean()); den += w
            return num / den if den else np.nan
        d0 = dif(s); bs = []
        for _ in range(300):
            bs.append(dif(s.iloc[rng.integers(0, len(s), len(s))]))
        bs = [b for b in bs if np.isfinite(b)]
        val[k] = dict(tabla=tb.reset_index().to_dict('records'),
                      siguio_menos_nomovio=None if not np.isfinite(d0) else round(float(d0)),
                      ic90=None if len(bs) < 50 else [round(float(np.percentile(bs, 5))), round(float(np.percentile(bs, 95)))])
    ops = dict(subio_target=int((h.d_lim > 25).sum()), bajo_target=int((h.d_lim < -25).sum()),
               bajo_peso_tg=int((h.d_tg <= -5).sum()), subio_peso_tg=int((h.d_tg >= 5).sum()),
               subio_rpm=int((h.d_rpm >= 0.1).sum()), bajo_rpm=int((h.d_rpm <= -0.1).sum()),
               cargo_cr=int((h.d_ncr > 0).sum()), recupera_pct=round(100 * float(h.recupera.mean()), 0))
    mes = h.groupby(h.index.to_period('M')).agg(horas=('tph', 'size'), t_bajo=('def_umbral', 'sum')).round(0)
    out[L] = dict(horas_totales=tot, horas_bajo=len(h), pct_bajo=round(100 * len(h) / tot, 1), t_bajo_3100=round(float(h.def_umbral.sum())),
                  t_bajo_target=round(float(h.def_target.sum())), episodios=int((E.L == L).sum()),
                  causas=cz.reset_index().to_dict('records'), recomendacion=dict(horas_con_rec=len(hr), palancas=lev, por_causa=porcausa_rec,
                  gan_total_t=round(float(hr.gan.sum())) if len(hr) else 0),
                  validacion=val, operacion=ops, mes={str(k): v for k, v in mes.to_dict('index').items()},
                  top=E[E.L == L].head(8).to_dict('records'))
json.dump(out, open(O + 'resumen.json', 'w'), indent=1, ensure_ascii=False, default=str)
print('ok', {L: (out[L]['horas_bajo'], out[L]['episodios']) for L in ('SAG1', 'SAG2')})