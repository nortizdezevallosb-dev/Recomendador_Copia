import glob, json, os, pickle
import numpy as np, pandas as pd
BASE = '/home/datalab/.ioc_estado/'
CASOS = [
    (0, 'En el límite del operador', '#5aa9ff', 'TPH a menos de 3 % del límite'),
    (1, 'Peso', '#ff9f43', 'el peso del molino limita'),
    (2, 'Peso con velocidad al máximo', '#ff5e57', 'el peso limita y no queda velocidad para compensar'),
    (3, 'Potencia', '#c56cf0', 'la potencia limita'),
    (4, 'Pebbles y circuito', '#ffd32a', 'límite de pebbles o hopper alto'),
    (5, 'Optimizador de planta', '#34e7e4', 'el optimizador baja el objetivo'),
    (6, 'Sobrecarga o corte del DCS', '#ff3f8e', 'sobrecarga del molino o corte de alimentación'),
    (7, 'Parada o APC fuera', '#8a9aa6', 'molino detenido o APC fuera de servicio'),
    (8, 'Límite reducido', '#9fe6a0', 'en el límite, pero el límite está bajo lo normal'),
    (9, 'Pérdida sin causa clara', '#ffffff', 'el TPH cae sin restricción dominante'),
]
def caso(f, loss, lim, lim_p50, sob, corte):
    if f['par'] >= 0.25:
        return 7
    if corte or (sob >= 0.10 and loss >= 0.03):
        return 6
    if loss < 0.03:
        return 8 if lim < 0.95 * lim_p50 else 0
    dom = max(('peso', 'pot', 'peb', 'opt'), key=lambda k: f[k])
    if f[dom] < 0.15:
        return 9
    if dom == 'peso':
        return 2 if f['rpmsat'] >= 0.5 else 1
    return {'pot': 3, 'peb': 4, 'opt': 5}[dom]
def main():
    P = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(BASE + 'analisis/anual_seq/*.pkl'))]
    C = pd.concat([p['C'] for p in P]); C = C[~C.index.duplicated()]
    EP = [e for p in P for e in p['ep']]
    S = {}
    for L in ('SAG1', 'SAG2'):
        F = pd.concat([p[L] for p in P]); F = F[~F.index.duplicated()].sort_index()
        W = pd.read_parquet(BASE + f'analisis/ce_walkforward_{L}_12m.parquet')
        F = F.join(W[['CE_obs', 'CE_seg', 'CE_pro']])
        S[L] = F
    desde, hasta = pd.Timestamp('2025-10-29 07:00'), S['SAG1'].index.max().floor('12h') + pd.Timedelta('7h')
    guardias = pd.date_range(desde, hasta, freq='12h')
    guardias = [g for g in guardias if g + pd.Timedelta('12h') <= S['SAG1'].index.max() + pd.Timedelta('1min')]
    out = []
    for g in guardias:
        out.append({'t': f'{g:%Y-%m-%d}', 'tu': 'D' if g.hour == 7 else 'N', 'ts': f'{g:%Y-%m-%d %H:%M}', 'L': {}})
    meta = {'desde': f'{desde:%d-%b-%Y}', 'hasta': f'{guardias[-1] + pd.Timedelta("12h"):%d-%b-%Y}',
            'generado': f'{pd.Timestamp.now(tz="America/Lima"):%Y-%m-%d %H:%M}',
            'casos': [{'id': i, 'nombre': n, 'color': c, 'desc': d} for i, n, c, d in CASOS], 'kpi': {}, 'mapa': {}, 'aprende': {}}
    for L in ('SAG1', 'SAG2'):
        F = S[L]
        lim_p50 = float(F.lim[F.tph > 500].median())
        epL = [e for e in EP if e['linea'] == L]
        RQ = pd.read_parquet(BASE + f'analisis/recursivo_{L}_1h.parquet')
        perd_min = (F.lim - F.tph.clip(lower=0)).clip(lower=0) / 60
        cub = pd.Series(False, index=F.index)
        for e in epL:
            if e.get('raiz'):
                cub.loc[pd.Timestamp(e['ini']):pd.Timestamp(e['fin'])] = True
        filas = []
        for k, g in enumerate(guardias):
            b = g + pd.Timedelta('12h') - pd.Timedelta('1min')
            x = F.loc[g:b]
            if len(x) < 600:
                continue
            run = x.tph > 500
            xr = x[run]
            lim = float(x.lim.median()) if x.lim.notna().any() else np.nan
            perd = float((x.lim - x.tph.clip(lower=0)).clip(lower=0).sum() / 60) if x.lim.notna().any() else 0.0
            loss = perd / (lim * 12) if lim and lim > 0 else 0.0
            sh = lambda c: float(xr[c].mean()) if len(xr) and c in xr else 0.0
            f = {'peso': sh('peso'), 'pot': sh('potencia'), 'peb': sh('pebbles'), 'opt': sh('optimizador'), 'lim': sh('limite'),
                 'par': float(((x.parada == 1) | (x.apc_fuera == 1)).mean()),
                 'rpmsat': float((xr.rpm >= xr.rpm_hi - 0.05).mean()) if len(xr) and xr.rpm_hi.notna().any() else 0.0}
            sob = float((xr.sobrecarga >= 1).mean()) if len(xr) else 0.0
            corte = bool((x.corte_dcs == 1).any())
            c = caso(f, loss, lim, lim_p50, sob, corte)
            ucs = float(xr.m_ucs.mean()) if g >= pd.Timestamp('2026-05-01') and xr.m_ucs.notna().mean() > 0.5 else None
            hip = float((xr.m_hya.fillna(0) + xr.m_hyb.fillna(0)).mean() * 100) if xr.m_hya.notna().mean() > 0.5 else None
            axb = float(xr.m_axb.mean()) if xr.m_axb.notna().any() else None
            bwi = float(xr.m_bwi.mean()) if xr.m_bwi.notna().any() else None
            mineral = bool((ucs is not None and ucs >= 80) or (hip is not None and hip >= 50))
            ce = x[['CE_obs', 'CE_seg', 'CE_pro']].dropna()
            ce_o, ce_s, ce_p = (float(ce[c_].mean()) if len(ce) > 120 else None for c_ in ('CE_obs', 'CE_seg', 'CE_pro'))
            ep = [e for e in epL if pd.Timestamp(e['ini']) <= b and pd.Timestamp(e['fin']) >= g]
            expl = float(perd_min.loc[g:b][cub.loc[g:b]].sum())
            ident = None if loss < 0.03 else bool(expl >= 0.5 * perd)
            raiz = [e['texto'][:320] for e in sorted(ep, key=lambda e: -e['perdida_t'])[:2]]
            rq = RQ.loc[g:b].dropna(subset=['ce_obs', 'ce_rec'])
            gr = round(float(100 * (rq.ce_obs.mean() / rq.ce_rec.mean() - 1)), 2) if len(rq) >= 6 else None
            ida = round(float(RQ.dureza.loc[g:b].mean()), 2) if RQ.dureza.loc[g:b].notna().any() else None
            rqh = RQ.reindex(pd.date_range(g, periods=12, freq='1h'))
            H = x.resample('1h')
            def hc(h):
                hr = h[h.tph > 500]
                if len(h) == 0:
                    return 7
                fh = {'peso': float(hr.peso.mean()) if len(hr) else 0, 'pot': float(hr.potencia.mean()) if len(hr) else 0,
                      'peb': float(hr.pebbles.mean()) if len(hr) else 0, 'opt': float(hr.optimizador.mean()) if len(hr) else 0,
                      'par': float(((h.parada == 1) | (h.apc_fuera == 1)).mean()),
                      'rpmsat': float((hr.rpm >= hr.rpm_hi - 0.05).mean()) if len(hr) and hr.rpm_hi.notna().any() else 0}
                lh = float(h.lim.median()) if h.lim.notna().any() else np.nan
                lo = float((h.lim - h.tph.clip(lower=0)).clip(lower=0).mean() / lh) if lh and lh > 0 else 0
                return caso(fh, lo, lh, lim_p50, float((hr.sobrecarga >= 1).mean()) if len(hr) else 0, bool((h.corte_dcs == 1).any()))
            hh = {'tph': [None if pd.isna(v) else round(float(v)) for v in H.tph.mean()],
                  'lim': [None if pd.isna(v) else round(float(v)) for v in H.lim.median()],
                  'ce': [None if pd.isna(v) else round(float(v), 2) for v in H.CE_obs.mean()],
                  'seg': [None if pd.isna(v) else round(float(v), 2) for v in H.CE_seg.mean()],
                  'r': [hc(h) for _, h in H],
                  'rec': [None if pd.isna(v) else round(float(v), 2) for v in rqh.ce_rec],
                  'ida': [None if pd.isna(v) else round(float(v), 2) for v in rqh.dureza]}
            filas.append({'k': k, 'c': c, 'tph': round(float(x.tph.mean())), 'lim': None if pd.isna(lim) else round(lim), 'perd': round(perd),
                          'loss': loss, 'f': {a: round(v, 3) for a, v in f.items()}, 'min': mineral,
                          'm': {'ucs': ucs, 'hip': hip, 'axb': axb, 'bwi': bwi}, 'ce': ce_o, 'seg': ce_s, 'pro': ce_p,
                          'id': ident, 'expl': expl, 'r': raiz, 'h': hh, 'gr': gr, 'ida': ida})
        hist = {}
        for r in filas:
            if r['ce'] and r['seg']:
                res = np.log(r['ce'] / r['seg'])
                prev = hist.get(r['c'], [])
                corr = float(np.median(prev[-30:])) if len(prev) >= 5 else 0.0
                r['gs'] = round(100 * (r['ce'] / r['seg'] - 1), 2)
                r['gc'] = r['gr']
                r['gp'] = round(100 * (r['ce'] / r['pro'] - 1), 2) if r['pro'] else None
                hist.setdefault(r['c'], []).append(res)
            else:
                r['gs'] = r['gc'] = r['gp'] = None
        df = pd.DataFrame(filas)
        df['mes'] = [f'{guardias[k]:%b-%y}' for k in df.k]
        con = df[df.loss >= 0.03]
        meta['kpi'][L] = {'guardias': int(len(df)), 'identificado': float(100 * con.expl.clip(upper=con.perd).sum() / max(con.perd.sum(), 1)),
                          'brecha_seg': float(df.gs.abs().mean()), 'brecha_corr': float(df.gc.abs().mean()),
                          'brecha_seg_6s': float(df[df.k >= 2 * 321].gs.abs().mean()), 'brecha_rec_6s': float(df[df.k >= 2 * 321].gc.abs().mean()), 'perdida_kt': float(df.perd.sum() / 1000)}
        meses = list(dict.fromkeys(df.mes))
        meta['mapa'][L] = {'meses': meses, 'filas': [{'c': int(c), 'v': [None if not len(df[(df.c == c) & (df.mes == m)].gs.dropna()) else round(float(df[(df.c == c) & (df.mes == m)].gs.abs().mean()), 1) for m in meses]}
                                                    for c in sorted(df.c.unique())]}
        ap = []
        for c in sorted(df.c.unique()):
            d = df[df.c == c].dropna(subset=['gs'])
            if not len(d):
                continue
            h = len(d) // 2
            dl = d[d.loss >= 0.03]
            ap.append({'c': int(c), 'n': int(len(d)), 'ident': None if not len(dl) else round(float(100 * dl.id.astype(float).mean())),
                       'base': round(float(d.gs.abs().mean()), 2), 'corr': round(float(d.gc.abs().mean()), 2),
                       'm1': round(float(d.gc.dropna().iloc[:h].abs().mean()), 2) if h else None, 'm2': round(float(d.gc.dropna().iloc[h:].abs().mean()), 2)})
        meta['aprende'][L] = ap
        for r in filas:
            o = out[r['k']]
            o['L'][L] = {kk: r[kk] for kk in ('c', 'tph', 'lim', 'perd', 'f', 'min', 'm', 'gs', 'gc', 'gp', 'id', 'r', 'h', 'ida')}
            for kk in ('ucs', 'hip', 'axb', 'bwi'):
                v = o['L'][L]['m'][kk]; o['L'][L]['m'][kk] = None if v is None or pd.isna(v) else round(v, 1)
        df.drop(columns=['h', 'r', 'f', 'm']).to_parquet(BASE + f'analisis/guardias_12m_{L}.parquet')
    J = {'meta': meta, 'g': out}
    def limpio(o):
        if isinstance(o, dict):
            return {k: limpio(v) for k, v in o.items()}
        if isinstance(o, list):
            return [limpio(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    json.dump(limpio(J), open(BASE + 'analisis/guardias_12m.json', 'w'), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return meta
if __name__ == '__main__':
    print(json.dumps(main()['kpi'], indent=1))