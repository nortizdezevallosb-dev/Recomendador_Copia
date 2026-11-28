import sys, json
import numpy as np, pandas as pd, yaml
import os
from pathlib import Path
R = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, R)
import nucleo, alimentacion as al
from peb_fuente import mapa_parquet
CFG = yaml.safe_load(open(f'{R}/config.yaml'))
B = pd.read_parquet('base_1min.parquet')
INI = pd.Timestamp('2025-08-22 12:29')
def crudo_de(L):
    mp_ = mapa_parquet(L) | {'deficit': 'MIN_deficit (t)'}
    c = pd.DataFrame({k: B[v] for k, v in mp_.items()}, index=B.index)
    return c
def fisica(L, crudo, X, camp):
    m = CFG['modelos'][L]
    f = nucleo.Fisica(json.load(open(f'{R}/modelos/{m["fisico"]}')), m['z_ref'], CFG['r_c_por_linea'][L])
    kd = np.full(len(crudo), np.nan); kb = kd.copy(); fc = kd.copy()
    for c in camp.unique():
        s = (camp == c).values
        a, b, g = f.tasas(crudo, X, c)
        kd[s], kb[s], fc[s] = a[s], b[s], g[s]
    F = crudo.TPH.clip(lower=0).fillna(0).values; Rr = crudo.Retorno.clip(lower=0).fillna(0).values
    n = len(crudo); M = np.empty(n); m_ = 100.0
    for t in range(n):
        M[t] = m_
        e = (F[t] * fc[t] + Rr[t] * f.rc) / 60
        s = min(kd[t] + kb[t], 0.95) * m_
        if np.isfinite(e) and np.isfinite(s):
            m_ = max(0.0, m_ + e - s)
    zv = np.r_[np.nan, 60 * kd[:-1] * M[:-1]]
    return pd.DataFrame({'fen_log': np.log(np.clip(zv, 1, None)), 'M_log': np.log(np.clip(M, 1e-3, None)),
                         'kd': kd, 'kb': kb, 'clasif': kd / (kd + kb), 'fc': fc}, index=crudo.index)
def construir(L, filtrado):
    crudo = crudo_de(L)
    pico = pd.Series(False, index=crudo.index)
    if filtrado:
        crudo, pico = al.filtrar(crudo)
    camp = B[f'{L}_campana']
    X = nucleo.variables(crudo, True, nucleo.Estado(linea=L), crudo[['recarga_kg', 'TPH']])
    kg = crudo.recarga_kg.clip(lower=0).fillna(0); t = crudo.TPH.clip(lower=0).fillna(0) / 60
    kga = kg.groupby(camp).cumsum(); ta = t.groupby(camp).cumsum()
    X['bolas_exceso_gpt'] = (X.bolas_gpt_7d - kga * 1000 / ta.where(ta > 1e5)).astype('float32')
    X = X.join(al.variables(crudo).astype('float32'))
    X = X.join(fisica(L, crudo, X, camp).astype('float32'))
    ZV = crudo.ZV
    otra = B['ZV2_Pebbles' if L == 'SAG1' else 'ZV1_Pebbles']
    congel = ZV.diff().abs().lt(1e-6)
    gc = (congel != congel.shift()).cumsum()
    congel = congel & congel.groupby(gc).transform('sum').ge(10)
    op = ((crudo.TPH > 1500) & (crudo.RPM > 6) & (ZV > 50) & ~congel & ((ZV + otra) < 1450)
          & (crudo.publicable.fillna(0) > 0.5) & X[['lTPH', 'lRPM', 'lAxb']].notna().all(axis=1))
    X['y'] = np.log(ZV.where(op)).astype('float32')
    X['gen'] = ZV.astype('float32'); X['op'] = op.astype('int8'); X['pico'] = pico.astype('int8')
    X['campana'] = camp.values
    X = X.loc[INI:]
    X.to_parquet(f'X_{L}_{"f" if filtrado else "b"}.parquet')
    print(L, filtrado, X.shape, 'op', int(X.op.sum()), 'picos', int(pico.sum()))
if __name__ == '__main__':
    construir(sys.argv[1], sys.argv[2] == 'f')