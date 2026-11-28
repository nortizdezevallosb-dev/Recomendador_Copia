import json, sys
from pathlib import Path
import numpy as np, pandas as pd
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import estado_molino as em
def base_historica():
    D = pd.read_pickle("/home/datalab/.claude_peb/ds_1min.pkl")
    EV = pd.read_pickle("/home/datalab/.claude_peb/bolas_eventos.pkl")
    out = {}
    for L in em.LINEAS:
        d = D[L]
        ev = EV[(EV.molino == "SAG " + L[-1])]
        rec = ev.groupby(ev.inicio.dt.floor("min")).masa_kg.sum().reindex(d.index).fillna(0)
        out[L] = pd.DataFrame({f"{L}_TPH": d.tph, f"{L}_Pebbles": d.ret, f"{L}_Potencia": d.pot, f"{L}_RPM": d.rpm,
                               f"{L}_Peso": d.peso, f"{L}_recarga_kg": rec, "ok": (d.calidad == True) & (d.mina_ok == True)},
                              index=d.index)
    return out
def calibrar():
    cfg = em.cargar(); H = base_historica(); res = {}
    for L in em.LINEAS:
        df = H[L]
        E = em.estado(df, L, cfg)
        G = em.geometria(E.MT, L)
        Bb = E.BOLAS_T
        c, det = em.desfase_balanza(L, cfg, lambda t: (float(G.acero_t.asof(t)), float(G.V_m3.asof(t))),
                                    lambda t: float(Bb.asof(t)))
        op = df.ok & (df[f"{L}_RPM"] > 6) & (df[f"{L}_TPH"] > 1500) & E.J.notna()
        X = pd.DataFrame({"Potencia": df[f"{L}_Potencia"], "RPM": df[f"{L}_RPM"], "W_fis": E.W_CARGA_T, "J": E.J,
                          "D_fis": G.D_m, "peso_muestra": 1.0})[op].iloc[::3]
        X.attrs["geometria"] = "dinamica"
        k = em.hp.calibrar_fisica(X)
        res[L] = dict(P0=k["P0"], K=round(k["K"], 4), desfase_t=round(c, 1), mediciones=det,
                      provisional=sum(d["usar"] for d in det) < 2, n=int(len(X)))
        print(L, res[L])
    json.dump(res, open(AQUI / "cal_estado.json", "w"), indent=1, ensure_ascii=False)
    return res
if __name__ == "__main__":
    calibrar()