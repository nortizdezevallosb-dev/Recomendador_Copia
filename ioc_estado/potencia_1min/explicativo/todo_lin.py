import sys, numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from scipy.optimize import lsq_linear
ALL={"SAG1":["C4","C5","C6","C7"],"SAG2":["C3","C4","C5","C6","C7"]}
def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e,float)**2)))
def ajustar(t,feats,desg,cotas={"NM":(0,np.inf)}):
    cs=sorted(t.camp.unique()); Dm=pd.get_dummies(t.camp,prefix="c").astype(float)
    B=[t[feats].to_numpy(float)]; cols=list(feats)
    if desg=="comun": B.append(t[["d1","d1_2"]].to_numpy(float)); cols+=["d1","d1_2"]
    if desg=="lineal": B.append(t[["d1"]].to_numpy(float)); cols+=["d1"]
    B.append(Dm.to_numpy()); cols+=list(Dm.columns)
    A=np.hstack(B); y=t.Potencia.to_numpy(float); w=np.sqrt(t.peso_muestra.to_numpy(float))
    lo=[cotas.get(c,(-np.inf,np.inf))[0] for c in cols]; hi=[cotas.get(c,(-np.inf,np.inf))[1] for c in cols]
    co=dict(zip(cols,lsq_linear(A*w[:,None],y*w,bounds=(lo,hi),lsmr_tol="auto").x))
    fe=[co[f"c_{c}"] for c in cs]
    return dict(feats=[c for c in cols if not c.startswith("c_")],co=co,b0=float(np.median(fe)),fe=dict(zip(cs,fe)))
def base(M,X): return pd.Series(X[M["feats"]].to_numpy(float)@np.array([M["co"][k] for k in M["feats"]])+M["b0"],index=X.index)
def anclado(M,X):
    b=base(M,X); r=(np.log(X.Potencia.where(X.Potencia>0))-np.log(b.where(b>0))).where(~X.excluir)
    a=r.rolling("3D",min_periods=60).median().shift(freq="1D").reindex(X.index,method="ffill").fillna(0)
    return b*np.exp(a), a
F0=["NM","NM2","Axb","P80","arranque"]
VAR={"chancadoras":F0+["chancadoras"],"retorno":F0+["pebret"],"retorno+bolas":F0+["pebret","NB"]}
import os
if os.environ.get("VARS"): VAR={k:VAR[k] for k in os.environ["VARS"].split(",")}
DESG=os.environ.get("DESG","comun,lineal,ninguno").split(",")
if __name__=="__main__":
    mill=sys.argv[1]
    X=pd.read_pickle(f"Xh_{mill}.pkl"); X=X[X.camp.isin(ALL[mill])]
    need=list(set(sum(VAR.values(),[]))|{"d1","Potencia"})
    t=X[~X.excluir].dropna(subset=need)
    for vn,feats in VAR.items():
        for desg in DESG:
            ea,es,bias,pc=[],[],{},{}
            for h in ALL[mill]:
                if (t.camp==h).sum()<50000: continue
                M=ajustar(t[t.camp!=h],feats,desg); te=X[X.camp==h]; ev=(~te.excluir)&(te.d1>=4)
                pa,_=anclado(M,te); ps=base(M,te)
                ea.append((te.Potencia-pa)[ev]); es.append((te.Potencia-ps)[ev]); bias[h]=round(float((te.Potencia-ps)[ev].median())); pc[h]=round(rm((te.Potencia-pa)[ev]))
            print(f"{mill} {vn:14s} desgaste={desg:8s} · campaña nueva con ancla {rm(pd.concat(ea)):4.0f} · sin ancla {rm(pd.concat(es)):5.0f} kW · con ancla por campaña {pc} · sesgo de nivel sin ancla {bias}",flush=True)