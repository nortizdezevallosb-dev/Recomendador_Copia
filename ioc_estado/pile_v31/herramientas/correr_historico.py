import sys, glob, gc, json, os, numpy as np, pandas as pd, pyarrow.parquet as pq, joblib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pile_v31 import sensor_pile as sp, indicadores as ind, finos as fn
from pile_v31.limpieza import hampel
src=sys.argv[1] if len(sys.argv)>1 else '/mnt/user-data/uploads'
dst=sys.argv[2] if len(sys.argv)>2 else 'salida'; os.makedirs(dst,exist_ok=True)
TS='timestamp (hora Lima)'
COLS=sp.MINA+['Cu planta','Nivel Stock Pile','SAG1_TPH','SAG2_TPH','Ton CH Prim Tot','Ton CH Prim 1','Ton CH Prim 2',
 'SAG1_Finos','SAG2_Finos','Fracción pasante acumulada -1 Faja 1 CH Prim','Fracción pasante acumulada -1 Faja 2 CH Prim']\
 +[f'Feeder {i} efectivo' for i in range(1,9)]
dfs=[]
for f in sorted(glob.glob(os.path.join(src,'*.parquet'))):
    t=pq.read_table(f,columns=COLS+[TS]).to_pandas()
    dfs.append(t.astype({c:'float32' for c in t.columns if t[c].dtype==np.float64}))
d=pd.concat(dfs); d=d[~d.index.duplicated(keep='last')].sort_index(); del dfs; gc.collect()
print('filas',len(d),d.index.min(),'→',d.index.max())
D=sp.deficit(d); nuc=sp.nucleo(d,D=D)
out=pd.DataFrame(index=d.index)
for col in sp.MINA:
    y,c=sp.alinear(d,col,nuc); out[col.replace(' mina',' mina alineado')]=y.astype('float32')
    if col=='Cu mina': out['cobertura']=c.astype('float32')
    gc.collect()
d['finos_ch']=fn.finos_chancado(d)
ftr,_=sp.alinear(d,'finos_ch',nuc)
out['finos chancado alineado']=ftr.astype('float32')
out=out.join(sp.residencia(nuc).astype('float32'))
M=nuc['M']; del nuc; gc.collect()
cp,_=hampel(d['Cu planta'])
out['Cu planta limpio']=cp.astype('float32')
out['Cu mina alineado corregido']=sp.corregir(out['Cu mina alineado']).astype('float32')
res=(cp-out['Cu mina alineado corregido'])
for H in (30,60,120):
    out[f'residuo +{H} min']=ind.pronostico_residuo(res,H).astype('float32')
nivel=d['Nivel Stock Pile'].astype(float).where(lambda z:(z>=5)&(z<=100)).ffill()
out['deficit_t']=D.astype('float32')
out['estado crateres']=ind.estado_crateres(D).astype('category')
act=ind.actividad(out['Cu mina alineado'].astype(float))
out['actividad ley']=act.astype('float32')
out['confianza']=ind.confianza(act,out['cobertura'],D,nivel).astype('category')
out=out.join(ind.balance_masa(d).astype({'t_por_punto':'float32','r_balance':'float32'}))
mallas={L:fn.malla(d,M,ftr,D,L) for L in (1,2)}
modelos,informe=fn.entrenar(mallas); G=fn.ganancias(d,M)
joblib.dump(modelos,os.path.join(dst,'finos_gbm.joblib'))
json.dump({'informe_test_2026':informe,'ganancias_pp':G},open(os.path.join(dst,'finos_calibracion.json'),'w'),indent=1)
fin=pd.concat([fn.predecir(modelos,mallas[L],L) for L in (1,2)],axis=1)
fin.astype('float32').to_parquet(os.path.join(dst,'finos_pronostico_10min.parquet'),compression='zstd')
out.index.name=TS
out.to_parquet(os.path.join(dst,'stockpile_v31_1min.parquet'),compression='zstd')
print(json.dumps(informe,indent=1)); print('ganancias',G)
print('confianza:',out['confianza'][out.index>='2024-09-15'].value_counts(normalize=True).round(3).to_dict())
print('estado cráteres:',out['estado crateres'][out.index>='2024-09-15'].value_counts(normalize=True).round(3).to_dict())
print('alarma balance: %.1f%% del tiempo'%(out['alarma_balance'][out.index>='2024-09-15'].mean()*100))