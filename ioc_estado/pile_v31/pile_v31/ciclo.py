import numpy as np, pandas as pd, os, joblib, json, gc
from . import sensor_pile as sp, indicadores as ind, finos as fn
from .limpieza import hampel
from .columnas import preparar_entrada
VENTANA_H=48
HORIZ=(60,120)
CONF_COD={'alta':0,'media':1,'baja (cráteres abiertos)':2,'baja (señal plana)':3,'baja (cobertura)':4,'no publicable':5}
CRAT_COD={'pila llenándose':0,'balanceada':1,'cráteres abriéndose':2,'cráteres abiertos':3}
_AQUI=os.path.join(os.path.dirname(__file__),'artefactos')
_MODELOS=None
def modelos_finos():
    global _MODELOS
    if _MODELOS is None: _MODELOS=joblib.load(os.path.join(_AQUI,'finos_gbm.joblib'))
    return _MODELOS
def ganancias_finos():
    return {int(k):{int(i):v for i,v in g.items()} for k,g in json.load(open(os.path.join(_AQUI,'finos_calibracion.json')))['ganancias_pp'].items()}
def calcular(d, d_balance=None, variables=None, con_finos=True, guardas=None):
    g={'cobertura_minima':0.6,'cobertura_parcial':0.85,'nivel_minimo':60,'latencia_maxima_cu_mina_min':30,**(guardas or {})}
    d=preparar_entrada(d)
    variables=variables or sp.MINA
    v=d['Cu mina'].where(d['Cu mina']>0)
    ult=pd.Series(np.where(v.notna(),np.arange(len(v)),np.nan),index=d.index).ffill()
    latencia=pd.Series(np.arange(len(v)),index=d.index)-ult
    out=pd.DataFrame(index=d.index)
    D=sp.deficit(d); nuc=sp.nucleo(d,D=D)
    for col in variables:
        nom=col.replace(' mina','')
        y,c=sp.alinear(d,col,nuc)
        out[f'{nom} alineado']=y
        if col=='Cu mina': out['cobertura']=c
        for H in ((30,)+HORIZ if col=='Cu mina' else HORIZ):
            yp,fp=sp.proyectar(d,col,H,D=D,nuc=nuc)
            out[f'{nom} +{H} min']=yp
            if col=='Cu mina': out[f'fraccion en pila +{H} min']=fp
        gc.collect()
    res=sp.residencia(nuc)
    tbar=res['residencia p50 (min)']/sp.gamma.ppf(0.5,a=sp.PARAMS['N'],scale=1/sp.PARAMS['N'])
    out['residencia media (min)']=tbar
    out=out.join(sp.edad_salida(nuc))
    out['ETA p10 (min)']=res['residencia p10 (min)']; out['ETA p50 (min)']=res['residencia p50 (min)']; out['ETA p90 (min)']=res['residencia p90 (min)']
    cp,_=hampel(d['Cu planta'])
    out['Cu planta limpio']=cp
    out['Cu alineado corregido']=sp.corregir(out['Cu alineado'])
    resid=cp-out['Cu alineado corregido']
    for H in (30,60,120):
        out[f'Cu planta pronostico +{H} min']=sp.corregir(out[f'Cu +{H} min'])+ind.pronostico_residuo(resid,H)
    niv=d['Nivel Stock Pile'].where((d['Nivel Stock Pile']>=5)&(d['Nivel Stock Pile']<=100)).ffill()
    out['deficit (t)']=D
    est=ind.estado_crateres(D); out['estado crateres']=est.map(CRAT_COD)
    act=ind.actividad(out['Cu alineado']); out['actividad ley']=act
    conf=ind.confianza(act,out['cobertura'],D,niv,g['nivel_minimo'],g['cobertura_minima']); out['confianza']=conf.map(CONF_COD)
    out['publicable']=(conf!='no publicable').astype(int)
    out['latencia ley (min)']=latencia
    if d_balance is not None:
        b=ind.balance_masa(preparar_entrada(d_balance)).reindex(out.index,method='ffill')
        out['t por punto de radar']=b['t_por_punto']; out['alarma balance']=b['alarma_balance']
    if con_finos:
        d['finos_ch']=fn.finos_chancado(d)
        ftr,_=sp.alinear(d,'finos_ch',nuc)
        mods=modelos_finos()
        for L in (1,2):
            Z=fn.malla(d,nuc['M'],ftr,D,L)
            pr=fn.predecir(mods,Z,L,plan=False)
            out=out.join(pr.reindex(out.index,method='ffill'))
    salud=pd.Series(0,index=out.index)
    salud[out['cobertura']<g['cobertura_parcial']]=1
    salud[latencia>g['latencia_maxima_cu_mina_min']]=2
    if 'alarma balance' in out: salud[out['alarma balance']==1]=3
    salud[out['publicable']==0]=4
    out['salud']=salud
    ley=[c for c in out.columns if c.endswith((' alineado',' +30 min',' +60 min',' +120 min')) and not c.startswith(('SAG','fraccion'))]+['Cu alineado corregido']
    out.loc[out['publicable']==0,ley]=np.nan
    return out
def ultima(out):
    r=out.iloc[-1]
    return {k:(None if pd.isna(v) else float(v)) for k,v in r.items()}