import sys, os, glob, json, numpy as np, pandas as pd, pyarrow.parquet as pq, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker as mt, matplotlib.dates as mdates
src=sys.argv[1] if len(sys.argv)>1 else '/mnt/user-data/uploads'
dst=sys.argv[2] if len(sys.argv)>2 else 'salida'
TS='timestamp (hora Lima)'
o=pd.read_parquet(os.path.join(dst,'stockpile_v31_1min.parquet')); idx=o.index
C=['Cu mina','SAG1_TPH','SAG2_TPH','SAG1_Finos','SAG2_Finos']
d=pd.concat([pq.read_table(f,columns=C+[TS]).to_pandas() for f in sorted(glob.glob(os.path.join(src,'*.parquet')))])
d=d[~d.index.duplicated(keep='last')].sort_index().reindex(idx).astype(float)
q=d.SAG1_TPH+d.SAG2_TPH
y=o['Cu mina alineado'].astype(float); yc=o['Cu mina alineado corregido'].astype(float)
cp=o['Cu planta limpio'].astype(float); cm=d['Cu mina'].where(d['Cu mina']>0)
hp=lambda x: x-x.rolling('24h',center=True,min_periods=60).mean()
base=(q>3000)&(o['cobertura']>=.9)&y.notna()&cp.notna()&(idx>='2024-09-15')
HB=hp(cp.where(base))
def r(x,m): A=hp(x.where(base)).where(m); return A.corr(HB.where(m))
PER={'train sep24–dic25':base&(idx<'2026-01-01'),'test ene–sep26':base&(idx>='2026-01-01'),
     'holdout mar–sep26':base&(idx>='2026-03-01')}
M={'datos':{'filas':len(o),'desde':str(idx.min()),'hasta':str(idx.max()),
            'ley_mina_desde':str(cm.first_valid_index()),
            'publicable_%':float((o['confianza']!='no publicable')[idx>='2024-09-15'].mean()*100),
            'cobertura>=0.9_%':float((o['cobertura']>=.9)[idx>='2024-09-15'].mean()*100)}}
M['cobre']={}
for k,m in PER.items():
    lags={L:r(cm.shift(L),m) for L in range(60,241,20)}; Lb=max(lags,key=lags.get)
    M['cobre'][k]={'horas':int(m.sum()//60),'r_desv_crudo':r(cm,m),'r_desv_lag_fijo':lags[Lb],'lag_fijo_min':Lb,
        'r_desv_modelo':r(y,m),'r_nivel':float(yc[m].corr(cp[m])),
        'RMSE_%Cu':float(np.sqrt(((yc-cp)[m]**2).mean())),'MAE_%Cu':float((yc-cp)[m].abs().mean()),
        'sesgo_%Cu':float((cp-yc)[m].mean())}
M['cobre_por_confianza']={str(c):{'r_desv':r(y,base&(o['confianza']==c)),'horas':int((base&(o['confianza']==c)).sum()//60)}
                          for c in o['confianza'].cat.categories if (base&(o['confianza']==c)).sum()>3000}
mes=idx.to_period('M'); M['cobre_mensual']={}
for p in sorted(set(mes[idx>='2024-09-01'])):
    m=base&(mes==p)
    if m.sum()>3000: M['cobre_mensual'][str(p)]=r(y,m)
te=base&(idx>='2026-01-01'); M['pronostico_cobre_test']={}
for H in (30,60,120):
    tgt=cp.rolling(10,min_periods=5).mean().shift(-H); pr=yc.shift(-H)+o[f'residuo +{H} min']
    mm=te&pr.notna()&tgt.notna()
    M['pronostico_cobre_test'][H]={'modelo':float(np.sqrt(((pr-tgt)[mm]**2).mean())),
        'persistencia':float(np.sqrt(((cp.rolling(5,min_periods=3).mean()-tgt)[mm]**2).mean()))}
res=o[['residencia p10 (min)','residencia p50 (min)','residencia p90 (min)']][base]
M['residencia_min']={k.split()[1]:float(v) for k,v in res.median().items()}
M['estado_crateres_%']={str(k):float(v*100) for k,v in o['estado crateres'][idx>='2024-09-15'].value_counts(normalize=True).items()}
M['alarma_balance_%']=float(o['alarma_balance'][idx>='2024-09-15'].mean()*100)
fc=json.load(open(os.path.join(dst,'finos_calibracion.json')))
M['finos_test']=fc['informe_test_2026']; M['finos_ganancias_pp']=fc['ganancias_pp']
json.dump(M,open(os.path.join(dst,'metricas_v31.json'),'w'),indent=1,default=float)
TEAL,ORA,GREY,LG,NAVY='#0F766E','#C2410C','#6B7280','#D1D5DB','#1E3A5F'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(16,19)); gs=fig.add_gridspec(4,2,hspace=.42,wspace=.18)
a=fig.add_subplot(gs[0,:]); ks=list(M['cobre_mensual']); vs=list(M['cobre_mensual'].values())
a.bar(range(len(ks)),vs,color=[ORA if v<.35 else TEAL for v in vs])
for x,v in enumerate(vs): a.text(x,v+.01,f'{v:.2f}',ha='center',fontsize=7)
a.axhline(M['cobre']['test ene–sep26']['r_desv_modelo'],color=NAVY,ls='--',lw=1)
a.text(len(ks)-.5,.74,'periodo de test',color=NAVY,ha='right',fontsize=8)
a.set_xticks(range(len(ks))); a.set_xticklabels([pd.Period(k).strftime('%b%y') for k in ks],rotation=0,fontsize=8)
a.axvspan(ks.index('2026-01')-.5,len(ks)-.5,color=LG,alpha=.35,zorder=0)
a.set_ylabel('r de desviaciones 24 h'); a.set_ylim(0,.8)
a.set_title('a) Cu alineado vs Cu planta, por mes · naranja: meses con ley de mina de baja frecuencia · gris: periodo de test',loc='left')
b=fig.add_subplot(gs[1,0]); pers=list(PER); xs=np.arange(len(pers))
series=[('ley cruda',[M['cobre'][p]['r_desv_crudo'] for p in pers],LG),
        ('mejor lag fijo',[M['cobre'][p]['r_desv_lag_fijo'] for p in pers],GREY),
        ('v3.1 transporte en masa',[M['cobre'][p]['r_desv_modelo'] for p in pers],TEAL)]
for j,(nm,v,c) in enumerate(series):
    b.bar(xs+(j-1)*.27,v,.27,color=c,label=nm)
    for x,vv in zip(xs,v): b.text(x+(j-1)*.27,vv+.01,f'{vv:.2f}',ha='center',fontsize=7.5)
b.set_xticks(xs); b.set_xticklabels([p.replace(' ','\n',1) for p in pers]); b.set_ylim(0,.75); b.legend(fontsize=8,frameon=False)
b.set_title('b) El transporte en masa supera al lag fijo en todos los periodos',loc='left'); b.set_ylabel('r de desviaciones 24 h')
c=fig.add_subplot(gs[1,1])
orden=['alta','media','baja (cráteres abiertos)','baja (señal plana)','no publicable']
cc=[k for k in orden if k in M['cobre_por_confianza']]
vv=[M['cobre_por_confianza'][k]['r_desv'] for k in cc]; hh=[M['cobre_por_confianza'][k]['horas'] for k in cc]
c.barh(range(len(cc)),vv,color=[TEAL,'#5EAAA0',ORA,'#F0A070',GREY][:len(cc)])
for i,(v,h) in enumerate(zip(vv,hh)): c.text(max(v,0)+.01,i,f'{v:.2f}  ·  {h:,} h'.replace(',','.'),va='center',fontsize=8)
c.set_yticks(range(len(cc))); c.set_yticklabels(cc); c.invert_yaxis(); c.set_xlim(0,.85)
c.set_title('c) La etiqueta de confianza separa los regímenes',loc='left'); c.set_xlabel('r de desviaciones 24 h')
dd=fig.add_subplot(gs[2,:]); w=slice('2026-06-08','2026-06-15')
dd.plot(cm[w].index,cm[w],color=GREY,lw=.6,alpha=.45,label='Cu mina crudo (chancado)')
dd.plot(yc[w].index,yc[w],color=TEAL,lw=1.8,label='Cu alineado v3.1 (corregido)')
dd.plot(cp[w].index,cp[w].rolling(10,center=True,min_periods=3).mean(),color=ORA,lw=1.1,label='Cu planta (limpio, MA 10 min)')
bad=(o['confianza'][w].astype(str).str.startswith('baja'))
dd.fill_between(bad.index,0,1,where=bad.values,transform=dd.get_xaxis_transform(),color=LG,alpha=.5,lw=0,label='confianza baja')
dd.set_ylabel('%Cu'); dd.legend(fontsize=8,ncol=4,frameon=False,loc='upper right'); dd.set_ylim(.3,1.1)
dd.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b\n%H:%M'))
dd.set_title('d) Ventana de validación a 1 min, junio 2026',loc='left')
e=fig.add_subplot(gs[3,0]); Hs=[30,60,120]
pm=[M['pronostico_cobre_test'][h]['modelo'] for h in Hs]; pp=[M['pronostico_cobre_test'][h]['persistencia'] for h in Hs]
e.plot(Hs,pp,'o--',color=GREY,lw=2,label='persistencia del analizador'); e.plot(Hs,pm,'o-',color=TEAL,lw=2.2,label='v3.1 (ley en tránsito + residuo)')
for h,a1,b1 in zip(Hs,pm,pp): e.text(h,a1-.0035,f'{a1:.3f}',ha='center',color=TEAL,fontsize=8); e.text(h,b1+.002,f'{b1:.3f}',ha='center',color=GREY,fontsize=8)
e.set_xticks(Hs); e.set_xlabel('horizonte (min)'); e.set_ylabel('RMSE %Cu (test 2026)'); e.legend(fontsize=8,frameon=False)
e.set_title('e) Pronóstico de Cu · cota superior (usa ley alineada futura)',loc='left')
f=fig.add_subplot(gs[3,1]); keys=['SAG1+60','SAG1+120','SAG2+60','SAG2+120']; xs=np.arange(4)
p0=[M['finos_test'][k]['persistencia'] for k in keys]; p1=[M['finos_test'][k]['gbm'] for k in keys]
f.bar(xs-.2,p0,.4,color=LG,label='persistencia de la cámara'); f.bar(xs+.2,p1,.4,color=TEAL,label='sensor de finos v3.1')
for x,a1,b1 in zip(xs,p0,p1): f.text(x+.2,b1+.03,f'{100*(b1/a1-1):+.0f}%',ha='center',fontsize=8,color=TEAL)
f.set_xticks(xs); f.set_xticklabels([k.replace('+',' +')+' min' for k in keys]); f.set_ylabel('RMSE del cambio de finos (pp)')
f.legend(fontsize=8,frameon=False); f.set_title('f) Sensor de finos, anclado a la cámara (test 2026)',loc='left')
fig.suptitle('Modelo de stockpile v3.1 · data a 1 min · Quellaveco',fontsize=14,fontweight='bold',x=.07,ha='left',y=.935)
fig.text(.07,.917,f"Ley de mina desde {pd.Timestamp(M['datos']['ley_mina_desde']):%d-%b-%Y} · train sep-24→dic-25 · test ene→sep-26 · "
         f"residencia p10/p50/p90 = {M['residencia_min']['p10']:.0f}/{M['residencia_min']['p50']:.0f}/{M['residencia_min']['p90']:.0f} min",fontsize=9,color=GREY)
fig.savefig(os.path.join(dst,'validacion_v31_1min.png'),dpi=130,bbox_inches='tight')
print(json.dumps({k:M[k] for k in ('datos','cobre','cobre_por_confianza','pronostico_cobre_test','residencia_min','alarma_balance_%','finos_test')},indent=1,default=float))