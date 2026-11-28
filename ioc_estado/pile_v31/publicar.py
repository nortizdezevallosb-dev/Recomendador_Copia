import pandas as pd, logging
log=logging.getLogger('pile.publicar')
BASE={
 'ETA p50 (min)':'ETA_P50','ETA p10 (min)':'ETA_P10','ETA p90 (min)':'ETA_P90',
 'cobertura':'COBERTURA','deficit (t)':'DEFICIT_T','estado crateres':'ESTADO_CRATERES',
 'confianza':'CONFIANZA','publicable':'PUBLICABLE','alarma balance':'ALARMA_BALANCE',
 't por punto de radar':'T_POR_PUNTO','Cu alineado corregido':'CU_ALINEADO_CORR',
 'Cu planta pronostico +30 min':'CU_PLANTA_P30','Cu planta pronostico +60 min':'CU_PLANTA_P60',
 'Cu planta pronostico +120 min':'CU_PLANTA_P120',
 'fraccion en pila +30 min':'FRAC_EN_PILA_P30','fraccion en pila +60 min':'FRAC_EN_PILA_P60','fraccion en pila +120 min':'FRAC_EN_PILA_P120',
 'SAG1 finos +60 min':'FINOS_SAG1_P60','SAG1 finos +120 min':'FINOS_SAG1_P120',
 'SAG2 finos +60 min':'FINOS_SAG2_P60','SAG2 finos +120 min':'FINOS_SAG2_P120',
 'salud':'SALUD','latencia ley (min)':'LATENCIA_LEY_MIN',
 'residencia media (min)':'RESIDENCIA_MEDIA_MIN',
 'edad salida p10 (min)':'EDAD_SALIDA_P10','edad salida p50 (min)':'EDAD_SALIDA_P50','edad salida p90 (min)':'EDAD_SALIDA_P90',
 'edad salida SAG1 p50 (min)':'EDAD_SALIDA_SAG1_P50','edad salida SAG2 p50 (min)':'EDAD_SALIDA_SAG2_P50',
}
def sufijo(col):
    if col in BASE: return BASE[col]
    v=col.split(' ')[0].upper()
    for fin,s in ((' alineado','_ALINEADO'),(' +30 min','_P30'),(' +60 min','_P60'),(' +120 min','_P120')):
        if col.endswith(fin): return v+s
    return None
def tabla_publicacion(out, cfg, minutos):
    srv=cfg.get('servicio',{})
    prod=srv.get('modo','shadow')=='produccion'
    pref=srv.get('prefijo','IOC.PILE') if prod else srv.get('prefijo_shadow','IOC.PILE31')
    x=out.iloc[-minutos:]
    cols={}
    for c in x.columns:
        s=sufijo(c)
        if s: cols[f'{pref}.{s}']=x[c]
    if prod:
        for nombre,c in (cfg.get('compatibilidad') or {}).items():
            if c in x.columns: cols[f'{pref}.{nombre}']=x[c]
    t=pd.DataFrame(cols).astype(float)
    return t
def publicar(out, cfg, minutos=5, workbook=None, datasource='IOC Stockpile v3.1'):
    from seeq import spy
    t=tabla_publicacion(out,cfg,minutos)
    t.index=t.index.tz_localize(cfg.get('servicio',{}).get('zona_horaria','America/Lima'))
    vacias=[c for c in t.columns if t[c].isna().all()]
    if vacias:
        log.info('sin datos en esta ventana, no se publican aún: %s',', '.join(v.rsplit('.',1)[-1] for v in vacias))
        t=t.drop(columns=vacias)
    spy.push(data=t,workbook=workbook,datasource=datasource,quiet=True)
    log.info('publicadas %d señales × %d min con prefijo %s',t.shape[1],len(t),t.columns[0].rsplit('.',1)[0])
    return list(t.columns)