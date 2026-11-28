import os, time, json, logging, pandas as pd
from pile_v31 import ciclo
log=logging.getLogger('pile')
def _escribir_atomico(ruta, contenido_fn):
    tmp=f'{ruta}.{os.getpid()}.tmp'; contenido_fn(tmp); os.replace(tmp,ruta)
def leer_balance(f, fin, cfg, parquet):
    ruta=cfg['rutas']['balance']; cada=cfg['servicio'].get('balance_cada_min',60)
    if not parquet and os.path.exists(ruta) and time.time()-os.path.getmtime(ruta)<cada*60:
        return pd.read_parquet(ruta)
    b=f.leer(fin,24*7) if parquet else f.leer(fin,24*7,malla='10min')
    if not parquet:
        os.makedirs(os.path.dirname(ruta),exist_ok=True); _escribir_atomico(ruta,b.to_parquet)
    return b
def una_vez(cfg, f, fin, parquet=False, publicar=True, con_finos=True):
    T=time.time(); srv=cfg['servicio']
    if parquet: d=f.leer(fin,srv['ventana_h'])
    else: d=f.leer(fin,srv['ventana_h'],cache=cfg['rutas']['cache'],relectura_h=srv.get('relectura_h',6))
    t_lect=time.time()-T
    filas=len(d.dropna(how='all'))
    if filas<srv['ventana_h']*60*0.8: log.warning('ventana incompleta: %d filas con datos',filas)
    out=ciclo.calcular(d,d_balance=leer_balance(f,fin,cfg,parquet),con_finos=con_finos,guardas=cfg.get('guardas'))
    sal=cfg['rutas']['salida']; os.makedirs(sal,exist_ok=True)
    _escribir_atomico(os.path.join(sal,'ultimas_3h.parquet'),out.iloc[-180:].to_parquet)
    u=ciclo.ultima(out)
    _escribir_atomico(os.path.join(sal,'ahora.json'),lambda t: json.dump({'ts':str(out.index[-1]),**u},open(t,'w'),indent=1,ensure_ascii=False))
    publicadas=[]
    if publicar and not parquet:
        from publicar import publicar as pub
        publicadas=pub(out,cfg,minutos=srv.get('publicar_min',5))
    dur=time.time()-T
    log.info('ts=%s  Cu=%.3f  Cu+60=%.3f  ETA p50=%.0f  edad salida p50=%.0f min  cob=%.2f  salud=%s  latencia=%s min  señales=%d  (lectura %.1f s, total %.1f s)',
             out.index[-1],u.get('Cu alineado') or float('nan'),u.get('Cu +60 min') or float('nan'),
             u.get('ETA p50 (min)') or float('nan'),u.get('edad salida p50 (min)') or float('nan'),
             u.get('cobertura') or 0,u.get('salud'),u.get('latencia ley (min)'),len(publicadas),t_lect,dur)
    return {'ts':str(out.index[-1]),'duracion_s':round(dur,2),'lectura_s':round(t_lect,2),'senales':len(publicadas),'salud':u.get('salud')}