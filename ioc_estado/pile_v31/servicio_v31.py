import os, sys, time, json, signal, logging, fcntl, traceback, yaml, pandas as pd
AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,AQUI); os.chdir(AQUI)
import operacion
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)-7s %(name)s  %(message)s')
log=logging.getLogger('pile.servicio')
_parar=False
def _senal(*_):
    global _parar; _parar=True
signal.signal(signal.SIGTERM,_senal); signal.signal(signal.SIGINT,_senal)
def latido(cfg, estado):
    ruta=os.path.join(cfg['rutas']['salida'],'latido.json'); os.makedirs(cfg['rutas']['salida'],exist_ok=True)
    tmp=f'{ruta}.tmp'; json.dump(estado,open(tmp,'w'),indent=1,ensure_ascii=False); os.replace(tmp,ruta)
def proximo_disparo(ahora, segundo):
    t=ahora.floor('min')+pd.Timedelta(seconds=segundo)
    return t if t>ahora else t+pd.Timedelta(minutes=1)
def correr(cfg_ruta='config.yaml', ciclos=None, fuente=None, reloj=None, dormir=time.sleep):
    cfg=yaml.safe_load(open(cfg_ruta,encoding='utf-8')); srv=cfg['servicio']
    tz=srv.get('zona_horaria','America/Lima'); seg=int(srv.get('segundo_de_disparo',15))
    publicar=srv.get('publicar',True)
    reloj=reloj or (lambda: pd.Timestamp.now(tz=tz).tz_localize(None))
    os.makedirs(os.path.dirname(cfg['rutas']['bloqueo']),exist_ok=True)
    lock=open(cfg['rutas']['bloqueo'].replace('.lock','_servicio.lock'),'w')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        log.error('ya hay un servicio corriendo'); return 1
    if fuente is None:
        from fuente_seeq import FuenteSeeq; fuente=FuenteSeeq(cfg)
    estado={'pid':os.getpid(),'inicio':str(reloj()),'ciclos':0,'errores_seguidos':0,'ultimo_ok':None,'ultimo_error':None}
    n=0
    while not _parar and (ciclos is None or n<ciclos):
        t=proximo_disparo(reloj(),seg)
        espera=(t-reloj()).total_seconds()
        if espera>0: dormir(espera)
        fin=t.floor('min')
        ciclo_lock=open(cfg['rutas']['bloqueo'],'w')
        try:
            fcntl.flock(ciclo_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            r=operacion.una_vez(cfg,fuente,fin,publicar=publicar)
            estado.update(ciclos=estado['ciclos']+1,errores_seguidos=0,ultimo_ok=r,latido=str(reloj()))
        except BlockingIOError:
            log.warning('%s: otro ciclo en curso, se salta',fin)
        except Exception as e:
            estado['errores_seguidos']+=1
            estado['ultimo_error']={'ts':str(fin),'error':repr(e)}; estado['latido']=str(reloj())
            log.error('ciclo %s falló: %s\n%s',fin,e,traceback.format_exc())
            if estado['errores_seguidos']>=5:
                c=cfg['rutas']['cache']
                if os.path.exists(c): os.remove(c); log.warning('5 errores seguidos: caché borrada')
                fuente._items=None
        finally:
            fcntl.flock(ciclo_lock,fcntl.LOCK_UN); ciclo_lock.close()
        latido(cfg,estado); n+=1
    log.info('servicio detenido'); return 0
if __name__=='__main__':
    sys.exit(correr())