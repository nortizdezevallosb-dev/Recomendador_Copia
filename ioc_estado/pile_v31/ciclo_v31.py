import argparse, logging, os, sys, fcntl, yaml, pandas as pd
AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,AQUI); os.chdir(AQUI)
import operacion
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)-7s %(name)s  %(message)s')
log=logging.getLogger('pile')
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--config',default='config.yaml')
    a.add_argument('--fuente',choices=['seeq','parquet'],default='seeq')
    a.add_argument('--datos',default='datos'); a.add_argument('--ts',default=None)
    a.add_argument('--sin-publicar',action='store_true'); a.add_argument('--sin-finos',action='store_true')
    o=a.parse_args(); cfg=yaml.safe_load(open(o.config,encoding='utf-8'))
    os.makedirs(os.path.dirname(cfg['rutas']['bloqueo']),exist_ok=True)
    lock=open(cfg['rutas']['bloqueo'],'w')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        log.warning('otro ciclo está corriendo (servicio o notebook): no se ejecuta'); return 0
    tz=cfg['servicio'].get('zona_horaria','America/Lima')
    fin=pd.Timestamp(o.ts) if o.ts else pd.Timestamp.now(tz=tz).tz_localize(None).floor('min')
    if o.fuente=='parquet':
        from fuente_parquet import FuenteParquet; f=FuenteParquet(o.datos)
    else:
        from fuente_seeq import FuenteSeeq; f=FuenteSeeq(cfg)
    operacion.una_vez(cfg,f,fin,parquet=o.fuente=='parquet',publicar=not o.sin_publicar,con_finos=not o.sin_finos)
    return 0
if __name__=='__main__': sys.exit(main())