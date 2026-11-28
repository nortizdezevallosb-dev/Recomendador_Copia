import os, re, logging, pandas as pd, yaml
log=logging.getLogger('pile.fuente')
class FuenteSeeq:
    def __init__(self, cfg, spy=None):
        if spy is None:
            from seeq import spy
        self.spy=spy; self.cfg=cfg
        self.tags=cfg['tags']; self.prio=cfg.get('fuente',{}).get('datasources',[])
        self.invertir=bool(cfg.get('fuente',{}).get('runstop_invertido',False))
        self.tz=cfg.get('servicio',{}).get('zona_horaria','America/Lima')
        self._items=None
    def _buscar(self):
        filas=[]
        for alias,tag in self.tags.items():
            crit=tag if isinstance(tag,dict) else {'Name':'/^'+re.escape(tag)+'$/'}
            r=self.spy.search({**crit,'Type':'Signal'},all_properties=False,quiet=True)
            if not len(r): raise KeyError(f'tag no encontrado: {alias} -> {tag}')
            if len(r)>1 and 'Datasource Name' in r.columns and self.prio:
                orden={ds:i for i,ds in enumerate(self.prio)}
                r=r.assign(_o=r['Datasource Name'].map(orden).fillna(99)).sort_values('_o')
            fila=r.iloc[[0]].copy(); fila['alias']=alias; filas.append(fila)
            if len(r)>1: log.warning('%s: %d coincidencias, se usa %s',alias,len(r),fila.get('Datasource Name',pd.Series(['?'])).iloc[0])
        self._items=pd.concat(filas,ignore_index=True)[['ID','Name','Type','alias']]
    def _pull(self, ini, fin, malla):
        if self._items is None: self._buscar()
        df=self.spy.pull(self._items,start=ini,end=fin,grid=malla,header='ID',quiet=True,tz_convert=self.tz)
        df=df.rename(columns=dict(zip(self._items['ID'],self._items['alias'])))
        if getattr(df.index,'tz',None) is not None: df.index=df.index.tz_localize(None)
        df=df.apply(pd.to_numeric,errors='coerce')
        if self.invertir:
            for c in [c for c in df.columns if c.startswith('RunStop')]: df[c]=1-df[c]
        return df
    def leer(self, fin, horas, malla='1min', cache=None, relectura_h=6):
        ini=fin-pd.Timedelta(hours=horas)
        if cache is None or malla!='1min':
            return self._pull(ini,fin,malla)
        viejo=None
        if os.path.exists(cache):
            try:
                viejo=pd.read_parquet(cache)
                if list(viejo.columns)!=list(self.tags) or viejo.index.max()<fin-pd.Timedelta(hours=relectura_h):
                    viejo=None
            except Exception as e:
                log.warning('caché ilegible (%s): se relee todo',e); viejo=None
        if viejo is None:
            log.info('lectura completa %s → %s',ini,fin); d=self._pull(ini,fin,malla)
        else:
            nuevo=self._pull(fin-pd.Timedelta(hours=relectura_h),fin,malla)
            d=pd.concat([viejo[viejo.index<nuevo.index.min()],nuevo])
        d=d[~d.index.duplicated(keep='last')].sort_index().loc[ini:fin]
        d=d.reindex(columns=list(self.tags))
        os.makedirs(os.path.dirname(cache),exist_ok=True)
        tmp=cache+f'.{os.getpid()}.tmp'; d.to_parquet(tmp); os.replace(tmp,cache)
        return d
def desde_config(ruta='config.yaml', spy=None):
    return FuenteSeeq(yaml.safe_load(open(ruta,encoding='utf-8')),spy=spy)