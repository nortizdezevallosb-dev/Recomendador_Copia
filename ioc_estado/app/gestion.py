import importlib as _il
_m=_il.import_module('_maze._core.m.zccd99ea')
def __getattr__(_n): return getattr(_m,_n)
try:
 globals().update({_k:getattr(_m,_k) for _k in (getattr(_m,'__all__',None) or [__k for __k in dir(_m) if not __k.startswith('_')])})
except Exception: pass