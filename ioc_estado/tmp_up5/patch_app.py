import shutil
P='/home/datalab/.ioc_estado/app/app.py'
shutil.copy(P,'/home/datalab/.ioc_estado/.respaldo/app.py.antes_capa_apc_2026-10-23')
h=open(P).read()
a='''    J = api_estado.construir(A)
    J["servicio"] = r
'''
assert h.count(a)==1
h=h.replace(a,'''    J = api_estado.construir(A)
    J["servicio"] = r
    try:                                                    # capa APC: límites, peso, pebbles por línea, optimizador
        import apc
        J["apc"] = apc.leer(spy, ahora)
    except Exception as e:
        log.warning("apc: %s", e)
        J["apc"] = {"error": f"{type(e).__name__}: {e}"[:200]}
''')
open(P,'w').write(h); print('app ok')