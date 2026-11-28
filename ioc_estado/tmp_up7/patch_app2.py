import shutil
P='/home/datalab/.ioc_estado/app/app.py'
shutil.copy(P,'/home/datalab/.ioc_estado/.respaldo/app.py.antes_reentreno_peso_2026-10-23')
h=open(P).read()
a='''        J["apc"] = apc.leer(spy, ahora)
'''
b='''        J["apc"] = apc.leer(spy, ahora)
        _reentreno_semanal(apc, ahora)
'''
assert h.count(a)==1; h=h.replace(a,b)
a2='''def ciclo(sv, ses):'''
b2='''_REENT = {"corriendo": False, "ultimo": None}


def _reentreno_semanal(apc, ahora, dias_min=7):
    """Reentreno del modelo de peso y de la curva pebbles–hopper del APC, dentro de DataLab, cada 7 días
    (domingo o lunes de madrugada si toca; en hilo aparte para no frenar el ciclo de 5 min)."""
    import os, time as _t
    f = f"{apc.DIR_MOD}/peso_apc.joblib"
    edad = (_t.time() - os.path.getmtime(f)) / 86400 if os.path.exists(f) else 99
    if _REENT["corriendo"] or edad < dias_min or not (0 <= ahora.hour < 5):
        return

    def job():
        _REENT["corriendo"] = True
        try:
            from seeq import spy
            r = apc.reentrenar(spy, ahora)
            _REENT["ultimo"] = {"ts": str(ahora), **{k: v for k, v in r.items() if k != "curva_pebbles"}}
            (DIR / "reentreno_apc.json").write_text(json.dumps({"ts": str(ahora), **r}, ensure_ascii=False, default=str))
            log.info("reentreno APC: %s", _REENT["ultimo"])
        except Exception:
            log.exception("reentreno APC")
            _REENT["ultimo"] = {"ts": str(ahora), "error": True}
        finally:
            _REENT["corriendo"] = False
    threading.Thread(target=job, daemon=True, name="reentreno_apc").start()


def ciclo(sv, ses):'''
assert h.count(a2)==1; h=h.replace(a2,b2)
open(P,'w').write(h); print('app2 ok')
P2='/home/datalab/.ioc_estado/app/static/estado_modelos.html'
shutil.copy(P2,'/home/datalab/.ioc_estado/.respaldo/estado_modelos.html.antes_curva_hopper_2026-10-23')
h=open(P2).read()
for a,b in [('(≤80: 1,270 · 80–85: 1,120 · >85: 1,000)','(el APC lo baja con el hopper: 1,270 hasta 80 % · ~1,060 a 83 % · 1,000 desde 86 %)'),
            ('(prueba 20–23 oct)','(prueba sobre las últimas semanas; se reentrena cada 7 días con 180 d)')]:
    assert h.count(a)==1,(a,h.count(a)); h=h.replace(a,b)
open(P2,'w').write(h); print('html ok')