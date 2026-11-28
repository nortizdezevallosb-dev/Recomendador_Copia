from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/sesion.py'
import json
import logging
from pathlib import Path
log = logging.getLogger("consola.sesion")
class Sesion:
    def __init__(self, ruta_token):
        self.ruta = Path(ruta_token)
        self._mtime = None
        self.ultimo_error = None
    def edad_min(self):
        import time
        return None if not self.ruta.exists() else round((time.time() - self.ruta.stat().st_mtime) / 60, 1)
    def asegurar(self):
        if not self.ruta.exists():
            return False
        m = self.ruta.stat().st_mtime
        if m == self._mtime:
            return True
        try:
            from seeq import spy
            t = json.load(open(self.ruta))
            spy.login(url=t["url"], auth_token=t["auth_token"], quiet=True)
            self._mtime, self.ultimo_error = m, None
            log.info("sesión de Seeq renovada (token %s)", t.get("refreshed_at"))
            return True
        except Exception as e:
            self.ultimo_error = str(e)[:300]
            log.error("no se pudo renovar la sesión: %s", e)
            return False
def cosechar(ruta_token):
    import datetime
    import os
    from seeq import spy
    tok = {"url": spy.client.host.replace("/api", ""), "auth_token": spy.client.auth_token,
           "refreshed_at": datetime.datetime.now().isoformat(timespec="seconds")}
    ruta = Path(ruta_token)
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text(json.dumps(tok))
    os.chmod(tmp, 0o600)
    os.replace(tmp, ruta)
    return tok["refreshed_at"]