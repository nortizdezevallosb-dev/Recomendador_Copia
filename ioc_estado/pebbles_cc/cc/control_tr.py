import json, os, signal, subprocess, time
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PID = os.path.join(RAIZ, "salida", "tiempo_real.pid")
LOG = os.path.join(RAIZ, "salida", "tiempo_real.log")
def refrescar_token():
    from seeq import spy
    p = os.path.expanduser("~/.ccp_token"); open(p, "w").write(spy.session.client.auth_token); os.chmod(p, 0o600)
    return "token actualizado"
def _vivo():
    try:
        pid = int(open(PID).read()); os.kill(pid, 0); return pid
    except Exception:
        return None
def iniciar():
    refrescar_token()
    pid = _vivo()
    if pid:
        return f"ya está corriendo (pid {pid})"
    p = subprocess.Popen(f"cd {RAIZ} && exec python -u -m cc.tiempo_real >> {LOG} 2>&1", shell=True, start_new_session=True)
    open(PID, "w").write(str(p.pid)); time.sleep(2)
    return f"iniciado (pid {p.pid}); log en salida/tiempo_real.log"
def detener():
    pid = _vivo()
    if not pid:
        return "no estaba corriendo"
    os.killpg(os.getpgid(pid), signal.SIGTERM); os.remove(PID)
    return f"detenido (pid {pid})"
def estado():
    e = {}
    try:
        e = json.load(open(os.path.join(RAIZ, "salida", "tiempo_real.json")))
    except Exception:
        pass
    e["proceso"] = "corriendo" if _vivo() else "detenido"
    return e