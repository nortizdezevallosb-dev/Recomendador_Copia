try:
    _previos = dict(c.ServerProxy.servers)
except Exception:
    _previos = {}
_previos["ioc_estado"] = {
    "command": ["python", "/home/datalab/.ioc_estado/app/app.py", "--puerto", "{port}"],
    "timeout": 180,
    "absolute_url": False,
    "launcher_entry": {"title": "IOC Estado Molino"},
}
c.ServerProxy.servers = _previos