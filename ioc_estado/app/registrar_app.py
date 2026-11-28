from __future__ import annotations
import os
import shutil
from pathlib import Path
ORIGEN = Path(__file__).resolve().with_name("jupyter_server_config.py")
DESTINOS = [Path("/home/datalab/.jupyter/jupyter_server_config.py"), Path("/home/datalab/.local/etc/jupyter/jupyter_server_config.py")]
MARCA = "ioc_estado"
def registrar() -> list[str]:
    bloque, hechos = ORIGEN.read_text(encoding="utf-8"), []
    for d in DESTINOS:
        d.parent.mkdir(parents=True, exist_ok=True)
        actual = d.read_text(encoding="utf-8") if d.exists() else ""
        if MARCA in actual:
            continue
        if actual.strip():
            shutil.copy(d, str(d) + ".respaldo")
            d.write_text(actual.rstrip() + "\n\n# --- IOC Estado Molino ---\n" + bloque, encoding="utf-8")
        else:
            d.write_text(bloque, encoding="utf-8")
        hechos.append(str(d))
    return hechos
def url() -> str:
    s = os.environ.get("SEEQ_SERVER_URL", "https://angloamerican.seeq.tech").rstrip("/")
    return f"{s}/data-lab/{os.environ.get('SEEQ_PROJECT_UUID', '<PROYECTO>')}/ioc_estado/"