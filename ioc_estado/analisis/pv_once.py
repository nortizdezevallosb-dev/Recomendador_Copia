import sys
sys.path[:0]=["/home/datalab/.ioc_estado/pebbles_rt","/home/datalab/.ioc_estado/app"]
from sesion import Sesion; Sesion("/home/datalab/.ioc_estado/.tok_pv.json").asegurar()
import servicio_pebbles as spb, nucleo, peb_variables as pv, os
from pathlib import Path
pv.guardar(spb, nucleo, spb._fuente(), Path("/home/datalab/.ioc_estado/estado_molino/estado/peb_variables.json"))
os.remove("/home/datalab/.ioc_estado/.tok_pv.json")
print("ok")