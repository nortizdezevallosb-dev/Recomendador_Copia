import os, yaml
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def cargar_config(ruta=None):
    ruta = ruta or os.path.join(RAIZ, "config.yaml")
    with open(ruta, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c["_raiz"] = RAIZ
    c["_salida"] = os.path.join(RAIZ, c.get("salida", "salida"))
    os.makedirs(c["_salida"], exist_ok=True)
    return c