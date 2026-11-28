from __future__ import annotations
import pandas as pd
from flask import Blueprint, jsonify, request
from ..config import cargar
from ..features import construir
from ..model import ModeloCE
from ..pipeline.puntear import artefactos_actuales
def crear_blueprint(fuente, cfg=None, dir_artefactos=None) -> Blueprint:
    cfg = cfg or cargar()
    art = dir_artefactos or artefactos_actuales()
    fisico = {L: ModeloCE.cargar(art, L, "monitoreo", con_ml=False) for L in cfg.lineas}
    hibrido = {L: ModeloCE.cargar(art, L, "monitoreo", con_ml=bool(cfg["ml"]["usar"].get(L, True)))
               for L in cfg.lineas}
    bp = Blueprint("ce_sag", __name__)
    wi = cfg["whatif"]
    def _datos(L, desde, hasta):
        t0 = max(t for _, t in cfg.relineos(L) if t <= hasta)
        base = fuente.leer(min(t0, desde - pd.Timedelta(hours=30)), hasta)
        d = construir(base, cfg, L)
        return d[d.ok]
    @bp.get("/estado")
    def estado():
        h = pd.Timestamp.now().floor("min")
        pref = cfg["scoring"]["prefijo_senal"]
        cols = [f"{pref}{L}_{c}" for L in cfg.lineas
                for c in ("CE_obs", "CE_esperado", "p5", "p95", "desviacion_pct", "razon")]
        v = fuente.leer(h - pd.Timedelta(minutes=10), h, cols).ffill().iloc[-1]
        return jsonify({k: (None if pd.isna(x) else float(x)) for k, x in v.items()})
    @bp.post("/whatif")
    def whatif():
        j = request.get_json(force=True)
        L = int(j["linea"]); horas = int(j.get("horas", 24))
        hasta = pd.Timestamp.now().floor("min")
        d = _datos(L, hasta - pd.Timedelta(hours=horas), hasta).loc[hasta - pd.Timedelta(hours=horas):]
        r = fisico[L].whatif(d, j["cambios"], estricto=j.get("estricto", True),
                             estab_max=wi["estabilidad_max_pct"], fuera_max=wi["fuera_rango_max_pct"])
        r["base"] = {"desde": str(d.index.min()), "hasta": str(d.index.max()), "minutos": int(len(d))}
        return jsonify(r)
    @bp.get("/diagnostico")
    def diagnostico():
        L = int(request.args["linea"])
        a0, a1, b0, b1 = (pd.Timestamp(request.args[k]) for k in ("a0", "a1", "b0", "b1"))
        d = _datos(L, a0, b1)
        t = fisico[L].diagnostico(d, slice(a0, a1), slice(b0, b1))
        return jsonify(t["aporte_pct"].to_dict())
    @bp.get("/excursiones")
    def excursiones():
        L = int(request.args["linea"]); horas = int(request.args.get("horas", 48))
        minimo = int(request.args.get("minimo", 15))
        hasta = pd.Timestamp.now().floor("min")
        d = _datos(L, hasta - pd.Timedelta(hours=horas), hasta)
        ex = hibrido[L].excursiones(d, minimo)
        if len(ex):
            ex = ex[ex.inicio >= hasta - pd.Timedelta(hours=horas)].astype({"inicio": str, "fin": str})
        return jsonify(ex.to_dict("records"))
    return bp