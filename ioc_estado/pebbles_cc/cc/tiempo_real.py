import json, os, sys, time, traceback
import pandas as pd
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ); os.chdir(RAIZ)
PERIODO_S = 60
PIPELINE_CADA_MIN = 60
def login():
    from seeq import spy
    tok = open(os.path.expanduser("~/.ccp_token")).read().strip()
    spy.login(url=os.environ.get("SEEQ_PRIVATE_URL", "http://seeq-server"), auth_token=tok, quiet=True)
def escribir_estado(out, **kw):
    kw["ts"] = str(pd.Timestamp.now(tz="America/Lima"))[:19]; kw["pid"] = os.getpid()
    tmp = os.path.join(out, ".tr.tmp"); json.dump(kw, open(tmp, "w"), ensure_ascii=False, default=str); os.replace(tmp, os.path.join(out, "tiempo_real.json"))
def main():
    from cc import cargar_config, css_linea as cl, plomadas, datos
    from cc import interfaz2 as interfaz
    login(); cfg = cargar_config(); out = cfg["_salida"]
    print(time.strftime("%H:%M:%S"), "inicio", flush=True)
    df = datos.extraer(cfg); TL = cl.extraer(cfg, dias=3)
    t_pipe = time.time() - PIPELINE_CADA_MIN * 60 + 120
    errores = 0
    while True:
        t0 = time.time()
        try:
            ahora = pd.Timestamp.now(tz=cfg["zona_horaria"]).floor("min")
            nuevo = cl.extraer(cfg, inicio=ahora - pd.Timedelta("15min"), fin=ahora)
            if len(nuevo):
                TL = nuevo.combine_first(TL); TL.update(nuevo)
            TL = TL.loc[ahora - pd.Timedelta(days=3):].sort_index()
            TL = cl.completar(TL)
            if time.time() - t_pipe > PIPELINE_CADA_MIN * 60:
                import run_pipeline
                run_pipeline.main(); df = datos.extraer(cfg); t_pipe = time.time()
            SET = cl.seteos(cfg, TL)
            PA = cl.alinear(plomadas.todas(cfg), cl.contador_historico(cfg, TL), seteos_por_cr=SET)
            SPH = cl.sp_hidroset(cfg, TL); CE = cl.css_equipo(cfg, TL, SET, SPH)
            PA = cl.plomadas_equipo(PA, CE, TL, cfg, hist=df)
            CB, DS, POS = cl.cambios_forro(df, cl.contador_historico(cfg, TL), cfg, TL)
            EST = [cl.estado(PA, TL, cfg, cr, CB, POS, DS, SET, CE, SPH) for cr in (1, 2)]
            tmp = os.path.join(out, ".ce.tmp")
            json.dump(EST, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str); os.replace(tmp, os.path.join(out, "css_estado.json"))
            interfaz.generar(cfg, TL, df)
            errores = 0
            escribir_estado(out, ok=True, ultimo_dato=str(TL.index.max()), duracion_s=round(time.time() - t0, 1))
            print(time.strftime("%H:%M:%S"), "ok", round(time.time() - t0, 1), "s", flush=True)
        except Exception as ex:
            errores += 1
            print(time.strftime("%H:%M:%S"), "error", type(ex).__name__, ex, flush=True); traceback.print_exc()
            escribir_estado(out, ok=False, error=type(ex).__name__ + ": " + str(ex), errores=errores)
            if errores in (2, 5, 10, 20):
                try:
                    login()
                except Exception:
                    pass
        resto = PERIODO_S - (time.time() % PERIODO_S)
        time.sleep(resto + 20 if resto + 20 < PERIODO_S + 5 else resto + 20 - PERIODO_S)
if __name__ == "__main__":
    main()