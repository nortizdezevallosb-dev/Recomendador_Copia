import json, os, sys, time
import numpy as np
import pandas as pd
from cc import cargar_config, datos, eventos, plomadas, setting, sensibilidad, hopper, circuito, graficos, paridad_css, camara, energia, taza, css_linea
def main(forzar=False):
    t0 = time.time(); cfg = cargar_config(); out = cfg["_salida"]
    print("1/7 extracción Seeq ...", flush=True)
    df = datos.extraer(cfg, forzar=forzar)
    print(f"    {len(df):,} filas {df.index.min()} → {df.index.max()}  ({time.time()-t0:.0f}s)", flush=True)
    print("2/7 eventos de parada/arranque ...", flush=True)
    E = eventos.detectar(df, cfg); R = eventos.resumen(E, cfg); perfil = eventos.perfil_transito(df, E, cfg)
    print(f"    r total {R['total']['r']:.3f} IC90 {np.round(R['total']['ic90'], 3)}  n={R['total']['n']}", flush=True)
    print("3/7 curva de producto MP1250 (cámara del retorno) ...", flush=True)
    P = plomadas.todas(cfg); Kc, RCc = None, None
    try:
        Kc = camara.por_plomada(df, camara.extraer(cfg), P, cfg); RCc = camara.resumen(Kc)
        if cfg["setting"].get("f13", "camara") == "camara" and RCc["n"] >= 50:
            RCc["f13_usada"] = setting.calibrar_f13(**camara.parametros_f13(Kc, RCc))
            for cr in (1, 2):
                pc = camara.parametros_f13(Kc, RCc, cr)
                if pc:
                    RCc[f"f13_CR00{cr}"] = setting.calibrar_f13(**pc, cr=cr)
        print(f"    P80/CSS {RCc['P80_sobre_CSS']:.2f}, m {RCc['m_schuhmann']:.2f}, df13/dCSS {RCc['df13_dCSS_camara']['valor']:+.3f}/mm "
              f"(literatura {RCc['df13_dCSS_modelo']:+.3f}), n={RCc['n']}", flush=True)
    except Exception as ex:
        print(f"    cámara no disponible ({type(ex).__name__}): se usa f13 de literatura", flush=True)
    F = dict(setting.F13); print(f"    f13 en uso ({F['origen']}): P80 = {F['P80_16']:.1f} + {F['b']:.2f}·(CSS−16), m {F['m']:.2f}", flush=True)
    for cr, p in setting.F13_CR.items():
        print(f"      CR00{cr}: P80 = {p['P80_16']:.1f} + {p['b']:.2f}·(CSS−16), m {p['m']:.2f}", flush=True)
    print("4/7 setting: r = k·f13(CSS) ...", flush=True)
    E, P = setting.asignar(E, cfg); S, V = setting.ajustar(E, cfg)
    print(f"    k total {S['k_total']['k']:.3f} · SAG1 {S['k_SAG1']['k']:.3f} · SAG2 {S['k_SAG2']['k']:.3f} · "
          f"pendiente medida {S['pendiente_medida_por_mm']['valor']:+.4f}/mm vs modelo {S['pendiente_fisica_por_mm_a_16']:+.4f}/mm", flush=True)
    try:
        from cc import escalones
        Es, _ = setting.asignar(escalones.detectar(df, cfg), cfg); RS = escalones.calibrar(Es, cfg, df)
        S = escalones.aplicar(S, RS); Es.to_csv(os.path.join(out, "escalones.csv"), index=False)
        for L_, d_ in RS["lineas"].items():
            print(f"    escalones {L_} desde {d_['desde']}: n {d_['n']} · k {d_['k']:.3f} · {d_['estado']}", flush=True)
    except Exception as ex:
        RS = {"error": f"{type(ex).__name__}: {ex}"}; print(f"    escalones no disponibles ({RS['error']})", flush=True)
    print("5/7 sensibilidad Axb / granulometría ...", flush=True)
    T, _ = sensibilidad.evaluar(df, E, cfg)
    print("6/7 potencia/capacidad MP1250, hopper y circuito ...", flush=True)
    H, X = hopper.balance(df, cfg)
    Xc, cal = paridad_css.tabla(df, P, cfg); Rc = paridad_css.resumen(Xc, cal, cfg)
    axb = sensibilidad.axb_serie(df, cfg)
    try:
        cams = camara.extraer_alimentacion(cfg)
    except Exception:
        cams = None
    Hn = energia.horas(df, P, cfg, cams, axb); RE, DE = energia.ajustar_por_chancadora(Hn, cfg["setting"]["P0_kw"])
    cfg["circuito"]["E16_kwh_t"], cfg["circuito"]["n_ecs"] = RE["E16"], RE["n"]
    par = circuito.resolver_parametros(df, cfg, cal)
    s1 = float((df.r1 / df.ret_T).where(df.ret_T > 500).median())
    C = circuito.Circuito(cfg, S["k_SAG1"]["k"], S["k_SAG2"]["k"], s1, H["kh_t_por_pct"])
    C.E_banda = dict(p25=RE["E16_p25"], p50=RE["E16"], p75=RE["E16_p75"]); C.par_cr = RE["por_chancadora"]
    G0, gen_med = circuito.G0_actual(df, R["total"]["r"], cfg["circuito"]["G0_ventana_dias"])
    rec, e = C.recomendar(G0)
    val_cap, modos = circuito.validar_capacidad(df, P, C, cfg)
    Hm = circuito.horas_modo(df, P, cfg); ev = circuito.evaluar_modos(C, Hm)
    cap16 = {cr: float(circuito.cap_una(C, 16.0, cr=i)) for i, cr in [(1, "CR001"), (2, "CR002")]}
    trip = cfg["circuito"].get("trip_faja_pebbles_th", 1450)
    solas = [cr for cr, v in cap16.items() if gen_med <= v]
    rec_txt = (f"alcanza sola: {', '.join(solas)} (a 16 mm)" if solas else ("2 chancadoras (o abrir CSS)" if gen_med <= min(trip, sum(cap16.values())) else "sobre el trip de faja: bajar fresca"))
    for cr, p in RE["por_chancadora"].items():
        print(f"    {cr}: E16 {p['E16']:.3f} kWh/t, n {p['n']:.2f} (IC {p['ic_n'][0]:.2f}–{p['ic_n'][1]:.2f}), {p['horas']} h [{p['origen']}] · "
              f"capacidad a 16 mm {cap16[cr]:.0f} t/h · error E fijo {p['cap_error_fijo']['mae']:.1%} / vivo {p['cap_error_vivo']['mae']:.1%}", flush=True)
    for k, u in ev.items():
        print(f"    {k}: {u['horas']} h · capacidad a 16 mm {u['capacidad_16mm']:.0f} t/h · acierto {u['acierto']:.0%}", flush=True)
    print(f"    generado actual {gen_med:.0f} t/h → {rec_txt}", flush=True)
    print("7/7 gráficos ...", flush=True)
    figs = [graficos.recirculacion(E, R, perfil, cfg), graficos.setting(S, V, P, cfg), graficos.sensibilidad(T, S, cfg),
            graficos.hopper(H, X, cfg), graficos.circuito(C, G0, gen_med, cfg, circuito.puntos_una_chancadora(df, P, R["total"]["r"], cfg)),
            graficos.paridad_css(Xc, Rc, cfg)]
    if Kc is not None:
        figs.append(graficos.camara_f13(Kc, RCc, cfg))
    figs += [graficos.una_chancadora(C, Hm, ev, gen_med, cfg), graficos.modos(C, Hm, ev, gen_med, cfg), graficos.potencia(RE, DE, cfg)]
    RT = None
    try:
        cam_p = camara.extraer(cfg).rename(columns={"P80": "pP80"})[["pP80"]]
        Zt = taza.tabla(df, P, cfg, taza.extraer(cfg), cam_p); RT = taza.ajustar(Zt); figs.append(graficos.taza(Zt, RT, cfg))
        RR, ZR = taza.regimenes(Zt, cfg["setting"]["P0_kw"]); RT["regimenes"] = RR; figs.append(graficos.regimenes(ZR, RR, cfg))
    except Exception as ex:
        print(f"    taza no disponible ({type(ex).__name__}: {ex})", flush=True)
    EST = []
    try:
        TL = css_linea.extraer(cfg, dias=3).rename(columns={})
        SET = css_linea.seteos(cfg, TL)
        PA = css_linea.alinear(P, css_linea.contador_historico(cfg, TL), seteos_por_cr=SET)
        SPH = css_linea.sp_hidroset(cfg, TL)
        CE = css_linea.css_equipo(cfg, TL, SET, SPH); CE.to_csv(os.path.join(out, "css_equipo.csv"), index=False)
        BE = css_linea.backtest_equipo(PA, CE, SET); BE.to_csv(os.path.join(out, "css_equipo_backtest.csv"), index=False)
        json.dump(css_linea.resumen_backtest_equipo(BE), open(os.path.join(out, "css_equipo_backtest.json"), "w", encoding="utf-8"), indent=1)
        PA = css_linea.plomadas_equipo(PA, CE, TL, cfg, hist=df)
        PA.to_csv(os.path.join(out, "plomadas_alineadas.csv"), index=False)
        CB, DS, POS = css_linea.cambios_forro(df, css_linea.contador_historico(cfg, TL), cfg, TL)
        EST = [css_linea.estado(PA, TL, cfg, cr, CB, POS, DS, SET, CE, SPH) for cr in (1, 2)]
        SS = pd.concat({f"CR00{cr}": css_linea.soft(PA, TL, cfg, cr, CB, DS)[["css", "banda", "parada", "modo"]] for cr in (1, 2)}, axis=1)
        SS.columns = [f"{a}_{b}" for a, b in SS.columns]; SS.resample("10min").last().to_csv(os.path.join(out, "css_soft_sensor.csv"))
        pd.DataFrame([dict(cr=f"CR00{k}", arranque=t, tipo=tp) for tp, dd in (("forros nuevos", CB), ("desarme", DS)) for k, v in dd.items() for t in v]).to_csv(os.path.join(out, "cambios_forros.csv"), index=False)
        figs.append(graficos.timeline_css(PA, TL, EST, cfg, desde=TL.index.max() - pd.Timedelta(days=2), cambios=CB))
        BT = css_linea.backtest(PA, CB); BT.to_csv(os.path.join(out, "css_backtest.csv"), index=False)
        figs.append(graficos.cambio_forros(PA, CB, BT, cfg))
        from cc import forros
        VF = forros.estimar(cfg, df); figs.append(graficos.vida_forros(df, VF, cfg))
        try:
            forros.diagnostico_desgaste(df, cfg, taza.extraer(cfg)).to_csv(os.path.join(out, "desgaste_por_campana.csv"), index=False)
        except Exception as ex_:
            print(f"    diagnóstico de desgaste no disponible ({type(ex_).__name__})", flush=True)
        json.dump(VF, open(os.path.join(out, "vida_forros.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        for k_, v_ in VF.items():
            print(f"    {k_}: H {v_['H_ultimo']:.0f} ({v_['H_ultimo_fecha']}) · " + " | ".join(f"{n}: cambio ~{s['fecha_ritmo_7d']}" for n, s in v_["escenarios"].items()), flush=True)
        for e_ in EST:
            print(f"    CSS {e_['cr']}: {e_.get('css')} mm · {e_.get('estado')} ({e_.get('edad_h')} h, ±{e_.get('banda_mm')}) · " + " | ".join(e_.get("avisos", [])), flush=True)
        json.dump(EST, open(os.path.join(out, "css_estado.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    except Exception as ex:
        print(f"    CSS en línea no disponible ({type(ex).__name__}: {ex})", flush=True)
    Hm.to_csv(os.path.join(out, "horas_por_modo.csv")); DE.to_csv(os.path.join(out, "horas_energia.csv"))
    E.to_csv(os.path.join(out, "eventos.csv"), index=False); P.to_csv(os.path.join(out, "plomadas.csv"), index=False)
    if T is not None:
        T.to_csv(os.path.join(out, "sensibilidad.csv"), index=False)
    resumen = dict(generado=str(pd.Timestamp.now(tz=cfg["zona_horaria"])), datos=dict(desde=str(df.index.min()), hasta=str(df.index.max())),
                   recirculacion=R, recirculacion_escalones=RS, transito={k: perfil[k] for k in ["muerto_min", "t50_min", "pico_min", "sobrepaso", "estable_min", "n"]},
                   f13=F, camara_producto=RCc, setting=S, hopper=H, reparto_retorno_SAG1=s1, paridad_css_fisico=Rc, parametros_circuito=par,
                   circuito=dict(G0_actual_th=G0, generado_mediano_th=gen_med, umbral_G0_1chancadora_16mm=C.umbral_G0(16),
                                 capacidad_1_chancadora_16mm=cap16, recomendacion=rec_txt, por_modo=ev, energia=RE,
                                 validacion_capacidad=val_cap, modos_ultimos_dias=modos),
                   css_en_linea=EST, taza=RT, sensibilidad=(T.to_dict("records") if T is not None else []), figuras=[os.path.basename(f) for f in figs])
    with open(os.path.join(out, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=1, ensure_ascii=False, default=float)
    try:
        from cc import interfaz2 as interfaz
        print(f"    interfaz → {interfaz.generar(cfg, locals().get('TL'), df)}", flush=True)
    except Exception as ex:
        print(f"    interfaz no generada ({type(ex).__name__}: {ex})", flush=True)
    print(f"listo en {time.time()-t0:.0f}s → {out}", flush=True)
    return resumen
if __name__ == "__main__":
    main(forzar="--forzar" in sys.argv)