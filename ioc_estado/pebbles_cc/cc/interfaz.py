import base64, html, json, os
import numpy as np
import pandas as pd
EMBEBER = False
def _img(out, f):
    p = os.path.join(out, f)
    if not os.path.exists(p):
        return '<div class="nofig">figura no disponible</div>'
    if not EMBEBER:
        return f'<img loading="lazy" src="{html.escape(f)}?v={int(os.path.getmtime(p))}" alt="{html.escape(f)}">'
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f'<img loading="lazy" src="data:image/png;base64,{b}" alt="{html.escape(f)}">'
def _j(out, f, d=None):
    p = os.path.join(out, f)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d
def _csv(out, f):
    p = os.path.join(out, f)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
def _f(x, n=1, suf=""):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        return f"{float(x):,.{n}f}{suf}".replace(",", " ")
    except Exception:
        return "—"
def _tabla(df, cols=None, fmt=None):
    if df is None or df.empty:
        return '<p class="muted">sin datos</p>'
    df = df[cols] if cols else df; fmt = fmt or {}
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(fmt[c](v) if c in fmt else ('' if pd.isna(v) else str(v)))}</td>" for c, v in r.items()) + "</tr>" for _, r in df.iterrows())
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
def _card_cr(e, vf, col, ahora):
    cr = e.get("cr", "")
    parada = e.get("estado") == "parada"
    css = e.get("css"); bd = e.get("banda_mm")
    big = "0" if parada else _f(css)
    sub = (f"parada · última plomada {_f(e.get('css_ultima_plomada'))} mm" if parada
           else f"± {_f(bd)} mm · plomada hace {_f(e.get('edad_h'), 0)} h ({html.escape(str(e.get('fuente', '')))})")
    est = "Parada" if parada else {"vigente": "Vigente", "envejecida": "Envejecida", "vencida": "Vencida"}.get(e.get("estado"), str(e.get("estado")))
    tone = "st-off" if parada else ("st-ok" if e.get("estado") == "vigente" else "st-warn")
    av = "".join(f"<li>{html.escape(a)}</li>" for a in e.get("avisos", []) if "sin carga en la última hora" not in a)
    fr = ""
    if vf:
        esc = vf.get("escenarios", {})
        fechas = sorted({s.get("fecha_ritmo_7d") for s in esc.values() if s.get("fecha_ritmo_7d")} | {s.get("fecha_si_opera_sola") for s in esc.values() if s.get("fecha_si_opera_sola")})
        plaus = [f for f in fechas if f and f < str((pd.Timestamp(ahora) + pd.Timedelta(days=60)).date())]
        rango = f"{plaus[0][5:]} → {plaus[-1][5:]}" if plaus else "—"
        hesp = vf.get("H_esperado_energia")
        fr = f"""<div class="kv"><span>H mantle (registro)</span><b>{_f(vf.get('H_ultimo'), 0)} mm</b></div>
        <div class="kv"><span>H esperado por energía</span><b>{_f(hesp, 0)} mm</b></div>
        <div class="kv"><span>Cambio de forros estimado</span><b>{rango}</b></div>"""
    return f"""<section class="card" style="--c:{col}">
      <header><h3>{cr}</h3><span class="pill {tone}">{est}</span></header>
      <div class="big">{big}<small> mm</small></div><div class="sub">CSS soft sensor · {sub}</div>
      {fr}
      {'<ul class="avisos">' + av + '</ul>' if av else ''}
    </section>"""
def generar(cfg, TL=None, df=None):
    out = cfg["_salida"]
    R = _j(out, "resumen.json", {}); EST = _j(out, "css_estado.json", []); VF = _j(out, "vida_forros.json", {})
    BT = _csv(out, "css_backtest.csv"); DG = _csv(out, "desgaste_por_campana.csv")
    ahora = R.get("generado", "")[:16]
    C1, C2 = "#2a78d6", "#e0662e"
    est = {e.get("cr"): e for e in EST}
    circ = R.get("circuito", {}); rec = R.get("recirculacion", {}); st = R.get("setting", {})
    cap = circ.get("capacidad_1_chancadora_16mm", {})
    op = {}
    if TL is not None and len(TL):
        u = TL.loc[TL.index.max() - pd.Timedelta("60min"):]
        op = {k: float(u[k].fillna(0).median() if k in ("p1", "p2") else u[k].median()) for k in ("p1", "p2", "ret", "hop", "fs1", "fs2") if k in u}
    gen = None
    if df is not None and "gen_T" in df:
        g = df.gen_T.loc[df.index.max() - pd.Timedelta("60min"):].median(); gen = float(g) if pd.notna(g) else None
        if "hop" in df and pd.isna(op.get("hop", np.nan)):
            h_ = df.hop.loc[df.index.max() - pd.Timedelta("60min"):].median(); op["hop"] = float(h_) if pd.notna(h_) else None
    cards = _card_cr(est.get("CR001", {}), VF.get("CR001"), C1, ahora) + _card_cr(est.get("CR002", {}), VF.get("CR002"), C2, ahora)
    card_c = f"""<section class="card" style="--c:#475569">
      <header><h3>Circuito</h3><a class="pill st-info" href="#recomendador" style="text-decoration:none">qué hacer ↓</a></header>
      <div class="big">{_f(gen if gen is not None else circ.get('generado_mediano_th'), 0)}<small> t/h</small></div><div class="sub">pebbles generados (WIT018, última hora)</div>
      <div class="kv"><span>Retorno (WIT148)</span><b>{_f(op.get('ret'), 0)} t/h</b></div>
      <div class="kv"><span>Hopper</span><b>{_f(op.get('hop'), 0)} %</b></div>
      <div class="kv"><span>Potencia CR001 / CR002</span><b>{_f(op.get('p1'), 0)} / {_f(op.get('p2'), 0)} kW</b></div>
      <div class="kv"><span>Feeder FE001 / FE002</span><b>{_f(op.get('fs1'), 0)} / {_f(op.get('fs2'), 0)} %</b></div>
      <div class="kv"><span>Capacidad 1 chancadora a 16 mm (potencia)</span><b>{_f(cap.get('CR001'), 0)} / {_f(cap.get('CR002'), 0)} t/h</b></div>
      <div class="kv"><span>Recirculación r (IC90)</span><b>{_f((rec.get('total') or {}).get('r'), 3)} ({_f(((rec.get('total') or {}).get('ic90') or [None, None])[0], 3)}–{_f(((rec.get('total') or {}).get('ic90') or [None, None])[1], 3)})</b></div>
    </section>"""
    bt = BT.copy()
    if not bt.empty:
        bt["cr"] = "CR00" + bt.cr.astype(str); bt = bt.rename(columns={"cr": "Chancadora", "cat": "Caso", "n": "n", "rmse_hold": "Error última plomada (mm)", "rmse_nuevo": "Error soft sensor (mm)"})
    dg = DG.rename(columns={"cr": "Chancadora", "inicio": "Inicio", "fin": "Fin", "dH_mm": "ΔH (mm)", "MWh": "MWh", "mm_MWh": "mm/MWh",
                            "pct_E_taza_vacia": "% E taza vacía", "pct_E_boca_llena": "% E boca llena"}) if not DG.empty else DG
    if not dg.empty:
        dg["Estado"] = np.where(DG.completa, "completa", "en curso"); dg = dg[["Chancadora", "Inicio", "Fin", "Estado", "ΔH (mm)", "MWh", "mm/MWh", "% E taza vacía", "% E boca llena"]]
    k = st.get("k_SAG1", {}), st.get("k_SAG2", {})
    fo_ = {}
    try:
        from . import forros as fo_m
        fo_ = dict(H=fo_m.H_CAMBIO, Hmin=fo_m.H_MINIMO, beta=fo_m.BETA)
    except Exception:
        pass
    f13c = (R.get("camara_producto") or {}); f1 = f13c.get("f13_CR001") or {}; f2 = f13c.get("f13_CR002") or {}
    en = (circ.get("energia") or {}); pcr = en.get("por_chancadora") if isinstance(en.get("por_chancadora"), dict) else {}
    e1, e2 = (pcr or {}).get("CR001", {}), (pcr or {}).get("CR002", {})
    mods = [
        ("Recirculación", "r = k · f13(CSS)", f"k SAG1 {_f(k[0].get('k'), 3)} · SAG2 {_f(k[1].get('k'), 3)}; r total {_f((rec.get('total') or {}).get('r'), 3)} (IC90 {_f(((rec.get('total') or {}).get('ic90') or [None])[0], 3)}–{_f(((rec.get('total') or {}).get('ic90') or [None, None])[1], 3)}), n = {(rec.get('total') or {}).get('n', '—')} eventos", "Cuánto del retorno vuelve como pebble al abrir o cerrar el CSS."),
        ("Producto de la chancadora", "P80 = P80₁₆ + b·(CSS − 16) · f = 1 − 0.8·(corte zaranda/P80)^m (SAG1 16 mm desde 05-oct, SAG2 13 mm)", f"CR001 {_f(f1.get('P80_16'))} + {_f(f1.get('b'), 2)}·ΔCSS · CR002 {_f(f2.get('P80_16'))} + {_f(f2.get('b'), 2)}·ΔCSS (cámara 3220AI235, desde may-26)", "P80 que llega al SAG con cada CSS."),
        ("Potencia y capacidad", "P = P0 + E(CSS)·Q · E = E16·(CSS/16)^−n · Qmáx = (SP − P0)/E", f"P0 {_f(cfg['setting'].get('P0_kw', 115), 0)} kW · CR001 E16 {_f(e1.get('E16'), 3)}, n {_f(e1.get('n'), 2)} · CR002 E16 {_f(e2.get('E16'), 3)}, n {_f(e2.get('n'), 2)} · error de capacidad 4–5 % con E vivo", "Cuánto puede procesar cada chancadora a cada CSS."),
        ("Feeder", "Q ≈ a + b·velocidad · Qmáx con feeder ≥ 93 %", "CR001 ≈ 980 t/h · CR002 ≈ 1 050 t/h (mediana con feeder ≥ 93 %, chancadora sola)", "Si el feeder está al máximo, cerrar CSS no quita tonelaje."),
        ("Hopper", "dH/dt = (G − Q)/kh", f"kh = {_f((R.get('hopper') or {}).get('kh_t_por_pct'), 1)} t por % · R² {_f((R.get('hopper') or {}).get('r2'), 2)}", "Minutos de colchón si una chancadora para."),
        ("Soft sensor de CSS", "CSS = última plomada alineada; 0 si parada; curva de asentamiento tras forros", "Error siguiente plomada: 1.1–1.7 mm (CR001), 1.4–3.0 mm (CR002) según antigüedad", "CSS vigente sin esperar la plomada."),
        ("Asentamiento de forros", "CSS(t) = base + A·e^(−t/τ)", "CR001 15.8 + 11.4·e^(−t/57 h) · CR002 17.5 + 10.1·e^(−t/34 h) (medianas diarias)", "Qué CSS esperar los primeros 5 días con forros nuevos."),
        ("Vida de forros", f"H = H0 − a·MWh^{fo_.get('beta', 0.8)}", f"cambio con H ≈ {_f(fo_.get('H'), 0)} mm (mín. planta {_f(fo_.get('Hmin'), 0)} mm) · RMSE 5.3 días en campañas normales", "Fecha probable del próximo cambio."),
    ]
    tarjetas = "".join(f'<div class="mc"><h4>{html.escape(t)}</h4><div class="eq">{html.escape(e)}</div><p>{html.escape(p)}</p><p class="muted">Para: {html.escape(u)}</p></div>' for t, e, p, u in mods)
    secciones = [
        ("css", "CSS en línea", "La plomada manda: el soft sensor mantiene la última medición alineada, la pone en 0 si la chancadora para y abre la banda con la antigüedad.",
         _img(out, "13_timeline_css.png")),
        ("modelos", "Modelos", "Qué modela cada pieza, con qué coeficientes y cuánto se equivoca. Debajo, cada modelo contra lo medido.",
         f'<div class="mgrid">{tarjetas}</div>' + "<h4>Recirculación y producto</h4>" + _img(out, "02_r_vs_setting.png") + _img(out, "07_camara_f13.png")
         + "<h4>Potencia, capacidad y taza</h4>" + _img(out, "10_potencia_capacidad.png") + _img(out, "11_taza_potencia.png") + _img(out, "12_regimenes.png") + _img(out, "06_paridad_css_fisico.png")
         + "<h4>Hopper</h4>" + _img(out, "04_balance_hopper.png")
         + "<h4>Forros</h4>" + _img(out, "14_cambio_forros.png") + _img(out, "15_vida_forros.png")),
        ("operacion", "Operación histórica", f"r = {_f((rec.get('total') or {}).get('r'), 3)}; una chancadora a 16 mm procesa ~{_f(cap.get('CR001'), 0)}–{_f(cap.get('CR002'), 0)} t/h por potencia (el feeder limita a ~980–1 050 t/h).",
         _img(out, "09_modos_operacion.png") + _img(out, "08_una_chancadora.png") + _img(out, "05_circuito.png") + _img(out, "01_recirculacion.png") + _img(out, "03_sensibilidad_axb_granulometria.png")),
        ("validacion", "Validación", "Errores fuera de muestra al predecir la siguiente plomada y el cambio de forros.",
         _tabla(bt, fmt={"Error última plomada (mm)": lambda v: f"{v:.1f}", "Error soft sensor (mm)": lambda v: f"{v:.1f}", "n": lambda v: f"{v:.0f}"})
         + '<p class="note">Cambio de forros: RMSE 5.3 días, 60 % dentro de ±5 días en campañas normales (9.3 días incluyendo commissioning de CR002).</p>'
         + "<h4>Desgaste por campaña</h4>" + _tabla(dg)),
    ]
    PRm = _parametros_recomendador(cfg, R, EST, VF, TL, df)
    try:
        PRm["faltan"] = _faltantes(cfg, TL, EST)
    except Exception:
        PRm["faltan"] = []
    PRm["sin_confirmar"] = {e.get("cr"): a for e in EST for a in e.get("avisos", []) if "maniobra" in a}
    reco = _RECO_HTML.replace("__PARAMS__", json.dumps(PRm, default=float))
    try:
        TRj = _tendencias(cfg, TL, df, PRm)
    except Exception as ex:
        TRj = None; print(f"    tendencias no disponibles ({type(ex).__name__}: {ex})")
    reco = reco + _TREND_HTML.replace("__TREND__", json.dumps(TRj))
    nav = '<a href="#recomendador">Qué hacer</a><a href="#tendencias">Tendencias</a>' + "".join(f'<a href="#{i}">{t}</a>' for i, t, _, _ in secciones)
    body = reco + "".join(f'<section class="sec" id="{i}"><h2>{t}</h2><p class="lead">{html.escape(l)}</p><div class="figs">{c}</div></section>' for i, t, l, c in secciones)
    supuestos = """<ul>
      <li>Plomada = verdad de CSS; hora real = WhatsApp › maniobra del turno › inicio de turno.</li>
      <li>El contador de dientes no se integra al CSS (compensa desgaste; empeora el error 1.1 → 2.7 mm).</li>
      <li>Tonelaje por chancadora = retorno WIT148 cuando opera sola (no hay balanza hopper → chancadora).</li>
      <li>Forros nuevos: salto de H > +100 mm en el registro; desarme sin forros nuevos → CSS vuelve al set previo.</li>
      <li>H (altura del mantle, wincha, mm) = H0 − a·MWh^0.8; la energía captura sola la aceleración por operar más.</li>
      <li>Nada de este proyecto se publica en Seeq; la página se regenera con run_pipeline.py.</li></ul>"""
    tpl = open(os.path.join(os.path.dirname(__file__), "interfaz_plantilla.html"), encoding="utf-8").read()
    pagina = (tpl.replace("{{AHORA}}", html.escape(ahora)).replace("{{CARDS}}", cards + card_c).replace("{{NAV}}", nav)
              .replace("{{BODY}}", body).replace("{{SUPUESTOS}}", supuestos).replace("</style>", _RECO_CSS + _TREND_CSS + "</style>").replace("{{DATOS}}", html.escape(f"{R.get('datos', {}).get('desde', '')[:10]} → {R.get('datos', {}).get('hasta', '')[:16]}")))
    ver = str(int(pd.Timestamp.now().timestamp()))
    pagina = pagina.replace("{{VER}}", ver)
    tmp = os.path.join(out, ".interfaz.tmp")
    open(tmp, "w", encoding="utf-8").write(pagina); os.replace(tmp, os.path.join(out, "interfaz.html"))
    open(os.path.join(out, ".v.tmp"), "w").write(ver); os.replace(os.path.join(out, ".v.tmp"), os.path.join(out, "interfaz.ver"))
    return os.path.join(out, "interfaz.html")
def _parametros_recomendador(cfg, R, EST, VF, TL, df):
    from .setting import F13_CR
    circ = R.get("circuito", {}); ener = circ.get("energia", {}) or {}
    pc = (R.get("parametros_circuito") or {})
    par = {}
    for cr in (1, 2):
        e = (ener.get("por_chancadora") or {}).get(f"CR00{cr}") if isinstance(ener.get("por_chancadora"), dict) else None
        par[cr] = dict(E16=(e or {}).get("E16", 0.863 if cr == 1 else 0.830), n=(e or {}).get("n", 0.70 if cr == 1 else 0.15))
    P0 = float(cfg["setting"].get("P0_kw", 115)); SP = float(pc.get("Pmax_kw", 820)); k = float((R.get("setting", {}).get("k_total") or {}).get("k", 0.33))
    kh = float((R.get("hopper") or {}).get("kh_t_por_pct", 11.2))
    est = {e.get("cr"): e for e in EST}
    G = hop = None; dureza = []
    if df is not None and len(df):
        d = df.loc[df.index.max() - pd.Timedelta("8h"):]
        G = float(d.gen_T.loc[d.index.max() - pd.Timedelta("60min"):].median()) if "gen_T" in d else None
        if TL is not None and "gen" in TL and TL.gen.notna().any():
            G = float(TL.gen.dropna().loc[TL.gen.dropna().index.max() - pd.Timedelta("60min"):].median())
        hop = float(d.hop.loc[d.index.max() - pd.Timedelta("60min"):].median()) if "hop" in d else None
    dureza, h_cr = _dureza_dinamica(cfg, est, par, P0, df, TL)
    vivos = [x for x in dureza if x["fuente"].startswith("vivo")]
    h = (vivos[0] if vivos else (dureza[0] if dureza else {"h": 1.0}))["h"]
    cr_ = {}
    for cr in (1, 2):
        e = est.get(f"CR00{cr}", {}); f = F13_CR.get(cr, {}); v = (VF or {}).get(f"CR00{cr}", {})
        cr_[cr] = dict(E16=par[cr]["E16"], n=par[cr]["n"], P80_16=f.get("P80_16", 21.8), b=f.get("b", 0.5), m=f.get("m", 0.95),
                       estado=e.get("estado"), css=e.get("css") if e.get("estado") != "parada" else e.get("css_ultima_plomada"),
                       banda=e.get("banda_mm"), H=v.get("H_ultimo"))
    feed = {1: 980.0, 2: 1050.0}
    try:
        RF = pd.read_pickle(os.path.join(cfg["_salida"], "cache", "run_feeder.pkl")); RF = RF[~RF.index.duplicated()]
        X = pd.concat([RF[["fs1", "fs2"]].resample("10min").mean(), df[["p1", "p2", "ret_T"]].resample("10min").mean()], axis=1).dropna(subset=["ret_T"])
        for c1, c2 in ((1, 2), (2, 1)):
            a = X[(X[f"p{c1}"] > 450) & (X[f"p{c2}"].fillna(0) < 200) & (X[f"fs{c1}"] >= 93)]
            if len(a) >= 30:
                feed[c1] = float(a.ret_T.median())
    except Exception:
        pass
    fs_now = {}
    if TL is not None:
        for c1 in (1, 2):
            if f"fs{c1}" in TL:
                v = TL[f"fs{c1}"].loc[TL.index.max() - pd.Timedelta("60min"):].median(); fs_now[c1] = float(v) if pd.notna(v) else None
    for c1 in (1, 2):
        cr_[c1]["Qfeed"] = round(feed[c1]); cr_[c1]["fs"] = fs_now.get(c1)
        op12 = False
        if TL is not None and f"p{c1}" in TL:
            op12 = bool((TL[f"p{c1}"].loc[TL.index.max() - pd.Timedelta("12h"):].fillna(0) > 450).sum() >= 60)
        cr_[c1]["opera"] = op12
    man = []
    if TL is not None and "pul1" in TL:
        from .css_linea import maniobras, PULSOS_RUTINA_MAX
        Mv = maniobras(TL.pul1); Mv = Mv[Mv.pulsos.abs() <= PULSOS_RUTINA_MAX]
        man = [dict(t=str(t.tz_localize(None))[:16], p=float(p)) for t, p in zip(Mv.t1, Mv.pulsos)]
    for cr in (1, 2):
        e = est.get(f"CR00{cr}", {}); cr_[cr]["plomada"] = str(e.get("plomada", ""))[:16]
    try:
        from .css_linea import seteos
        SET = seteos(cfg, TL); lim = (TL.index.max() - pd.Timedelta("3D")) if TL is not None and len(TL) else None
        set_rec = {cr: [str(t.tz_localize(None))[:16] for t in v if lim is None or t >= lim] for cr, v in SET.items()}
    except Exception:
        set_rec = {1: [], 2: []}
    from .setting import cortes_linea
    ahora_c = pd.Timestamp.now(tz=cfg["zona_horaria"])
    cortes = [(mm, 0.5 * w) for L in ("SAG1", "SAG2") for mm, w in cortes_linea(cfg, L, ahora_c)]
    cortes_L = {L: cortes_linea(cfg, L, ahora_c) for L in ("SAG1", "SAG2")}
    return dict(P0=P0, SP=SP, k=k, kh=kh, cortes=cortes, cortes_linea=cortes_L, G=round(G) if G else 1000, hop=round(hop) if hop else None, h=h, h_cr=h_cr, dureza=dureza, trip=1450, cr=cr_, maniobras=man, seteos=set_rec)
_RECO_HTML = r"""
<div id="decision"></div><div id="alertas"></div>
<section class="sec" id="recomendador"><h2>Qué hacer ahora</h2>
<p class="lead">Elige qué chancadoras están disponibles: el recomendador busca, entre las disponibles, la opción que entrega el producto más fino (menor P80 al SAG) procesando todo el pebble generado con el margen pedido. Prefiere una sola chancadora en boca llena; usa ambas solo si una no alcanza.</p>
<div class="reco">
 <div class="rin">
  <label class="chk"><input type="checkbox" id="av1" checked> CR001 disponible</label>
  <label class="chk"><input type="checkbox" id="av2" checked> CR002 disponible</label>
  <label>Pebble generado (t/h)<input type="number" id="g" step="10"></label>
  <label>Margen mínimo de capacidad (%)<input type="number" id="mg" step="1" value="8"></label>
  <label>Dureza relativa del pebble<input type="number" id="hd" step="0.05"></label>
  <p class="muted" id="hdn"></p>
  <div class="pl"><b>Plomada nueva</b>
   <label>Chancadora<select id="pcr"><option value="1">CR001</option><option value="2">CR002</option></select></label>
   <label>CSS medido (mm)<input type="number" id="pcss" step="0.1" placeholder="ej. 16.5"></label>
   <label>Cuándo se midió<select id="pmo"><option value="ahora">Ahora (lo infiere)</option><option value="turno">Un turno (fecha + A/B)</option><option value="hora">Hora exacta</option></select></label>
   <div id="ptw" style="display:none"><label>Fecha del turno<input type="date" id="pfd"></label><label>Turno<select id="ptu"><option value="A">A (07:00–19:00)</option><option value="B">B (19:00–07:00)</option></select></label></div>
   <label id="phw" style="display:none">Hora del ajuste<input type="datetime-local" id="pht"></label>
   <p class="muted" id="pinf"></p>
   <button id="pbtn" type="button">Guardar plomada</button><p class="muted" id="pmsg"></p>
  </div>
 </div>
 <div class="rout"><div id="rbest"></div><div class="tw"><table id="rtab"></table></div><p class="note" id="rnote"></p></div>
</div></section>
<script>
(function(){
 var PR = __PARAMS__;
 function f13(c,p){var P80=p.P80_16+p.b*(c-16);var f=0;(PR.cortes||[[12.7,1]]).forEach(function(z){f+=z[1]*Math.max(0,1-0.8*Math.pow(z[0]/Math.max(P80,12.7),p.m));});return {f:f,P80:P80};}
 function cap(c,p,h){return (PR.SP-PR.P0)/(h*p.E16*Math.pow(c/16,-p.n));}
 function G0(G){var p=PR.cr[1].css?PR.cr[1]:PR.cr[2];var c=p.css||16;return G*(1-PR.k*f13(c,p).f);}
 function evalua(ids,c,G,h){var capT=0,capP=0,capF=0,rs=0,P80=0,lim=[];ids.forEach(function(i){var p=PR.cr[i];var xp=cap(c,p,h),xf=p.Qfeed||1e9;var x=Math.min(xp,xf);lim.push(xp<=xf?'potencia':'feeder');capT+=x;capP+=xp;capF+=Math.min(xf,1e6);var q=f13(c,p);rs+=PR.k*q.f*x;P80+=q.P80*x;});
  var r=rs/capT;var req=G0(G)/(1-r);var hungry=ids.length>1&&req/capT<0.7;
  return {c:c,cap:capT,req:req,m:capT/req-1,r:r,P80:P80/capT,carga:req/capT,hungry:hungry,dh:Math.max(0,(req-capT)/PR.kh),lim:lim.join(' / '),capP:capP,capF:capF};}
 function mejor(ids,G,h,M){var best=null,all=[];for(var c=13;c<=22.01;c+=0.5){var e=evalua(ids,c,G,h);all.push(e);if(e.m>=M&&!best){best=e;}}
  if(best){var okc=all.filter(function(e){return e.m>=M;});okc.sort(function(a,b){return a.P80-b.P80;});return {ok:true,e:okc[0]};}
  var mx=Math.max.apply(null,all.map(function(e){return e.cap;}));
  var seg=all.filter(function(e){return e.cap>=0.995*mx&&e.capP>=(1+M)*e.capF;});   // el feeder manda y la potencia conserva el margen
  var near=seg.length?seg:all.filter(function(e){return e.cap>=0.995*mx;});near.sort(function(a,b){return seg.length?a.P80-b.P80:b.c-a.c;});return {ok:false,e:near[0]};}
 function fmt(x,d){return (x==null||isNaN(x))?'—':x.toFixed(d);}
 function run(){
  var av=[1,2].filter(function(i){return document.getElementById('av'+i).checked;});
  var G=+document.getElementById('g').value,M=(+document.getElementById('mg').value)/100,h=+document.getElementById('hd').value;
  var ops=[];if(av.indexOf(1)>=0)ops.push({n:'Solo CR001',ids:[1]});if(av.indexOf(2)>=0)ops.push({n:'Solo CR002',ids:[2]});if(av.length==2)ops.push({n:'CR001 + CR002',ids:[1,2]});
  var res=ops.map(function(o){var b=mejor(o.ids,G,h,M);return {n:o.n,ids:o.ids,ok:b.ok,e:b.e};});
  var rows='<thead><tr><th>Opción</th><th>CSS</th><th>Capacidad t/h</th><th>Requerido t/h</th><th>Margen</th><th>Límite</th><th>Carga de la taza</th><th>r</th><th>P80 producto</th></tr></thead><tbody>';
  res.forEach(function(x){var e=x.e;rows+='<tr><td>'+x.n+(x.ok?'':' <span class="bad">sin margen</span>')+(e.hungry?' <span class="warnt">taza vacía</span>':'')+'</td><td>'+fmt(e.c,1)+' mm</td><td>'+fmt(e.cap,0)+'</td><td>'+fmt(e.req,0)+'</td><td>'+fmt(100*e.m,0)+' %</td><td>'+e.lim+'</td><td>'+fmt(100*e.carga,0)+' %</td><td>'+fmt(e.r,3)+'</td><td>'+fmt(e.P80,1)+' mm</td></tr>';});
  document.getElementById('rtab').innerHTML=rows+'</tbody>';
  var box=document.getElementById('rbest');
  if(!res.length){decision(null);box.innerHTML='<div class="rb bad">Sin chancadoras disponibles: el pebble se acumula en el hopper a ~'+fmt(G/PR.kh,0)+' %/h.</div>';return;}
  var ok1=res.filter(function(x){return x.ok&&x.ids.length==1;});
  var pick;
  if(ok1.length){ok1.sort(function(a,b){return a.e.P80-b.e.P80||b.e.m-a.e.m;});pick=ok1[0];}
  else{var both=res.filter(function(x){return x.ids.length==2&&x.ok;});pick=both.length?both[0]:res.slice().sort(function(a,b){return b.e.m-a.e.m;})[0];}
  var e=pick.e,txt;
  if(pick.ok){txt='<b>'+pick.n+'</b> a <b>'+fmt(e.c,1)+' mm</b> — capacidad '+fmt(e.cap,0)+' t/h para '+fmt(e.req,0)+' t/h (margen '+fmt(100*e.m,0)+' %), P80 del producto '+fmt(e.P80,1)+' mm.';
   if(pick.ids.length==2)txt+=' Una sola no alcanza con el margen pedido.';
   if(e.hungry)txt+=' Ojo: con ambas la taza trabaja medio vacía.';}
  else{txt='<b>Ninguna opción alcanza con margen.</b> Mejor disponible: '+pick.n+' a '+fmt(e.c,1)+' mm (límite: '+e.lim+'; cerrar más no quita tonelaje mientras mande el feeder); el hopper sube ~'+fmt(e.dh,1)+' %/h'+(PR.hop?(' (hoy '+PR.hop+' %, 90 % en ~'+fmt((90-PR.hop)/Math.max(e.dh,0.01),1)+' h)'):'')+'. Bajar carga fresca o habilitar la otra chancadora.';}
  if(e.req>0.9*PR.trip)txt+=' <br><b>Retorno a '+fmt(100*e.req/PR.trip,0)+' % del trip de faja ('+PR.trip+' t/h):</b> riesgo de corte de alimentación al SAG; bajar carga fresca.';
  box.innerHTML='<div class="rb'+(pick.ok?'':' bad')+'">'+txt+'</div>';decision(pick,G,h);
  document.getElementById('rnote').innerHTML='Cerrar de a 1 mm (≈2–3 pulsos) y esperar 1 h; confirmar con plomada. Faja a pebbles: trip a '+PR.trip+' t/h. Capacidad = (setpoint '+PR.SP+' − '+PR.P0+' kW) / energía específica por chancadora × dureza.';
 }

 function pad(n){return (n<10?'0':'')+n;}
 function ahora(){var d=new Date();return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+' '+pad(d.getHours())+':'+pad(d.getMinutes());}
 function inferir(cr,t){
  var mo=document.getElementById('pmo').value;
  if(mo=='hora'){return {t:(document.getElementById('pht').value||'').replace('T',' '),por:'hora indicada'};}
  if(mo=='turno'){var f=document.getElementById('pfd').value,tu=document.getElementById('ptu').value;if(!f)return {t:'',por:'elige la fecha del turno'};
   var ini=new Date(f+'T'+(tu=='A'?'07:00':'19:00'));var fin=new Date(ini.getTime()+12*3600e3);
   var mm=(cr==1)?(PR.maniobras||[]).filter(function(x){var d=new Date(x.t.replace(' ','T'));return d>=ini&&d<fin;}):[];
   var fs=function(d){return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+' '+pad(d.getHours())+':'+pad(d.getMinutes());};
   if(mm.length){var u=mm[mm.length-1];return {t:fs(new Date(new Date(u.t.replace(' ','T')).getTime()+5*60e3)),por:'5 min después de la última maniobra del turno ('+u.t.slice(5)+', '+(u.p>0?'+':'')+u.p+' pulsos)',ini:fs(ini),tu:tu};}
   return {t:fs(ini),por:(cr==1?'sin maniobra del contador en el turno':'CR002 sin contador')+': inicio de turno; si hay WhatsApp de ese turno se usa su hora',ini:fs(ini),tu:tu};}
  if(cr==1){var lim=new Date(new Date(t.replace(' ','T')).getTime()-12*3600e3);var m=(PR.maniobras||[]).filter(function(x){var d=new Date(x.t.replace(' ','T'));return d<=new Date(t.replace(' ','T'))&&d>lim;});
   if(m.length){var u=m[m.length-1];var d=new Date(new Date(u.t.replace(' ','T')).getTime()+5*60e3);return {t:d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+' '+pad(d.getHours())+':'+pad(d.getMinutes()),por:'5 min después de la última maniobra del contador ('+u.t.slice(5)+', '+(u.p>0?'+':'')+u.p+' pulsos)'};}}
  return {t:t,por:(cr==1?'sin maniobra del contador en las últimas 12 h: ':'CR002 no tiene contador: ')+'se toma la hora de ingreso'};}
 function plomada(){
  var cr=+document.getElementById('pcr').value,c=+document.getElementById('pcss').value;
  var mo=document.getElementById('pmo').value;
  document.getElementById('phw').style.display=mo=='hora'?'block':'none';document.getElementById('ptw').style.display=mo=='turno'?'block':'none';
  if(!c){document.getElementById('pinf').innerHTML='';return;}
  var inf=inferir(cr,ahora());
  var dz=(PR.dureza||[]).filter(function(d){return d.cr==cr;})[0];var p=PR.cr[cr];
  var msg='Se aplicará desde <b>'+(inf.t||'—')+'</b> ('+inf.por+').';
  if(dz){var h=dz.E_vivo/(p.E16*Math.pow(c/16,-p.n));document.getElementById('hd').value=h.toFixed(2);msg+='<br>Dureza recalculada con '+c+' mm: '+h.toFixed(2)+'× (antes con '+dz.css+' mm: '+dz.h+'×).';}
  var tA=new Date((inf.t||ahora()).replace(' ','T'));var pos=(cr==1)?(PR.maniobras||[]).filter(function(x){return new Date(x.t.replace(' ','T'))>tA;}):[];
  if(pos.length){var sp=pos.reduce(function(a,x){return a+x.p;},0);msg+='<br><span class="warnt">Hay '+pos.length+' maniobra(s) posteriores ('+(sp>0?'+':'')+sp+' pulsos) sin plomada: el CSS actual puede ser distinto; la recomendación usa este valor.</span>';}
  p.css=c;document.getElementById('pinf').innerHTML=msg;run();}
 function xsrf(){var m=document.cookie.match(/(?:^|; )_xsrf=([^;]+)/);return m?decodeURIComponent(m[1]):'';}
 function guardar(){
  var cr=+document.getElementById('pcr').value,c=+document.getElementById('pcss').value,out=document.getElementById('pmsg');
  if(!(c>=8&&c<=35)){out.innerHTML='CSS fuera de rango (8–35 mm).';return;}
  var mo=document.getElementById('pmo').value,hk=mo=='hora',tu='',t;
  if(mo=='hora'){t=(document.getElementById('pht').value||'').replace('T',' ');}
  else if(mo=='turno'){var inf=inferir(cr,ahora());t=inf.ini;tu=inf.tu;}
  else{t=ahora();}
  if(!t){out.innerHTML='Indica la fecha/turno o la hora.';return;}
  var base=location.pathname.split('/files/')[0]+'/api/contents/carga_circulante_pebbles/entrada/plomadas_ioc.csv';
  var H={'X-XSRFToken':xsrf(),'Content-Type':'application/json'};
  out.innerHTML='Guardando…';
  fetch(base+'?type=file&format=text&content=1&_='+Date.now(),{headers:H,credentials:'same-origin',cache:'no-store'}).then(function(r){return r.ok?r.json():{content:'ts,cr,css,hora_dada,ingreso,turno\n'};})
  .then(function(j){var HD='ts,cr,css,hora_dada,ingreso,turno';var txt=j.content||(HD+'\n');var ls=txt.split('\n');ls[0]=HD;txt=ls.join('\n');if(txt.slice(-1)!='\n')txt+='\n';txt+=t+','+cr+','+c+','+(hk?1:0)+','+ahora()+','+tu+'\n';
   return fetch(base,{method:'PUT',headers:H,credentials:'same-origin',body:JSON.stringify({type:'file',format:'text',content:txt})});})
  .then(function(r){if(r.ok){[].forEach.call(document.querySelectorAll('.chip'),function(a){if(a.dataset.cr==String(cr)&&a.dataset.f==(document.getElementById('pfd').value)&&a.dataset.t==document.getElementById('ptu').value&&document.getElementById('pmo').value=='turno'){a.classList.add('done');}});}out.innerHTML=r.ok?'Guardada en entrada/plomadas_ioc.csv. El soft sensor la usa en la próxima corrida; la recomendación ya la considera.':'No se pudo guardar ('+r.status+'). Abre esta página directamente en el navegador (no en la vista previa de DataLab).';})
  .catch(function(e){out.innerHTML='No se pudo guardar: '+e+'. Abre esta página directamente en el navegador.';});}
 ['pcr','pcss','pmo','pfd','ptu','pht'].forEach(function(id){document.getElementById(id).addEventListener('input',plomada);document.getElementById(id).addEventListener('change',plomada);});
 document.getElementById('pbtn').addEventListener('click',guardar);


 function decision(pick,G,h){
  var box=document.getElementById('decision'),mn=document.querySelector('main');if(mn)mn.insertBefore(box,mn.firstChild);
  if(!pick){box.innerHTML='';return;}
  var e=pick.e,ids=pick.ids,i=ids[0],p=PR.cr[i],cur=p.css||16;
  var now=evalua(ids,Math.min(Math.max(cur,13),22),G,h);
  var dP80=e.P80-now.P80,dRec=(e.r-now.r)*e.req;
  var fsn=p.fs!=null?Math.round(p.fs)+' %':'—';
  var lim=(p.fs!=null&&p.fs>=93)?'feeder al '+fsn+' (≈'+p.Qfeed+' t/h máx.)':(e.lim||'potencia');
  var col=PR.hop!=null?Math.max(0,(100-PR.hop)*PR.kh/Math.max(G,1)*60):null;
  var accion=pick.n+(Math.abs(e.c-cur)<1?' · mantener CSS ≈ '+e.c.toFixed(1)+' mm':' · llevar CSS de '+cur.toFixed(1)+' a '+e.c.toFixed(1)+' mm');
  var gan=[];if(Math.abs(dP80)>=0.3)gan.push('P80 al SAG '+(dP80<0?'':'+')+dP80.toFixed(1)+' mm');if(Math.abs(dRec)>=3)gan.push('recirculación '+(dRec<0?'':'+')+dRec.toFixed(0)+' t/h');
  gan.push('margen '+(100*e.m).toFixed(0)+' %');
  box.innerHTML='<div class="dec'+(pick.ok?'':' dbad')+'"><div class="dk">AHORA</div><div class="dm"><div class="da">'+accion+'</div><div class="dw">'+gan.join(' · ')+'</div></div>'+
   '<div class="dx"><span>Límite activo</span><b>'+lim+'</b></div><div class="dx"><span>Colchón hopper</span><b>'+(col!=null?col.toFixed(0)+' min':'—')+'</b><small>'+(PR.hop!=null?'al '+PR.hop+' %, si para la chancadora':'')+'</small></div>'+
   '<div class="dx"><span>Actuar si</span><b>hopper &gt; 85 % o sube &gt; 2 %/h</b><small>abrir 1 mm · bajar fresca · habilitar la otra</small></div></div>';
 }
 function alertas(){
  var F=PR.faltan||[],S=PR.sin_confirmar||{},h='';
  var by={1:[],2:[]};F.forEach(function(f){by[f.cr].push(f);});
  [1,2].forEach(function(cr){
   var chips=by[cr].map(function(f){return '<a href="#recomendador" class="chip" data-cr="'+cr+'" data-f="'+f.fecha+'" data-t="'+f.turno+'" title="'+f.horas+' h en carga'+(f.en_curso?' · turno en curso':'')+'">'+f.etiqueta+(f.en_curso?' (en curso)':'')+'</a>';}).join('');
   var sc=S['CR00'+cr];
   if(chips||sc){h+='<div class="al"><b>CR00'+cr+'</b> '+(chips?'falta plomada: '+chips:'')+(sc?'<span class="alsc">'+sc.replace(/, sin plomada que la confirme/,'')+' — sin plomada</span>':'')+'</div>';}
  });
  var box=document.getElementById('alertas');var mn=document.querySelector('main');if(mn&&document.getElementById('ahora'))mn.insertBefore(box,document.getElementById('ahora'));
  var n=F.length+Object.keys(S).length,nv=document.querySelector('nav');if(n&&nv&&!document.getElementById('navpl')){var a0=document.createElement('a');a0.id='navpl';a0.href='#alertas';a0.innerHTML='Plomadas <span class="nb">'+n+'</span>';nv.insertBefore(a0,nv.firstChild);}
  box.innerHTML=h?('<div class="alw"><span class="ali">!</span><div>'+h+'<div class="muted" style="margin-top:4px">Clic en un turno para cargar su plomada.</div></div></div>'):'';
  [].forEach.call(box.querySelectorAll('.chip'),function(a){a.addEventListener('click',function(){
   document.getElementById('pcr').value=a.dataset.cr;document.getElementById('pmo').value='turno';document.getElementById('pfd').value=a.dataset.f;document.getElementById('ptu').value=a.dataset.t;
   plomada();document.getElementById('pcss').focus();a.dataset.sel='1';});});
 }
 [1,2].forEach(function(i){document.getElementById('av'+i).checked=!!PR.cr[i].opera;});
 document.getElementById('g').value=PR.G;document.getElementById('hd').value=PR.h;
 document.getElementById('hdn').innerHTML=PR.dureza.length?('Dureza del pebble (solo a boca llena): '+PR.dureza.map(function(d){return 'CR00'+d.cr+' '+d.h+'× lo típico'+(d.E_vivo?' ('+d.E_vivo+' kWh/t a '+d.css+' mm)':'')+' · '+d.fuente;}).join(' | ')):'Dureza típica (1.0).';
 document.getElementById('hdn').innerHTML+='<br>Se aplica a ambas chancadoras. 1.0 = energía típica de la planta; menor = pebble más blando.';
 ['av1','av2','g','mg','hd'].forEach(function(id){document.getElementById(id).addEventListener('input',run);document.getElementById(id).addEventListener('change',run);});
 run();alertas();
})();
</script>
"""
_RECO_CSS = """
.reco{display:grid;grid-template-columns:280px 1fr;gap:16px}@media (max-width:820px){.reco{grid-template-columns:1fr}}
.rin{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}.rin label{display:block;font-size:12.5px;color:var(--mut);margin:0 0 10px}
.rin input[type=number]{display:block;width:100%;margin-top:4px;padding:7px 9px;border:1px solid var(--line);border-radius:6px;font:inherit;color:var(--ink)}
.rin .chk{color:var(--ink);font-weight:600;font-size:13.5px}.rin .chk input{margin-right:6px}
.rb{background:#ecfdf5;border:1px solid #a7f3d0;color:#064e3b;border-radius:10px;padding:14px 16px;margin-bottom:12px;font-size:14.5px}.rb.bad{background:#fef2f2;border-color:#fecaca;color:#7f1d1d}
.bad{color:#b91c1c;font-weight:600;font-size:11.5px}
.mgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-bottom:18px}.mc{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 14px}.mc h4{margin:0 0 6px}.mc .eq{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;background:#f3f4f6;border-radius:6px;padding:6px 8px;margin-bottom:6px}.mc p{margin:4px 0;font-size:12.5px}
#decision{margin:0 0 12px}.dec{display:grid;grid-template-columns:auto 1.6fr 1fr 1fr 1.2fr;gap:14px;align-items:center;background:#0f172a;color:#fff;border-radius:12px;padding:14px 18px}
.dec.dbad{background:#7f1d1d}.dk{font-weight:800;letter-spacing:.08em;font-size:12px;background:#22c55e;color:#052e16;border-radius:6px;padding:4px 8px}.dbad .dk{background:#fca5a5;color:#450a0a}
.da{font-size:18px;font-weight:700}.dw{font-size:12.5px;color:#cbd5e1;margin-top:2px}.dx span{display:block;font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:.04em}.dx b{font-size:14px}.dx small{display:block;color:#94a3b8;font-size:11px}
@media (max-width:900px){.dec{grid-template-columns:1fr 1fr}.dm{grid-column:1/-1}}
#alertas{margin:0 0 14px;scroll-margin-top:52px}.nb{display:inline-block;min-width:18px;padding:0 5px;border-radius:9px;background:#f59e0b;color:#fff;font-size:11px;text-align:center}.alw{display:flex;gap:12px;align-items:flex-start;background:#fffbeb;border:1px solid #fcd34d;border-radius:10px;padding:10px 14px;font-size:13px}
.ali{flex:none;width:22px;height:22px;border-radius:50%;background:#f59e0b;color:#fff;font-weight:700;display:grid;place-items:center}
.al{margin:2px 0}.chip{display:inline-block;margin:2px 4px 2px 0;padding:2px 8px;border-radius:999px;background:#fff;border:1px solid #f59e0b;color:#92400e;text-decoration:none;font-weight:600;font-size:12px}
.chip:hover{background:#fef3c7}.chip.done{border-color:#10b981;color:#065f46;text-decoration:line-through}.alsc{margin-left:8px;color:#92400e}
.pl{border-top:1px solid var(--line);margin-top:12px;padding-top:12px}.pl b{display:block;margin-bottom:8px}
.rin select{display:block;width:100%;margin-top:4px;padding:7px 9px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
.rin input[type=datetime-local]{display:block;width:100%;margin-top:4px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;font:inherit}
.chk2{color:var(--ink)!important}.rin button{width:100%;padding:9px;border:0;border-radius:8px;background:#1f2937;color:#fff;font-weight:600;cursor:pointer}.rin button:hover{background:#111827}.warnt{color:#b45309;font-weight:600;font-size:11.5px}
"""
def _faltantes(cfg, TL, EST):
    from .plomadas import todas
    if TL is None or not len(TL):
        return []
    from .css_linea import seteos, seteo_en
    P = todas(cfg); tz = TL.index.tz; ahora = TL.index.max(); out = []
    SET = seteos(cfg, TL)
    try:
        from . import css_linea as _cl
        CE = _cl.css_equipo(cfg, TL, SET)
    except Exception:
        CE = None
    ini = (ahora - pd.Timedelta("3D")).normalize() + pd.Timedelta("7h")
    turnos = pd.date_range(ini, ahora, freq="12h")
    for cr in (1, 2):
        p = TL.get(f"p{cr}")
        if p is None:
            continue
        for t0 in turnos:
            t1 = t0 + pd.Timedelta("12h")
            carga = (p.loc[t0:min(t1, ahora)].fillna(0) > 450).sum() / 60
            en_curso = t1 > ahora
            if carga < 1 or (en_curso and (ahora - t0) < pd.Timedelta("6h")):
                continue
            ok = ((P.cr == cr) & (P.ts >= t0) & (P.ts < t1)).any()
            st = seteo_en(SET.get(cr, []), t0, min(t1, ahora))
            if not ok:
                eq = None
                if CE is not None and len(CE):
                    c = CE[(CE.cr == cr) & (CE.t >= t0) & (CE.t < t1) & CE.css_eq.notna()]
                    eq = float(c.css_eq.iloc[-1]) if len(c) else None
                out.append(dict(cr=cr, fecha=str(t0.date()), turno="A" if t0.hour == 7 else "B", seteo=str(st[-1])[11:16] if st else None, sp=eq,
                                etiqueta=f"{'A' if t0.hour == 7 else 'B'} {t0:%d-%b}" + (f" (seteo {st[-1]:%H:%M})" if st else "") + (f" · SP {eq:.1f}" if eq is not None else ""), horas=round(carga, 1), en_curso=bool(en_curso)))
    return out
def _tendencias(cfg, TL, df, PRm, horas=48):
    from .plomadas import todas
    from . import css_linea as cl
    if TL is None or not len(TL):
        return None
    T = TL.loc[TL.index.max() - pd.Timedelta(hours=horas):].copy()
    try:
        SET = cl.seteos(cfg, TL)
        PA = cl.alinear(todas(cfg), cl.contador_historico(cfg, TL), seteos_por_cr=SET)
        PA = cl.plomadas_equipo(PA, cl.css_equipo(cfg, TL, SET), TL, cfg, hist=df)
        CB, DS, _ = cl.cambios_forro(df, cl.contador_historico(cfg, TL), cfg, TL)
        S = {cr: cl.soft(PA, T, cfg, cr, CB, DS) for cr in (1, 2)}
    except Exception:
        S = {}
    R5 = T.resample("5min").mean()
    out = {"t": [int(x.timestamp() * 1000) for x in R5.index]}
    def put(k, s, d=1):
        s = s.reindex(R5.index) if s is not None else None
        out[k] = [None if (v is None or pd.isna(v)) else round(float(v), d) for v in s] if s is not None else []
    for cr in (1, 2):
        if cr in S:
            put(f"css{cr}", S[cr].css.resample("5min").last()); put(f"bnd{cr}", S[cr].banda.resample("5min").last())
    for k in ("p1", "p2", "sp1", "sp2", "fs1", "fs2", "lv1", "lv2", "hop", "gen", "ret", "pP80"):
        if k in R5:
            put(k, R5[k] if not k.startswith("sp") else R5[k].ffill(limit=288), 0 if k in ("p1", "p2", "sp1", "sp2", "gen", "ret") else 1)
    P0 = PRm["P0"]; h = PRm["h"]
    for cr in (1, 2):
        o = 2 if cr == 1 else 1; p = PRm["cr"][cr]
        sola = (R5[f"p{cr}"] > 450) & ~(R5[f"p{o}"].fillna(0) >= 200)
        if cr in S:
            css = S[cr].css.resample("5min").last().reindex(R5.index)
            E = h * p["E16"] * (css.where(css > 0) / 16) ** (-p["n"])
            put(f"pm{cr}", (P0 + E * R5.ret).where(sola), 0)
            put(f"p80m{cr}", (p["P80_16"] + p["b"] * (css - 16)).where(sola & (css > 0)), 1)
    return out
_TREND_HTML = r"""
<section class="sec" id="tendencias"><h2>Tendencias</h2>
<p class="lead">Las variables de la decisión en un solo eje de tiempo. Línea continua = medido; punteada = modelo (potencia y P80 esperados con el CSS del soft sensor). Pasa el mouse para leer todos los valores a la vez.</p>
<div class="tbar"><button data-h="12">12 h</button><button data-h="24">24 h</button><button data-h="48" class="on">48 h</button><span id="tval" class="tval"></span></div>
<div id="trend"></div></section>
<script>
(function(){
 var D=__TREND__;if(!D)return;
 var C1='#2a78d6',C2='#e0662e',GR='#94a3b8',PU='#7b3fa0',GN='#2f9e6e',RD='#c73b3b';
 var P=[
  {t:'CSS soft sensor (mm)',s:[{k:'css1',c:C1,l:'CR001',b:'bnd1'},{k:'css2',c:C2,l:'CR002',b:'bnd2'}],y0:0},
  {t:'Potencia (kW)',s:[{k:'p1',c:C1,l:'CR001'},{k:'pm1',c:C1,l:'CR001 modelo',d:'4 3'},{k:'sp1',c:C1,l:'SP CR001',d:'1 3',w:1},{k:'p2',c:C2,l:'CR002'},{k:'pm2',c:C2,l:'CR002 modelo',d:'4 3'}],y0:0},
  {t:'Feeder (% velocidad)',s:[{k:'fs1',c:C1,l:'FE001'},{k:'fs2',c:C2,l:'FE002'}],ref:[{v:93,l:'≈ máx.'}],y0:0,y1:100},
  {t:'Nivel de taza (%)',s:[{k:'lv1',c:C1,l:'LIT505'},{k:'lv2',c:C2,l:'LIT705'}],ref:[{v:10,l:'vacía'},{v:40,l:'boca llena'}],y0:0,y1:100},
  {t:'Hopper (%)',s:[{k:'hop',c:GN,l:'LIT045'}],ref:[{v:85,l:'alto'}],y0:0,y1:100},
  {t:'Pebble (t/h)',s:[{k:'gen',c:GR,l:'generado WIT018'},{k:'ret',c:'#1f2937',l:'retorno WIT148'}],y0:0},
  {t:'P80 producto (mm)',s:[{k:'pP80',c:PU,l:'cámara'},{k:'p80m1',c:C1,l:'modelo CR001',d:'4 3'},{k:'p80m2',c:C2,l:'modelo CR002',d:'4 3'}]}
 ];
 var W=1000,H=110,L=46,Rm=8,host=document.getElementById('trend'),hrs=48,svgs=[];
 function rng(){var n=D.t.length,t1=D.t[n-1],t0=t1-hrs*3600e3,i0=0;while(i0<n&&D.t[i0]<t0)i0++;return [i0,n];}
 function draw(){host.innerHTML='';svgs=[];var r=rng(),i0=r[0],n=r[1],t0=D.t[i0],t1=D.t[n-1];
  var X=function(t){return L+(W-L-Rm)*(t-t0)/Math.max(1,t1-t0);};
  P.forEach(function(p){
   var vals=[];p.s.forEach(function(s){var a=D[s.k]||[];for(var i=i0;i<n;i++){if(a[i]!=null){vals.push(a[i]);if(s.b&&D[s.b]&&D[s.b][i]!=null){vals.push(a[i]+D[s.b][i]);vals.push(a[i]-D[s.b][i]);}}}});
   (p.ref||[]).forEach(function(r){vals.push(r.v);});
   if(!vals.length)return;
   var lo=p.y0!=null?p.y0:Math.min.apply(null,vals),hi=p.y1!=null?p.y1:Math.max.apply(null,vals);if(hi-lo<1e-6)hi=lo+1;var pad=(hi-lo)*0.08;if(p.y0==null)lo-=pad;if(p.y1==null)hi+=pad;
   var Y=function(v){return 8+(H-22)*(1-(v-lo)/(hi-lo));};
   var g='<svg viewBox="0 0 '+W+' '+H+'" preserveAspectRatio="none" class="tsvg">';
   [lo,(lo+hi)/2,hi].forEach(function(v){g+='<line x1="'+L+'" x2="'+(W-Rm)+'" y1="'+Y(v)+'" y2="'+Y(v)+'" stroke="#eef0f3"/><text x="'+(L-6)+'" y="'+(Y(v)+3)+'" text-anchor="end" class="tax">'+(Math.abs(v)>=100?v.toFixed(0):v.toFixed(1))+'</text>';});
   (p.ref||[]).forEach(function(r){g+='<line x1="'+L+'" x2="'+(W-Rm)+'" y1="'+Y(r.v)+'" y2="'+Y(r.v)+'" stroke="'+RD+'" stroke-dasharray="3 3" stroke-width="1"/><text x="'+(W-Rm-4)+'" y="'+(Y(r.v)-3)+'" text-anchor="end" class="tax" fill="'+RD+'">'+r.l+'</text>';});
   p.s.forEach(function(s){var a=D[s.k]||[],d='',on=false;
    if(s.b&&D[s.b]){var up='',dn=[];for(var i=i0;i<n;i++){if(a[i]!=null&&D[s.b][i]!=null&&a[i]>0){up+=(up?'L':'M')+X(D.t[i]).toFixed(1)+' '+Y(a[i]+D[s.b][i]).toFixed(1);dn.unshift('L'+X(D.t[i]).toFixed(1)+' '+Y(a[i]-D[s.b][i]).toFixed(1));}}if(up)g+='<path d="'+up+dn.join('')+'Z" fill="'+s.c+'" opacity="0.12"/>';}
    for(var i=i0;i<n;i++){if(a[i]==null){on=false;continue;}d+=(on?'L':'M')+X(D.t[i]).toFixed(1)+' '+Y(a[i]).toFixed(1);on=true;}
    if(d)g+='<path d="'+d+'" fill="none" stroke="'+s.c+'" stroke-width="'+(s.w||1.8)+'" vector-effect="non-scaling-stroke"'+(s.d?' stroke-dasharray="'+s.d+'"':'')+'/>';});
   g+='<line class="cur" x1="-10" x2="-10" y1="4" y2="'+(H-10)+'" stroke="#111" stroke-width="1" vector-effect="non-scaling-stroke"/></svg>';
   var leg=p.s.filter(function(s){return (D[s.k]||[]).slice(i0,n).some(function(v){return v!=null;});}).map(function(s){return '<span><i style="border-top:2px '+(s.d?'dashed':'solid')+' '+s.c+'"></i>'+s.l+'</span>';}).join('');
   var div=document.createElement('div');div.className='tp';div.innerHTML='<div class="th"><b>'+p.t+'</b><span class="tleg">'+leg+'</span></div>'+g;host.appendChild(div);svgs.push({el:div.querySelector('svg'),p:p});
  });
  var ax=document.createElement('div');ax.className='txa';var k=6;for(var j=0;j<=k;j++){var t=t0+(t1-t0)*j/k,dd=new Date(t);ax.innerHTML+='<span style="left:'+(100*(L+(W-L-Rm)*j/k)/W)+'%">'+dd.getDate()+'/'+(dd.getMonth()+1)+' '+('0'+dd.getHours()).slice(-2)+':00</span>';}host.appendChild(ax);
  svgs.forEach(function(o){o.el.addEventListener('mousemove',function(ev){var bb=o.el.getBoundingClientRect(),x=(ev.clientX-bb.left)/bb.width*W;var t=t0+(x-L)/(W-L-Rm)*(t1-t0);var i=i0;while(i<n-1&&D.t[i]<t)i++;
   var xx=X(D.t[i]);svgs.forEach(function(q){var c=q.el.querySelector('.cur');c.setAttribute('x1',xx);c.setAttribute('x2',xx);});
   var dd=new Date(D.t[i]),txt=dd.getDate()+'/'+(dd.getMonth()+1)+' '+('0'+dd.getHours()).slice(-2)+':'+('0'+dd.getMinutes()).slice(-2)+' · ';
   var parts=[];[['css1','CSS1','mm'],['css2','CSS2','mm'],['p1','P1','kW'],['p2','P2','kW'],['fs1','FE1','%'],['fs2','FE2','%'],['lv1','Taza1','%'],['lv2','Taza2','%'],['hop','Hopper','%'],['gen','Gen','t/h'],['ret','Ret','t/h'],['pP80','P80','mm']].forEach(function(z){var v=(D[z[0]]||[])[i];if(v!=null)parts.push(z[1]+' '+v+' '+z[2]);});
   document.getElementById('tval').textContent=txt+parts.join(' · ');});});
 }
 [].forEach.call(document.querySelectorAll('.tbar button'),function(b){b.addEventListener('click',function(){hrs=+b.dataset.h;[].forEach.call(document.querySelectorAll('.tbar button'),function(x){x.classList.toggle('on',x===b);});draw();});});
 draw();
})();
</script>
"""
_TREND_CSS = """
.tbar{display:flex;gap:6px;align-items:center;margin-bottom:8px;flex-wrap:wrap}.tbar button{border:1px solid var(--line);background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit;font-size:12.5px}.tbar button.on{background:#1f2937;color:#fff;border-color:#1f2937}
.tval{font-size:12px;color:#374151;font-variant-numeric:tabular-nums;margin-left:8px}
#trend{background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px 10px 26px;position:relative}
.tp{margin-bottom:2px}.th{display:flex;justify-content:space-between;gap:10px;font-size:12px;padding:4px 0 0 46px;flex-wrap:wrap}.tleg{color:var(--mut);font-size:11.5px}.tleg span{margin-left:10px;white-space:nowrap}.tleg i{display:inline-block;width:16px;margin-right:4px;vertical-align:middle}
.tsvg{display:block;width:100%;height:110px}.tax{font-size:10px;fill:#6b7280}
.txa{position:relative;height:16px;font-size:10.5px;color:var(--mut)}.txa span{position:absolute;transform:translateX(-50%);white-space:nowrap}
"""
DUREZA_VENTANAS = ("8h", "24h")
DUREZA_MIN = 30
DUREZA_VIGENCIA_H = None
DUREZA_RANGO = (0.6, 1.6)
def _dureza_dinamica(cfg, est, par, P0, df, TL):
    import json as _json
    f = os.path.join(cfg["_salida"], "dureza_viva.json")
    try:
        prev = _json.load(open(f))
    except Exception:
        prev = {}
    src = None
    if TL is not None and len(TL) and {"p1", "p2", "ret"} <= set(TL.columns):
        src = TL.rename(columns={"ret": "ret_T"})
    elif df is not None and len(df):
        src = df
    ahora = pd.Timestamp.now(tz=cfg["zona_horaria"])
    out, h_cr, nuevo = [], {}, dict(prev)
    for cr in (1, 2):
        o = 2 if cr == 1 else 1
        css = (est.get(f"CR00{cr}") or {}).get("css") or (est.get(f"CR00{cr}") or {}).get("css_ultima_plomada")
        res = None
        if src is not None and css:
            for vent in DUREZA_VENTANAS:
                d = src.loc[src.index.max() - pd.Timedelta(vent):]
                m = (d[f"p{cr}"] > 450) & ~(d[f"p{o}"].fillna(0) >= 200) & (d.ret_T > 300)
                m &= (d[f"p{cr}"] > 450).astype(float).rolling("60min").min() == 1
                if f"sp{cr}" in d:
                    m &= d[f"p{cr}"] >= d[f"sp{cr}"].ffill() - 40
                if f"lv{cr}" in d:
                    m &= d[f"lv{cr}"].between(35, 90)
                n = int(m.sum()) * (2 if src is df else 1)
                if n >= DUREZA_MIN:
                    El = float(((d[f"p{cr}"][m] - P0) / d.ret_T[m]).median())
                    Em = par[cr]["E16"] * (float(css) / 16) ** (-par[cr]["n"])
                    hh = float(np.clip(El / Em, *DUREZA_RANGO))
                    res = dict(cr=cr, E_vivo=round(El, 3), css=float(css), h=round(hh, 2), fuente=f"vivo {vent}", min_validos=n,
                               t=str(ahora)[:16])
                    nuevo[str(cr)] = res
                    break
        if res is None:
            p_ = prev.get(str(cr))
            edad = (ahora.tz_localize(None) - pd.Timestamp(p_["t"])) if p_ else None
            if p_ and edad is not None and (DUREZA_VIGENCIA_H is None or edad <= pd.Timedelta(hours=DUREZA_VIGENCIA_H)):
                res = dict(p_, fuente=f"último válido hace {edad.total_seconds() / 3600:.0f} h")
            else:
                res = dict(cr=cr, E_vivo=None, css=float(css) if css else None, h=1.0, fuente="típico (sin boca llena reciente)", min_validos=0)
        out.append(res); h_cr[cr] = res["h"]
    try:
        _json.dump(nuevo, open(f, "w"), indent=1)
    except Exception:
        pass
    return out, h_cr