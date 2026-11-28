import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdt
from .setting import f13, f13_literatura, F13
BG, INK, MUT = "#fcfcfb", "#2b2b2b", "#7a7a7a"
C1, C2, RED, GRN, PUR, YEL = "#2a78d6", "#e0662e", "#c73b3b", "#2f9e6e", "#7b3fa0", "#c9a227"
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "text.color": INK, "axes.labelcolor": INK})
def _sty(a):
    a.set_facecolor(BG); [a.spines[s].set_visible(False) for s in ["top", "right"]]
    for s in ["left", "bottom"]:
        a.spines[s].set_color("#bbb")
    a.grid(alpha=.22); a.tick_params(colors=MUT)
def _guardar(fig, cfg, nombre, titulo, pie=None):
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14, fontweight="bold")
    if pie:
        fig.text(0.01, 0.005, pie, fontsize=8.3, color=MUT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    ruta = os.path.join(cfg["_salida"], nombre); fig.savefig(ruta, dpi=120, facecolor=BG); plt.close(fig)
    return ruta
def recirculacion(E, R, perfil, cfg):
    V = E[E.valido]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]
    a.hist(V.r.clip(-0.2, 0.6), bins=50, color=C1, alpha=.8)
    a.axvline(R["total"]["r"], color=RED, lw=2); a.axvspan(*R["total"]["ic90"], color=RED, alpha=.15)
    a.set_xlabel("r = Δ generado / Δ retorno (por evento)"); a.set_ylabel("eventos")
    a.set_title(f"A · r por evento: mediana {R['total']['r']:.3f} (IC90 {R['total']['ic90'][0]:.3f}–{R['total']['ic90'][1]:.3f})\n"
                f"{R['total']['n']} paradas/arranques válidos", loc="left")
    a = ax[1]
    labs = ["total", "SAG1", "SAG2", "parada", "arranque"]; cols = [INK, C1, C2, MUT, MUT]
    for i, (l, c) in enumerate(zip(labs, cols)):
        v = R[l]; a.bar(i, v["r"], color=c, alpha=.85)
        a.plot([i, i], v["ic90"], color=INK, lw=1.5); a.text(i, v["ic90"][1] + .004, f"{v['r']:.3f}\nn={v['n']}", ha="center", fontsize=8.5)
    a.set_xticks(range(5)); a.set_xticklabels(labs); a.set_ylabel("r (mediana, IC90)"); a.set_ylim(0, max(R[l]["ic90"][1] for l in labs) * 1.3)
    a.set_title("B · Por línea y tipo de evento", loc="left")
    a = ax[2]
    t = np.array(perfil["tau"]); a.fill_between(t, perfil["q25"], perfil["q75"], color=C1, alpha=.15, label="p25–p75")
    a.plot(t, perfil["mediana"], color=C1, lw=2.5, label="mediana"); a.axvline(0, color=MUT, ls=":")
    a.axhline(1, color=MUT, ls=":"); a.set_ylim(-0.3, max(1.4, np.nanmax(perfil["q75"]) * 1.05))
    a.set_xlabel("minutos desde la parada/arranque"); a.set_ylabel("respuesta normalizada del generado")
    a.set_title(f"C · Tránsito por el SAG ({perfil['n']} eventos)\n50 % a {perfil['t50_min']:.0f} min · sobrepaso ×{perfil['sobrepaso']:.1f} a {perfil['pico_min']:.0f} min · "
                f"estable desde {perfil['estable_min']:.0f} min", loc="left"); a.legend(frameon=False, fontsize=8.5)
    ev = cfg["eventos"]
    return _guardar(fig, cfg, "01_recirculacion.png", "Recirculación del producto chancado (r) medida con paradas y arranques del chancado",
                    f"Ventanas: antes {ev['pre']} min, después {ev['post']} min. Válido: ambos SAG > {ev['fresca_min']} t/h, Δ fresca < {ev['max_dfresca']} t/h, Δ retorno > {ev['min_dret']} t/h. "
                    f"Peso SAG a 45 min: SAG1 {R['peso_SAG_45min_t']['SAG1']:+.0f} t, SAG2 {R['peso_SAG_45min_t']['SAG2']:+.0f} t (lo no recirculado sale por el under).")
def setting(S, V, P, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]
    b = pd.DataFrame(S["por_css"])
    if len(b):
        a.plot(b.css, b.r, "o", color=INK, ms=8, label="mediana de eventos por rango de CSS")
        for _, x in b.iterrows():
            a.text(x.css, x.r + .006, f"n={x.n}", ha="center", fontsize=8)
    cs = np.linspace(11, 24, 100)
    for nombre, col in [("total", RED), ("SAG1", C1), ("SAG2", C2)]:
        k = S[f"k_{nombre}"]["k"]; a.plot(cs, k * f13(cs), color=col, lw=2, ls="-" if nombre == "total" else "--", label=f"r = {k:.3f}·f13(CSS) · {nombre}")
    a.set_xlabel("CSS de la chancadora en carga (mm, plomada vigente)"); a.set_ylabel("r"); a.legend(frameon=False, fontsize=8.2); a.set_ylim(0, .35)
    pm = S["pendiente_medida_por_mm"]
    a.set_title(f"A · r vs setting: física {S['pendiente_fisica_por_mm_a_16']:+.4f}/mm · medida {pm['valor']:+.4f}/mm\n"
                f"(IC90 {pm['ic90'][0]:+.4f} a {pm['ic90'][1]:+.4f}; modelo dentro del IC)", loc="left")
    a = ax[1]
    pp = pd.DataFrame(S["por_periodo"])
    cols = [RED if "72" in str(p) else C1 for p in pp.periodo]
    a.bar(pp.periodo, pp.r, color=cols); [a.text(i, v + .004, f"{v:.3f}\nn={n}", ha="center", fontsize=8.5) for i, (v, n) in enumerate(zip(pp.r, pp.n))]
    a.set_ylabel("r (mediana)"); a.set_ylim(0, pp.r.max() * 1.35); a.tick_params(axis="x", labelsize=8.5)
    a.set_title("B · r por estado de parrillas/liners del SAG1\n(k no es constante: recalibrar tras cada cambio)", loc="left")
    a = ax[2]
    ult = P[P.ts >= P.ts.max() - pd.Timedelta(days=120)]
    for cr, col in [(1, C1), (2, C2)]:
        d = ult[ult.cr == cr]; a.step(d.ts, d.css, where="post", color=col, lw=1.8, label=f"CR00{cr}"); a.plot(d.ts, d.css, "o", color=col, ms=3.5)
    a.set_ylabel("CSS (mm)"); a.xaxis.set_major_formatter(mdt.DateFormatter("%d-%b")); a.legend(frameon=False)
    a.set_title(f"C · Plomadas últimos 120 días ({len(ult)} registros; manual + WhatsApp)", loc="left")
    return _guardar(fig, cfg, "02_r_vs_setting.png", "Recirculación asociada al setting de las chancadoras MP1250",
                    f"f13 = 1 − 0.8·(12.7/P80)^{F13['m']:.2f}, P80 = {F13['P80_16']:.1f} + {F13['b']:.2f}·(CSS−16) ({F13['origen']}): fracción del producto > 13 mm (zaranda). "
                    "Con dos chancadoras, f13 ponderada por potencia neta (P − P0).")
def sensibilidad(T, S, cfg):
    fig, a = plt.subplots(figsize=(13, 6.5), facecolor=BG); _sty(a)
    if T is None or T.empty:
        a.text(.5, .5, "sin datos suficientes", ha="center"); return _guardar(fig, cfg, "03_sensibilidad_axb_granulometria.png", "Sensibilidad")
    nombres = {"axb": "Axb alineado", "m1_1": "finos −1″ SAG1", "c13_1": "intermedios 1–3″ SAG1", "g3_1": "gruesos +3″ SAG1",
               "m1_2": "finos −1″ SAG2", "c13_2": "intermedios 1–3″ SAG2", "g3_2": "gruesos +3″ SAG2"}
    T = T.reset_index(drop=True)
    for i, x in T.iterrows():
        col = C1 if "SAG1" in x.y else (C2 if "SAG2" in x.y else INK)
        a.plot([x.lo, x.hi], [i, i], color=col, lw=3, alpha=.55); a.plot(x.dr, i, "o", color=col, ms=8)
        a.text(max(x.hi, 0) + .005, i, f"{x.dr:+.3f}  (n={x.n}, P10–P90 {x.P10:.1f}–{x.P90:.1f})", va="center", fontsize=8.2)
    k = S["k_total"]["k"]; ref_css = float(k * (f13(20) - f13(13)))
    a.axvspan(0, ref_css, color=GRN, alpha=.08); a.text(ref_css - .002, -0.95, f"banda verde = efecto del setting 13→20 mm ({ref_css:+.3f})", color=GRN, fontsize=8.5, ha="right"); a.set_ylim(-1.3, len(T) - .5)
    a.set_yticks(range(len(T))); a.set_yticklabels([f"{nombres.get(x.x, x.x)} → {x.y}" for _, x in T.iterrows()])
    a.axvline(0, color="#999"); a.set_xlabel("cambio de r entre P10 y P90 de la variable (IC90, efecto fijo por período)"); a.set_xlim(-0.12, 0.16)
    a.set_title("¿Axb, intermedios o gruesos cambian r? Si el efecto es pequeño y sin signo consistente entre líneas → solo monitoreo", loc="left")
    return _guardar(fig, cfg, "03_sensibilidad_axb_granulometria.png", "Sensibilidad de la recirculación al mineral y a la granulometría de alimentación")
def hopper(H, X, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]; a.plot(X.pred, X.dH, ".", color=C1, alpha=.25, ms=3); lim = [X.dH.quantile(.01), X.dH.quantile(.99)]
    a.plot(lim, lim, color=RED); a.set_xlabel("dH predicho (%/h)"); a.set_ylabel("dH medido (%/h)")
    a.set_title(f"A · dH/dt = {H['a']:.4f}·generado − {H['b']:.4f}·retorno   (R² {H['r2']:.2f}, {H['n_h']} h)", loc="left")
    a = ax[1]; x = X.gen_T - X.ret_T; a.plot(x, X.dH, ".", color=MUT, alpha=.25, ms=3)
    xs = np.linspace(x.quantile(.01), x.quantile(.99), 10); a.plot(xs, xs / H["kh_t_por_pct"], color=RED, lw=2)
    a.set_xlabel("generado − retorno (t/h)"); a.set_ylabel("dH (%/h)")
    a.set_title(f"B · Inventario: {H['kh_t_por_pct']:.1f} t por 1 % de hopper", loc="left")
    return _guardar(fig, cfg, "04_balance_hopper.png", "Balance del hopper de pebbles")
def circuito(C, G0, gen_med, cfg, pts=None):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]; cs = np.linspace(10, 24, 200)
    for g, col in [(G0 * .85, "#9ecae1"), (G0, C1), (G0 * 1.15, "#08519c")]:
        a.plot(cs, g / (1 - C.kbar * f13(cs)), color=col, lw=2.2, label=f"generado en régimen · G0 {g:.0f} t/h")
    a.plot(cs, C.qcap(cs), color=INK, lw=2.6, ls="--", label="capacidad 1 MP1250"); a.plot(cs, 2 * C.qcap(cs), color=GRN, lw=2.6, ls="--", label="capacidad 2 MP1250")
    a.set_xlabel("CSS (mm)"); a.set_ylabel("t/h"); a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_ylim(500, float(2 * C.qcap(24)) * 1.05)
    a.set_title(f"A · ¿Alcanza una chancadora? G0 actual {G0:.0f} t/h (generado {gen_med:.0f})\numbral 1 chancadora a 16 mm: G0 ≤ {C.umbral_G0(16):.0f} t/h", loc="left")
    a = ax[1]; a.grid(False)
    xs = np.arange(10, 24.01, .25); ys = np.arange(450, 1150.1, 10)
    Z = np.array([[C.estado(y, x)["dh"] for x in xs] for y in ys])
    im = a.contourf(xs, ys, Z, levels=[0, 1e-6, 5, 10, 15, 20, 30, 45], cmap="Reds", extend="max")
    fig.colorbar(im, ax=a, label="subida del hopper en régimen (%/h)")
    a.plot(xs, [C.umbral_G0(x) for x in xs], color=INK, lw=2.5, label="límite: G0 que soporta 1 chancadora")
    eb = getattr(C, "E_banda", None)
    if eb:
        from .circuito import umbral_con_energia
        a.fill_between(xs, umbral_con_energia(C, xs, eb["p75"]), umbral_con_energia(C, xs, eb["p25"]), color=INK, alpha=.12,
                       label=f"límite con pebble duro–blando (E16 p75 {eb['p75']:.2f} – p25 {eb['p25']:.2f} kWh/t)")
    if pts is not None and len(pts):
        sube = pts.dh > 5; baja = pts.dh < -5
        a.scatter(pts.css[~sube & ~baja], pts.g0[~sube & ~baja], s=9, color=MUT, alpha=.5, label=f"horas reales, hopper estable (n={int((~sube & ~baja).sum())})")
        a.scatter(pts.css[sube], pts.g0[sube], s=11, color=RED, alpha=.7, label=f"horas reales, hopper sube > 5 %/h (n={int(sube.sum())})")
        a.scatter(pts.css[baja], pts.g0[baja], s=11, color=C1, alpha=.7, label=f"horas reales, hopper baja > 5 %/h (n={int(baja.sum())})")
    a.axhline(G0, color=C1, ls=":", lw=1.5); a.text(23.8, G0 + 8, f"G0 actual {G0:.0f}", ha="right", fontsize=8.5, color=C1)
    a.set_xlim(10, 24); a.set_ylim(450, 1150); a.set_xlabel("CSS de la chancadora en carga (mm) · vale para CR001 o CR002")
    a.set_ylabel("G0 · pebble nuevo (t/h)"); a.legend(frameon=True, facecolor=BG, edgecolor="none", fontsize=7.5, loc="lower right")
    a.set_title("B · Una sola chancadora (CR001 o CR002): debajo de la línea el hopper\nse sostiene; encima se llena a la tasa del color", loc="left")
    a = ax[2]; th = cfg["circuito"]["umbral_hopper_arranque"]
    G0f = lambda t: G0 if t < 1 else G0 * 1.15
    runs = [("1 chancadora a 16 mm", lambda t, H, on: (True, 16.0, False, 16.0), None, RED),
            ("1 chancadora, abre a 20 mm a la 1.5 h", lambda t, H, on: (True, 20.0 if t >= 1.5 else 16.0, False, 16.0), None, C2),
            (f"2da a H ≥ {th} %, ambas a 13 mm, cascada", lambda t, H, on: (True, 13.0 if (on[2] or H >= th) else 16.0, on[2] or H >= th, 13.0), 58, GRN)]
    for lab, fn, hs, col in runs:
        o = C.simular(G0f, fn, horas=8, hsp=hs); a.plot(o["t"], o["H"], color=col, lw=2.3, label=lab)
    a.axhspan(82, 100, color=RED, alpha=.08); a.axvline(1, color=MUT, ls=":"); a.set_ylim(0, 100)
    a.set_xlabel("horas"); a.set_ylabel("nivel hopper (%)"); a.legend(frameon=False, fontsize=8.3, loc="lower right")
    a.set_title("C · Simulación: G0 sube 15 % a la hora 1", loc="left")
    return _guardar(fig, cfg, "05_circuito.png", "Modelo del circuito de pebbles: capacidad MP1250, setting y modo de operación",
                    f"k SAG1 {C.k1:.3f} · k SAG2 {C.k2:.3f} · reparto retorno SAG1 {C.s1:.2f} · hopper {C.kh:.1f} t/% · capacidad = mín(setpoint {C.Pmax:.0f} kW con E16 {C.E16:.2f} kWh/t, catálogo medio).")
def paridad_css(X, R, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.2), facecolor=BG, gridspec_kw=dict(wspace=.35)); [_sty(a) for a in ax]
    a = ax[0]; lim = (8, 36); xs = np.array(lim)
    a.fill_between(xs, xs - 2, xs + 2, color=GRN, alpha=.10, label="±2 mm")
    a.plot(xs, xs, color=INK, lw=1.2, label="recta 45°")
    a.scatter(X.css, X.css_fis.where(X.css_fis < lim[1]), s=12, color=MUT, alpha=.35, label="por plomada · catálogo")
    a.scatter(X.css, X.css_cal.where(X.css_cal < lim[1]), s=12, color=C1, alpha=.35, label="por plomada · calibrado a planta")
    B = pd.DataFrame(R["bins"])
    a.plot(B.css, B.css_fis, "s", color=INK, ms=9, mfc="white", mew=1.8, label="mediana por rango · catálogo")
    a.plot(B.css, B.css_cal, "o", color=RED, ms=9, label="mediana por rango · calibrado")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_aspect("equal")
    a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("CSS modelo físico (mm)")
    pc, pk, bc, bk = R["punto_catalogo"], R["punto_calibrado"], R["bins_catalogo"], R["bins_calibrado"]
    a.set_title(f"A · Paridad · {pc['n']} plomadas con una chancadora sola en carga\n"
                f"catálogo: sesgo {pc['sesgo']:+.1f} mm · calibrado por plomada: MAE {pk['mae']:.1f} mm\n"
                f"calibrado por rango: MAE {bk['mae']:.1f} mm, r {bk['r']:.2f}", loc="left")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=8, loc="lower right")
    a = ax[1]; cs = np.linspace(10, 30, 100)
    for cr, col in [(1, C1), (2, C2)]:
        d = X[X.cr == cr]; a.scatter(d.css, d.E, s=12, color=col, alpha=.35, label=f"CR00{cr} (n={len(d)})")
    a.plot(B.css, B.E, "o", color=INK, ms=8, label="mediana por rango")
    c, p = R["catalogo"], R["planta"]
    a.plot(cs, c["E16"] * (cs / 16) ** (-c["n"]), color=MUT, lw=2, ls="--", label=f"catálogo: E16 {c['E16']:.2f} kWh/t, n {c['n']:.2f}")
    a.plot(cs, p["E16"] * (cs / 16) ** (-p["n"]), color=RED, lw=2.5, label=f"planta: E16 {p['E16']:.2f} kWh/t, n {p['n']:.2f}")
    a.set_ylim(0.3, 1.3); a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("energía específica (P − P0)/Q  (kWh/t)")
    a.set_title(f"B · La forma física se cumple (n {p['n']:.2f} planta vs {c['n']:.2f} catálogo),\npero el catálogo sobrestima la energía {100 * (c['E16'] / p['E16'] - 1):.0f} %", loc="left")
    a.legend(frameon=False, fontsize=8.5)
    return _guardar(fig, cfg, "06_paridad_css_fisico.png", "CSS plomada vs modelo físico de energía de la MP1250",
                    "E = (P − P0 vacío)/Q en 10–70 min tras cada plomada, solo con esa chancadora sola en carga (Q = retorno). "
                    "CSS físico = 16·(E/E16)^(−1/n). Por plomada no sirve como sensor (el exponente 1/n ≈ 2 amplifica el ruido); en promedio sí sigue la plomada.")
def camara_f13(K, RC, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.6), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    cs = np.linspace(12, 24, 50); bins = [0, 13.5, 14.5, 15.5, 16.5, 18, 21, 45]
    B = K.groupby(pd.cut(K.css, bins), observed=True).agg(css=("css", "median"), P80=("P80", "median"), f=("f13_cam", "median"), n=("css", "size")).reset_index(drop=True)
    cm, pm, fm = K.css.median(), K.P80.median(), K.f13_cam.median()
    a = ax[0]
    for cr, col in [(1, C1), (2, C2)]:
        d = K[K.cr == cr]; a.scatter(d.css, d.P80, s=16, color=col, alpha=.45, label=f"CR00{cr} (n={len(d)})")
    a.plot(B.css, B.P80, "o", color=INK, ms=8, label="mediana por rango")
    a.plot(cs, 1.35 * cs, color=MUT, ls="--", lw=2, label="literatura: P80 = 1.35·CSS")
    s = RC["dP80_dCSS"]["valor"]; a.plot(cs, F13["P80_16"] + F13["b"] * (cs - 16), color=RED, lw=2.5, label=f"calibrada: P80 = {F13['P80_16']:.1f} + {F13['b']:.2f}·(CSS−16)")
    a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("P80 del producto (mm, cámara retorno)"); a.legend(frameon=False, fontsize=8.5)
    a.set_title(f"A · Nivel correcto: P80/CSS {RC['P80_sobre_CSS']:.2f} (supuesto 1.35), Schuhmann m {RC['m_schuhmann']:.2f} (0.98)\n"
                f"pero el P80 sube {s:.2f} mm por mm de CSS, no 1.35", loc="left")
    a = ax[1]
    for cr, col in [(1, C1), (2, C2)]:
        d = K[K.cr == cr]; a.scatter(d.css, d.f13_cam, s=16, color=col, alpha=.45)
    a.plot(B.css, B.f, "o", color=INK, ms=8, label="cámara · mediana por rango")
    a.plot(cs, f13_literatura(cs), color=MUT, ls="--", lw=2, label=f"f13 literatura ({RC['df13_dCSS_modelo']:+.3f}/mm a 16 mm)")
    sf = RC["df13_dCSS_camara"]; a.plot(cs, f13(cs), color=RED, lw=2.5,
            label=f"f13 calibrada, en uso ({sf['valor']:+.3f}/mm, IC90 {sf['ic90'][0]:+.3f} a {sf['ic90'][1]:+.3f})")
    a.set_ylim(0.2, 0.9); a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("f13 = fracción > 12.7 mm del producto"); a.legend(frameon=False, fontsize=8.5)
    a.set_title(f"B · f13 medida {RC['f13_camara']:.2f} vs supuesta {RC['f13_modelo']:.2f}: mismo nivel,\n"
                f"sensibilidad al CSS ≈ 1/3 de la supuesta (igual que la pendiente de r en eventos)", loc="left")
    return _guardar(fig, cfg, "07_camara_f13.png", "Curva de producto de la MP1250 medida con la cámara del retorno (3220AI235)",
                    f"{RC['n']} plomadas desde may-26 (antes la cámara no representa el producto). Mediana 10–70 min tras cada plomada con esa chancadora sola en carga. "
                    "Pendientes con efecto fijo mes × chancadora; IC90 bootstrap.")
def _pts_modo(a, d):
    sube, baja = d.dh > 2, d.dh < -2; est = ~sube & ~baja
    a.scatter(d.css[est], d.gen[est], s=11, color=MUT, alpha=.5, label=f"horas reales: hopper estable ({int(est.sum())})")
    a.scatter(d.css[sube], d.gen[sube], s=13, color=RED, alpha=.75, label=f"horas reales: hopper sube > 2 %/h ({int(sube.sum())})")
    a.scatter(d.css[baja], d.gen[baja], s=13, color=C1, alpha=.75, label=f"horas reales: hopper baja > 2 %/h ({int(baja.sum())})")
def una_chancadora(C, Hm, ev, gen_med, cfg):
    from .circuito import cap_una
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.15)); [_sty(a) for a in ax]
    xs = np.linspace(12, 24, 100); eb = C.E_banda
    for a, (m, nom) in zip(ax, [(1, "CR001 sola"), (2, "CR002 sola")]):
        d = Hm[Hm.modo == m]; u = ev.get(nom, {})
        pc = C.par_cr[f"CR00{m}"]; cm = cap_una(C, xs, cr=m)
        a.fill_between(xs, cap_una(C, xs, cr=m, banda="p75"), cap_una(C, xs, cr=m, banda="p25"), color=INK, alpha=.12, label=f"pebble duro–blando (E16 {pc['E16_p75']:.2f}–{pc['E16_p25']:.2f} kWh/t)")
        a.plot(xs, cm, color=INK, lw=2.6, label=f"capacidad: SP {C.Pmax:.0f} kW, E16 {pc['E16']:.2f}, n {pc['n']:.2f} ({pc['origen']})")
        a.fill_between(xs, cm, 1500, color=RED, alpha=.06)
        a.text(12.2, 1440, "sobre la línea: el hopper se llena", color=RED, fontsize=9); a.text(12.2, 520, "bajo la línea: la chancadora alcanza", color=C1, fontsize=9)
        _pts_modo(a, d)
        a.axhline(gen_med, color=PUR, ls=":", lw=1.5); a.text(23.9, gen_med + 12, f"generado actual {gen_med:.0f} t/h", ha="right", color=PUR, fontsize=8.5)
        a.set_xlim(12, 24); a.set_ylim(500, 1500); a.set_xlabel("CSS de la chancadora en carga (mm, plomada vigente)"); a.set_ylabel("pebbles generados · balanza WIT018 (t/h)")
        a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper right")
        tx = f"{nom} · {u.get('horas', len(d))} h · capacidad a 16 mm {float(cap_una(C, 16.0, cr=m)):.0f} t/h"
        tx += f"\nacierto se llena / no se llena {u['acierto']:.0%}" if u else "\npocos datos"
        a.set_title(tx, loc="left")
    return _guardar(fig, cfg, "08_una_chancadora.png", "Operar con una sola chancadora: ¿cuánto pebble generado alcanza a chancar?",
                    f"Capacidad = (setpoint − {C.P0:.0f} kW en vacío) / (E16·(CSS/16)^−n), con E16 y n propios de cada chancadora (perfil de manto distinto). "
                    "Horas de los últimos 120 días con esa chancadora sola (la otra < 200 kW).")
def modos(C, Hm, ev, gen_med, cfg):
    from .circuito import cap_una
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.15)); [_sty(a) for a in ax]
    xs = np.linspace(12, 24, 100); eb = C.E_banda; ca, cb = cap_una(C, xs, cr=1), cap_una(C, xs, cr=2); c1 = np.minimum(ca, cb); c2 = ca + cb
    a = ax[0]
    a.fill_between(xs, 400, c1, color=C1, alpha=.10); a.fill_between(xs, c1, c2, color=YEL, alpha=.13); a.fill_between(xs, c2, 2600, color=RED, alpha=.10)
    a.plot(xs, ca, color=C1, lw=2.4, label="capacidad CR001 sola"); a.plot(xs, cb, color=C2, lw=2.4, label="capacidad CR002 sola")
    a.plot(xs, c2, color=INK, lw=2.4, ls="--", label="capacidad CR001 + CR002")
    a.fill_between(xs, cap_una(C, xs, cr=1, banda="p75") + cap_una(C, xs, cr=2, banda="p75"), cap_una(C, xs, cr=1, banda="p25") + cap_una(C, xs, cr=2, banda="p25"), color=INK, alpha=.10)
    a.text(23.8, 480, "1 chancadora alcanza", color=C1, fontsize=10, fontweight="bold", ha="right")
    a.text(23.8, 1250, "hacen falta 2 (o abrir CSS)", color="#8a6d00", fontsize=10, fontweight="bold", ha="right")
    a.text(12.3, 2050, "sobre el trip de faja: bajar fresca", color=RED, fontsize=10, fontweight="bold")
    trip = cfg["circuito"].get("trip_faja_pebbles_th", 1450)
    a.axhline(trip, color=RED, lw=1.8, ls="-."); a.text(12.2, trip + 25, f"trip faja de alimentación a pebbles {trip:.0f} t/h: límite real con 2 chancadoras", color=RED, fontsize=8.5)
    for m, col, nom in [(1, "#6fa8dc", "CR001 sola"), (2, "#f0a070", "CR002 sola"), (3, PUR, "ambas")]:
        d = Hm[Hm.modo == m]; a.scatter(d.css, d.gen, s=10, color=col, alpha=.55, label=f"horas reales · {nom} ({len(d)})")
    a.axhline(gen_med, color=PUR, ls=":", lw=1.5); a.text(23.9, gen_med + 20, f"generado actual {gen_med:.0f} t/h", ha="right", color=PUR, fontsize=8.5)
    a.set_xlim(12, 24); a.set_ylim(400, 2600); a.set_xlabel("CSS (mm) · con ambas, promedio de las dos"); a.set_ylabel("pebbles generados · balanza WIT018 (t/h)")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper right")
    a.set_title(f"A · Mapa de decisión: modo según pebble generado y CSS\n(setpoint {C.Pmax:.0f} kW, banda = pebble duro–blando)", loc="left")
    a = ax[1]; d = Hm[Hm.modo == 3].copy()
    d["cap"] = cap_una(C, d.css1, cr=1) + cap_una(C, d.css2, cr=2); util = float((d.ret / d.cap).median()) if len(d) else float("nan")
    lim = (400, 2000); a.plot(lim, lim, color=MUT, lw=1, ls=":", label="retorno = generado")
    sube, baja = d.dh > 2, d.dh < -2; est = ~sube & ~baja
    for m_, col, lab in [(est, MUT, "hopper estable"), (sube, RED, "hopper sube > 2 %/h"), (baja, C1, "hopper baja > 2 %/h")]:
        a.scatter(d.gen[m_], d.ret[m_], s=16, color=col, alpha=.75, label=f"{lab} ({int(m_.sum())})")
    a.scatter(d.gen, d.cap, s=12, marker="_", color=INK, alpha=.8, label="capacidad de las 2 en esa hora")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel("pebbles generados · balanza WIT018 (t/h)"); a.set_ylabel("retorno chancado · balanza WIT148 (t/h)")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper left")
    a.set_title(f"B · Con ambas ({len(d)} h reales): sobra capacidad, operan al {util:.0%} de ella;\n"
                f"el nivel del hopper lo mueve el control, no la capacidad", loc="left")
    return _guardar(fig, cfg, "09_modos_operacion.png", "Modo de operación del chancado de pebbles: 1 chancadora (CR001 o CR002) o 2",
                    "Con ambas, el producto se mezcla y r usa la f13 ponderada; la capacidad es la suma. En la práctica, con 2 chancadoras el límite lo pone la faja de alimentación a pebbles (trip 1 450 t/h), no el chancado.")
def potencia(RE, DE, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2), facecolor=BG, gridspec_kw=dict(wspace=.25)); [_sty(a) for a in ax]
    cs = np.linspace(12, 24, 60); a = ax[0]
    for cr, col in [(1, C1), (2, C2)]:
        d = DE[DE.cr == cr]; a.scatter(d.css + np.random.default_rng(cr).uniform(-.15, .15, len(d)), d.E, s=12, color=col, alpha=.45, label=f"CR00{cr} ({len(d)} h)")
    for cr, col in [("CR001", C1), ("CR002", C2)]:
        p = RE["por_chancadora"][cr]; a.plot(cs, p["E16"] * (cs / 16) ** (-p["n"]), color=col, lw=2.8, label=f"{cr}: E16 {p['E16']:.2f}, n {p['n']:.2f} (IC {p['ic_n'][0]:.2f}–{p['ic_n'][1]:.2f})")
    a.plot(cs, 0.83 * (cs / 16) ** (-0.45), color=MUT, lw=2, ls="--", label="catálogo: E16 0.83, n 0.45")
    p = RE["pruebas"]; txt = " · ".join(f"{k}: {v['valor']:+.3f} (IC90 {v['ic90'][0]:+.3f} a {v['ic90'][1]:+.3f})" for k, v in p.items())
    a.set_ylim(0.4, 1.3); a.set_xlabel("CSS (mm)"); a.set_ylabel(f"energía específica (P − {cfg['setting']['P0_kw']:.0f} kW)/Q (kWh/t)"); a.legend(frameon=False, fontsize=8.3)
    a.set_title("A · E = E16·(CSS/16)^−n · c(pebble), por chancadora\nCR001 gana más al abrir CSS que CR002 (perfil de manto distinto)", loc="left")
    a = ax[1]
    ok = DE.cap_vivo.notna(); lim = (500, 1300)
    a.plot(lim, lim, color=INK, lw=1); a.fill_between(lim, [l * .9 for l in lim], [l * 1.1 for l in lim], color=GRN, alpha=.10, label="±10 %")
    a.scatter(DE.Q, DE.cap_fijo, s=11, color=MUT, alpha=.45, label=f"E16 fijo: error {RE['cap_error_fijo']['mae']:.1%}")
    a.scatter(DE.Q[ok], DE.cap_vivo[ok], s=12, color=RED, alpha=.55, label=f"E16 vivo ({RE['cap_error_vivo']['ventana']} previas): error {RE['cap_error_vivo']['mae']:.1%}")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel("tonelaje real de la chancadora a boca llena (t/h)"); a.set_ylabel("capacidad predicha = (P − P0)/E (t/h)")
    a.legend(frameon=False, fontsize=8.3, loc="upper left"); a.set_title("B · Capacidad predicha vs real\nla energía de las últimas 24 h mejora el pronóstico", loc="left")
    a = ax[2]
    w = (DE.E * (DE.css / 16) ** RE["n"]).resample("W").median()
    a.plot(w.index, w.values, "o-", color=INK, lw=2, label="E16 semanal (competencia del pebble)")
    a.axhline(RE["E16"], color=RED, ls=":", lw=1.5, label=f"mediana {RE['E16']:.2f}")
    a.fill_between(w.index, RE["E16_p25"], RE["E16_p75"], color=INK, alpha=.08, label="p25–p75 horario")
    if "fP80" in DE:
        b = a.twinx(); f = DE.fP80.resample("W").median(); b.plot(f.index, f.values, color=C2, lw=1.8, alpha=.8, label="P80 alimentación (cámara)"); b.set_ylabel("P80 alimentación pebble (mm)", color=C2)
        b.spines["top"].set_visible(False)
    a.set_ylabel("E16 (kWh/t)"); a.legend(frameon=False, fontsize=8.3, loc="upper left"); a.xaxis.set_major_formatter(mdt.DateFormatter("%d-%b"))
    a.set_title("C · La competencia del pebble cambia semana a semana (±12 %)\nAxb no la explica; el tamaño de alimentación sí en parte", loc="left")
    return _guardar(fig, cfg, "10_potencia_capacidad.png", f"Modelo de potencia de la MP1250: P = {cfg['setting']['P0_kw']:.0f} kW (vacío) + E(CSS, pebble)·Q  →  capacidad = (setpoint − {cfg['setting']['P0_kw']:.0f})/E",
                    f"{RE['horas']} horas de una chancadora sola a boca llena (P > 750 kW, hopper > 55 %) desde {RE['desde'][:10]}; n con efecto fijo por mes. Efectos en ln E: {txt}.")
def taza(Z, RT, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    bins = [-1, 10, 25, 40, 55, 70, 110]; mid = [5, 17.5, 32.5, 47.5, 62.5, 85]
    for cr, col in [(1, C1), (2, C2)]:
        z = Z[(Z.cr == cr) & Z.css.between(14.5, 16.5)]; g = z.groupby(pd.cut(z.lv, bins), observed=False)
        m = g.median(numeric_only=True); ok = g.size() >= 50; x = np.array(mid)[ok.values]
        ax[0].plot(x, m.P[ok], "o-", color=col, lw=2.4, label=f"CR00{cr}")
        ax[1].plot(x, m.E[ok], "o-", color=col, lw=2.4, label=f"E CR00{cr}")
        b = ax[1].twinx() if cr == 1 else b
        b.plot(x, m.Q[ok], "s--", color=col, lw=1.6, alpha=.7, label=f"Q CR00{cr}")
        if "pP80" in m:
            ax[2].plot(x, m.pP80[ok], "o-", color=col, lw=2.4, label=f"CR00{cr}")
    a = ax[0]; a.set_xlabel("nivel de la taza (%) · LIT505 / LIT705"); a.set_ylabel("potencia (kW)"); a.legend(frameon=False)
    a.set_title("A · La potencia sube con la carga en la taza\n(CSS 14.5–16.5 mm, una chancadora sola)", loc="left")
    a = ax[1]; a.set_xlabel("nivel de la taza (%)"); a.set_ylabel("energía específica E (kWh/t) · línea continua"); b.set_ylabel("tonelaje Q (t/h) · línea punteada")
    b.spines["top"].set_visible(False); a.legend(frameon=False, loc="upper left"); b.legend(frameon=False, loc="lower right")
    r1, r2 = RT.get("CR001", {}), RT.get("CR002", {})
    a.set_title(f"B · El tonelaje lo pone el feeder; la taza llena sube los kWh/t\n"
                f"E +{100*(np.exp(r1.get('gamma_por_10pct', 0))-1):.0f} % (CR001) / +{100*(np.exp(r2.get('gamma_por_10pct', 0))-1):.0f} % (CR002) por cada 10 % de nivel (hasta 40 %)", loc="left")
    a = ax[2]; a.set_xlabel("nivel de la taza (%)"); a.set_ylabel("P80 del producto (mm, cámara retorno)"); a.legend(frameon=False)
    a.set_title("C · Taza llena: CR001 da producto más fino;\nCR002 no (perfil de manto distinto)", loc="left")
    return _guardar(fig, cfg, "11_taza_potencia.png", "Potencia de la MP1250: feeder → nivel de taza → kW",
                    "P = P0 + Q·E; E = E16·(CSS/16)^−n·exp(γ·nivel)·c(pebble). Medianas a 5 min desde may-26 con una chancadora sola; n y γ con efecto fijo por mes.")
def regimenes(ZR, RR, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    cols = {"hambrienta": C1, "transición": YEL, "boca llena": RED, "taza saturada": PUR}
    for a, cr in zip(ax[:2], (1, 2)):
        z = ZR[ZR.cr == cr].sample(min(4000, (ZR.cr == cr).sum()), random_state=0)
        for nom, col in cols.items():
            x = z[z.reg == nom]; f = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == nom)["fraccion"]
            if len(x):
                a.scatter(x.Q, x.P, s=6, color=col, alpha=.35, label=f"{nom} ({f:.0%} del tiempo)")
        a.axhline(z.SP.median(), color=INK, ls=":", lw=1.5); a.text(1290, z.SP.median() + 8, f"setpoint {z.SP.median():.0f} kW", ha="right", fontsize=8.5)
        q = np.linspace(400, 1300, 10); a.plot(q, cfg["setting"]["P0_kw"] + 0.55 * q, color=C1, lw=1.5, ls="--", label="hambrienta: P ≈ P0 + 0.55·Q")
        a.set_xlim(400, 1300); a.set_ylim(200, 1000); a.set_xlabel("tonelaje de la chancadora (t/h, retorno WIT148 con ella sola)"); a.set_ylabel("potencia (kW)")
        a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="lower right")
        bl = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == "boca llena"); hb = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == "hambrienta")
        a.set_title(f"{'A' if cr == 1 else 'B'} · CR00{cr} · boca llena: P − SP {bl['P_menos_SP']:+.0f} kW, r(P,Q) {bl['r_P_Q']:.2f}\n"
                    f"hambrienta: P − SP {hb['P_menos_SP']:+.0f} kW, r(Q,feeder) {hb['r_Q_feeder']:.2f}", loc="left")
    a = ax[2]; x = np.arange(4); w = .38
    for i, (cr, col) in enumerate([(1, C1), (2, C2)]):
        e = [next(r for r in RR[f"CR00{cr}"] if r["regimen"] == n).get("E", np.nan) for n in cols]
        a.bar(x + (i - .5) * w, e, w, color=col, alpha=.85, label=f"CR00{cr}")
        for xi, v in zip(x, e):
            if np.isfinite(v): a.text(xi + (i - .5) * w, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(x); a.set_xticklabels(list(cols)); a.set_ylabel("energía específica (kWh/t)"); a.legend(frameon=False)
    a.set_title("C · Los kWh/t los fija el régimen: la misma chancadora gasta\n~35–40 % más por tonelada a boca llena que hambrienta", loc="left")
    return _guardar(fig, cfg, "12_regimenes.png", "Dos regímenes de la MP1250: hambrienta (manda el feeder) y boca llena (manda la potencia)",
                    "Régimen por nivel de taza (LIT505/LIT705): hambrienta < 10 %, transición 10–40 %, boca llena 40–85 %, saturada > 85 %. 5 min, una chancadora sola, desde may-26. "
                    "Tonelaje por chancadora = retorno WIT148 (no hay balanza entre hopper y chancadoras).")
def timeline_css(P, T, est, cfg, desde=None, cambios=None):
    from .css_linea import maniobras, css_camara, soft, PULSOS_RUTINA_MAX
    SS = {cr: soft(P, T, cfg, cr, cambios) for cr in (1, 2)}
    T = T.loc[desde:] if desde is not None else T
    t0, t1 = T.index.min(), T.index.max(); SS = {k: v.loc[t0:] for k, v in SS.items()}
    fig, ax = plt.subplots(3, 1, figsize=(16, 11.5), facecolor=BG, sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1, 1.3], hspace=.2)); [_sty(a) for a in ax]
    a = ax[0]
    for cr, col in [(1, C1), (2, C2)]:
        S = SS[cr]; nm = f"CR00{cr}"
        a.fill_between(S.index, (S.css - S.banda), (S.css + S.banda), color=col, alpha=.14, lw=0, step="post")
        a.step(S.index, S.css, where="post", color=col, lw=2.6, label=f"{nm} · soft sensor CSS (0 = parada)")
        par = S.parada.astype(int).diff().fillna(S.parada.iloc[0]).ne(0).cumsum()
        for _, blk in S[S.parada].groupby(par[S.parada]):
            a.axvspan(blk.index.min(), blk.index.max(), ymin=0, ymax=.06 if cr == 1 else .12, color=col, alpha=.35, lw=0)
            a.text(blk.index.min() + (blk.index.max() - blk.index.min()) / 2, 1.2 if cr == 1 else 2.5, f"{nm} PARADA → CSS = 0  (última plomada {S.plomada.iloc[-1]:.1f} mm)", ha="center", color=col, fontsize=9, fontweight="bold")
        w = P[(P.cr == cr) & (P.ts >= t0) & (P.ts <= t1)]
        wm = w[w.fuente == "manual"]
        for _, r in wm.iterrows():
            if r.ts != r.ts_registro and r.ts_registro >= t0:
                a.annotate("", xy=(r.ts, r.css), xytext=(r.ts_registro, r.css), arrowprops=dict(arrowstyle="->", color=col, lw=1, alpha=.6, ls="--"))
                a.scatter([r.ts_registro], [r.css], marker="s", s=28, facecolor="none", edgecolor=col, alpha=.6, zorder=4)
        a.scatter(wm.ts, wm.css, marker="s", s=70, color=col, edgecolor=INK, zorder=5, label=f"{nm} plomada Metalurgia (alineada; □ vacío = hora de registro)")
        a.scatter(w.ts[w.fuente != "manual"], w.css[w.fuente != "manual"], marker="o", s=70, color="white", edgecolor=col, lw=2, zorder=5, label=f"{nm} plomada WhatsApp")
    ok = (T.p1 > cfg["eventos"]["en_carga_kw"]) & ~(T.p2.fillna(0) >= cfg["eventos"].get("parada_kw", 200))
    cam = css_camara(T.pP80.where(ok).rolling("60min", min_periods=30).median(), 1)
    a.plot(cam.index, cam.values, color=C1, lw=.9, alpha=.45, ls=":", label="CR001 · CSS implícito cámara (referencia, ±4 mm)")
    M = maniobras(T.pul1); M = M[M.pulsos.abs() <= PULSOS_RUTINA_MAX]
    pl = P[P.cr == 1].ts
    for _, m in M.iterrows():
        conf = (pl > m.t1).any() and (pl[pl > m.t1].min() - m.t1) < pd.Timedelta("12h")
        cc = MUT if conf else RED
        for aa in ax:
            aa.axvline(m.t0, color=cc, lw=1.2, ls=":")
        a.text(m.t0, 25.6, f" {m.pulsos:+.0f} p" + ("" if conf else "\n sin plomada"), color=cc, fontsize=8.5, va="top")
    a.set_ylim(0, 26); a.set_ylabel("CSS (mm)"); a.legend(frameon=True, facecolor=BG, edgecolor="none", fontsize=7.6, loc="center left", ncol=2, bbox_to_anchor=(0, .38))
    txt = " · ".join((f"{e['cr']}: PARADA (CSS 0; última plomada {e.get('css_ultima_plomada', 0):.1f})" if e.get("estado") == "parada"
                      else f"{e['cr']}: {e['css']:.1f} ± {e['banda_mm']:.1f} mm ({e['estado']}, {e['edad_h']:.0f} h)") for e in est if e.get("css") is not None)
    a.set_title(f"A · Soft sensor de CSS — ahora: {txt}", loc="left")
    a = ax[1]
    a.step(T.index, T.pul1, where="post", color=INK, lw=1.8); a.set_ylabel("contador taza CR001\n(pulsos)")
    a.set_title("B · Contador de pulsos de la taza CR001 (3220CSS002) — ~−4 pulsos/turno = compensación del desgaste; no se suma al CSS", loc="left")
    a = ax[2]
    h = T.resample("10min").median(); p2 = h.p2.fillna(0)
    a.plot(h.index, h.p1, color=C1, lw=1.6, label="potencia CR001 (kW)")
    a.plot(h.index, p2.where(p2 >= cfg["eventos"].get("parada_kw", 200)), color=C2, lw=1.6, label="potencia CR002 (kW)")
    if (p2 < cfg["eventos"].get("parada_kw", 200)).all():
        a.text(.5, .12, "CR002 parada todo el período (0 kW / sin dato)", transform=a.transAxes, ha="center", color=C2, fontsize=10, fontweight="bold")
    a.set_ylabel("potencia (kW)"); a.set_ylim(0, 1000)
    b = a.twinx(); b.plot(h.index, h.pP80.where(ok.resample("10min").mean() > .8), color=PUR, lw=1.6, label="P80 producto (cámara, mm)"); b.set_ylabel("P80 producto (mm)", color=PUR); b.set_ylim(10, 35)
    b.spines["top"].set_visible(False)
    a.legend(frameon=False, fontsize=8, loc="lower left"); b.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("C · Operación: potencia y P80 del producto (con CR001 sola en carga)", loc="left")
    a.xaxis.set_major_formatter(mdt.DateFormatter("%d-%b %H:%M", tz=T.index.tz)); a.set_xlim(t0, t1)
    return _guardar(fig, cfg, "13_timeline_css.png", f"Soft sensor de CSS · chancadoras de pebbles · {t0:%d-%b %H:%M} → {t1:%d-%b %H:%M}",
                    "CSS = última plomada alineada (WhatsApp › tras maniobra del turno › inicio de turno); 0 si la chancadora está parada. "
                    "Banda = error medido de la última plomada vs la siguiente (CR001 ±1.1/1.7/4.2 · CR002 ±1.4/3.0/4.0 mm a <12 h/12–48 h/>48 h). Rojo: maniobra sin plomada en las 12 h siguientes.")
"""Gráficos del proyecto (PNG en salida/)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdt
from .setting import f13, f13_literatura, F13
BG, INK, MUT = "#fcfcfb", "#2b2b2b", "#7a7a7a"
C1, C2, RED, GRN, PUR, YEL = "#2a78d6", "#e0662e", "#c73b3b", "#2f9e6e", "#7b3fa0", "#c9a227"
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "text.color": INK, "axes.labelcolor": INK})
def _sty(a):
    a.set_facecolor(BG); [a.spines[s].set_visible(False) for s in ["top", "right"]]
    for s in ["left", "bottom"]:
        a.spines[s].set_color("#bbb")
    a.grid(alpha=.22); a.tick_params(colors=MUT)
def _guardar(fig, cfg, nombre, titulo, pie=None):
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14, fontweight="bold")
    if pie:
        fig.text(0.01, 0.005, pie, fontsize=8.3, color=MUT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    ruta = os.path.join(cfg["_salida"], nombre); fig.savefig(ruta, dpi=120, facecolor=BG); plt.close(fig)
    return ruta
def recirculacion(E, R, perfil, cfg):
    V = E[E.valido]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]
    a.hist(V.r.clip(-0.2, 0.6), bins=50, color=C1, alpha=.8)
    a.axvline(R["total"]["r"], color=RED, lw=2); a.axvspan(*R["total"]["ic90"], color=RED, alpha=.15)
    a.set_xlabel("r = Δ generado / Δ retorno (por evento)"); a.set_ylabel("eventos")
    a.set_title(f"A · r por evento: mediana {R['total']['r']:.3f} (IC90 {R['total']['ic90'][0]:.3f}–{R['total']['ic90'][1]:.3f})\n"
                f"{R['total']['n']} paradas/arranques válidos", loc="left")
    a = ax[1]
    labs = ["total", "SAG1", "SAG2", "parada", "arranque"]; cols = [INK, C1, C2, MUT, MUT]
    for i, (l, c) in enumerate(zip(labs, cols)):
        v = R[l]; a.bar(i, v["r"], color=c, alpha=.85)
        a.plot([i, i], v["ic90"], color=INK, lw=1.5); a.text(i, v["ic90"][1] + .004, f"{v['r']:.3f}\nn={v['n']}", ha="center", fontsize=8.5)
    a.set_xticks(range(5)); a.set_xticklabels(labs); a.set_ylabel("r (mediana, IC90)"); a.set_ylim(0, max(R[l]["ic90"][1] for l in labs) * 1.3)
    a.set_title("B · Por línea y tipo de evento", loc="left")
    a = ax[2]
    t = np.array(perfil["tau"]); a.fill_between(t, perfil["q25"], perfil["q75"], color=C1, alpha=.15, label="p25–p75")
    a.plot(t, perfil["mediana"], color=C1, lw=2.5, label="mediana"); a.axvline(0, color=MUT, ls=":")
    a.axhline(1, color=MUT, ls=":"); a.set_ylim(-0.3, max(1.4, np.nanmax(perfil["q75"]) * 1.05))
    a.set_xlabel("minutos desde la parada/arranque"); a.set_ylabel("respuesta normalizada del generado")
    a.set_title(f"C · Tránsito por el SAG ({perfil['n']} eventos)\n50 % a {perfil['t50_min']:.0f} min · sobrepaso ×{perfil['sobrepaso']:.1f} a {perfil['pico_min']:.0f} min · "
                f"estable desde {perfil['estable_min']:.0f} min", loc="left"); a.legend(frameon=False, fontsize=8.5)
    ev = cfg["eventos"]
    return _guardar(fig, cfg, "01_recirculacion.png", "Recirculación del producto chancado (r) medida con paradas y arranques del chancado",
                    f"Ventanas: antes {ev['pre']} min, después {ev['post']} min. Válido: ambos SAG > {ev['fresca_min']} t/h, Δ fresca < {ev['max_dfresca']} t/h, Δ retorno > {ev['min_dret']} t/h. "
                    f"Peso SAG a 45 min: SAG1 {R['peso_SAG_45min_t']['SAG1']:+.0f} t, SAG2 {R['peso_SAG_45min_t']['SAG2']:+.0f} t (lo no recirculado sale por el under).")
def setting(S, V, P, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]
    b = pd.DataFrame(S["por_css"])
    if len(b):
        a.plot(b.css, b.r, "o", color=INK, ms=8, label="mediana de eventos por rango de CSS")
        for _, x in b.iterrows():
            a.text(x.css, x.r + .006, f"n={x.n}", ha="center", fontsize=8)
    cs = np.linspace(11, 24, 100)
    for nombre, col in [("total", RED), ("SAG1", C1), ("SAG2", C2)]:
        k = S[f"k_{nombre}"]["k"]; a.plot(cs, k * f13(cs), color=col, lw=2, ls="-" if nombre == "total" else "--", label=f"r = {k:.3f}·f13(CSS) · {nombre}")
    a.set_xlabel("CSS de la chancadora en carga (mm, plomada vigente)"); a.set_ylabel("r"); a.legend(frameon=False, fontsize=8.2); a.set_ylim(0, .35)
    pm = S["pendiente_medida_por_mm"]
    a.set_title(f"A · r vs setting: física {S['pendiente_fisica_por_mm_a_16']:+.4f}/mm · medida {pm['valor']:+.4f}/mm\n"
                f"(IC90 {pm['ic90'][0]:+.4f} a {pm['ic90'][1]:+.4f}; modelo dentro del IC)", loc="left")
    a = ax[1]
    pp = pd.DataFrame(S["por_periodo"])
    cols = [RED if "72" in str(p) else C1 for p in pp.periodo]
    a.bar(pp.periodo, pp.r, color=cols); [a.text(i, v + .004, f"{v:.3f}\nn={n}", ha="center", fontsize=8.5) for i, (v, n) in enumerate(zip(pp.r, pp.n))]
    a.set_ylabel("r (mediana)"); a.set_ylim(0, pp.r.max() * 1.35); a.tick_params(axis="x", labelsize=8.5)
    a.set_title("B · r por estado de parrillas/liners del SAG1\n(k no es constante: recalibrar tras cada cambio)", loc="left")
    a = ax[2]
    ult = P[P.ts >= P.ts.max() - pd.Timedelta(days=120)]
    for cr, col in [(1, C1), (2, C2)]:
        d = ult[ult.cr == cr]; a.step(d.ts, d.css, where="post", color=col, lw=1.8, label=f"CR00{cr}"); a.plot(d.ts, d.css, "o", color=col, ms=3.5)
    a.set_ylabel("CSS (mm)"); a.xaxis.set_major_formatter(mdt.DateFormatter("%d-%b")); a.legend(frameon=False)
    a.set_title(f"C · Plomadas últimos 120 días ({len(ult)} registros; manual + WhatsApp)", loc="left")
    return _guardar(fig, cfg, "02_r_vs_setting.png", "Recirculación asociada al setting de las chancadoras MP1250",
                    f"f13 = 1 − 0.8·(12.7/P80)^{F13['m']:.2f}, P80 = {F13['P80_16']:.1f} + {F13['b']:.2f}·(CSS−16) ({F13['origen']}): fracción del producto > 13 mm (zaranda). "
                    "Con dos chancadoras, f13 ponderada por potencia neta (P − P0).")
def sensibilidad(T, S, cfg):
    fig, a = plt.subplots(figsize=(13, 6.5), facecolor=BG); _sty(a)
    if T is None or T.empty:
        a.text(.5, .5, "sin datos suficientes", ha="center"); return _guardar(fig, cfg, "03_sensibilidad_axb_granulometria.png", "Sensibilidad")
    nombres = {"axb": "Axb alineado", "m1_1": "finos −1″ SAG1", "c13_1": "intermedios 1–3″ SAG1", "g3_1": "gruesos +3″ SAG1",
               "m1_2": "finos −1″ SAG2", "c13_2": "intermedios 1–3″ SAG2", "g3_2": "gruesos +3″ SAG2"}
    T = T.reset_index(drop=True)
    for i, x in T.iterrows():
        col = C1 if "SAG1" in x.y else (C2 if "SAG2" in x.y else INK)
        a.plot([x.lo, x.hi], [i, i], color=col, lw=3, alpha=.55); a.plot(x.dr, i, "o", color=col, ms=8)
        a.text(max(x.hi, 0) + .005, i, f"{x.dr:+.3f}  (n={x.n}, P10–P90 {x.P10:.1f}–{x.P90:.1f})", va="center", fontsize=8.2)
    k = S["k_total"]["k"]; ref_css = float(k * (f13(20) - f13(13)))
    a.axvspan(0, ref_css, color=GRN, alpha=.08); a.text(ref_css - .002, -0.95, f"banda verde = efecto del setting 13→20 mm ({ref_css:+.3f})", color=GRN, fontsize=8.5, ha="right"); a.set_ylim(-1.3, len(T) - .5)
    a.set_yticks(range(len(T))); a.set_yticklabels([f"{nombres.get(x.x, x.x)} → {x.y}" for _, x in T.iterrows()])
    a.axvline(0, color="#999"); a.set_xlabel("cambio de r entre P10 y P90 de la variable (IC90, efecto fijo por período)"); a.set_xlim(-0.12, 0.16)
    a.set_title("¿Axb, intermedios o gruesos cambian r? Si el efecto es pequeño y sin signo consistente entre líneas → solo monitoreo", loc="left")
    return _guardar(fig, cfg, "03_sensibilidad_axb_granulometria.png", "Sensibilidad de la recirculación al mineral y a la granulometría de alimentación")
def hopper(H, X, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]; a.plot(X.pred, X.dH, ".", color=C1, alpha=.25, ms=3); lim = [X.dH.quantile(.01), X.dH.quantile(.99)]
    a.plot(lim, lim, color=RED); a.set_xlabel("dH predicho (%/h)"); a.set_ylabel("dH medido (%/h)")
    a.set_title(f"A · dH/dt = {H['a']:.4f}·generado − {H['b']:.4f}·retorno   (R² {H['r2']:.2f}, {H['n_h']} h)", loc="left")
    a = ax[1]; x = X.gen_T - X.ret_T; a.plot(x, X.dH, ".", color=MUT, alpha=.25, ms=3)
    xs = np.linspace(x.quantile(.01), x.quantile(.99), 10); a.plot(xs, xs / H["kh_t_por_pct"], color=RED, lw=2)
    a.set_xlabel("generado − retorno (t/h)"); a.set_ylabel("dH (%/h)")
    a.set_title(f"B · Inventario: {H['kh_t_por_pct']:.1f} t por 1 % de hopper", loc="left")
    return _guardar(fig, cfg, "04_balance_hopper.png", "Balance del hopper de pebbles")
def circuito(C, G0, gen_med, cfg, pts=None):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6), facecolor=BG); [_sty(a) for a in ax]
    a = ax[0]; cs = np.linspace(10, 24, 200)
    for g, col in [(G0 * .85, "#9ecae1"), (G0, C1), (G0 * 1.15, "#08519c")]:
        a.plot(cs, g / (1 - C.kbar * f13(cs)), color=col, lw=2.2, label=f"generado en régimen · G0 {g:.0f} t/h")
    a.plot(cs, C.qcap(cs), color=INK, lw=2.6, ls="--", label="capacidad 1 MP1250"); a.plot(cs, 2 * C.qcap(cs), color=GRN, lw=2.6, ls="--", label="capacidad 2 MP1250")
    a.set_xlabel("CSS (mm)"); a.set_ylabel("t/h"); a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_ylim(500, float(2 * C.qcap(24)) * 1.05)
    a.set_title(f"A · ¿Alcanza una chancadora? G0 actual {G0:.0f} t/h (generado {gen_med:.0f})\numbral 1 chancadora a 16 mm: G0 ≤ {C.umbral_G0(16):.0f} t/h", loc="left")
    a = ax[1]; a.grid(False)
    xs = np.arange(10, 24.01, .25); ys = np.arange(450, 1150.1, 10)
    Z = np.array([[C.estado(y, x)["dh"] for x in xs] for y in ys])
    im = a.contourf(xs, ys, Z, levels=[0, 1e-6, 5, 10, 15, 20, 30, 45], cmap="Reds", extend="max")
    fig.colorbar(im, ax=a, label="subida del hopper en régimen (%/h)")
    a.plot(xs, [C.umbral_G0(x) for x in xs], color=INK, lw=2.5, label="límite: G0 que soporta 1 chancadora")
    eb = getattr(C, "E_banda", None)
    if eb:
        from .circuito import umbral_con_energia
        a.fill_between(xs, umbral_con_energia(C, xs, eb["p75"]), umbral_con_energia(C, xs, eb["p25"]), color=INK, alpha=.12,
                       label=f"límite con pebble duro–blando (E16 p75 {eb['p75']:.2f} – p25 {eb['p25']:.2f} kWh/t)")
    if pts is not None and len(pts):
        sube = pts.dh > 5; baja = pts.dh < -5
        a.scatter(pts.css[~sube & ~baja], pts.g0[~sube & ~baja], s=9, color=MUT, alpha=.5, label=f"horas reales, hopper estable (n={int((~sube & ~baja).sum())})")
        a.scatter(pts.css[sube], pts.g0[sube], s=11, color=RED, alpha=.7, label=f"horas reales, hopper sube > 5 %/h (n={int(sube.sum())})")
        a.scatter(pts.css[baja], pts.g0[baja], s=11, color=C1, alpha=.7, label=f"horas reales, hopper baja > 5 %/h (n={int(baja.sum())})")
    a.axhline(G0, color=C1, ls=":", lw=1.5); a.text(23.8, G0 + 8, f"G0 actual {G0:.0f}", ha="right", fontsize=8.5, color=C1)
    a.set_xlim(10, 24); a.set_ylim(450, 1150); a.set_xlabel("CSS de la chancadora en carga (mm) · vale para CR001 o CR002")
    a.set_ylabel("G0 · pebble nuevo (t/h)"); a.legend(frameon=True, facecolor=BG, edgecolor="none", fontsize=7.5, loc="lower right")
    a.set_title("B · Una sola chancadora (CR001 o CR002): debajo de la línea el hopper\nse sostiene; encima se llena a la tasa del color", loc="left")
    a = ax[2]; th = cfg["circuito"]["umbral_hopper_arranque"]
    G0f = lambda t: G0 if t < 1 else G0 * 1.15
    runs = [("1 chancadora a 16 mm", lambda t, H, on: (True, 16.0, False, 16.0), None, RED),
            ("1 chancadora, abre a 20 mm a la 1.5 h", lambda t, H, on: (True, 20.0 if t >= 1.5 else 16.0, False, 16.0), None, C2),
            (f"2da a H ≥ {th} %, ambas a 13 mm, cascada", lambda t, H, on: (True, 13.0 if (on[2] or H >= th) else 16.0, on[2] or H >= th, 13.0), 58, GRN)]
    for lab, fn, hs, col in runs:
        o = C.simular(G0f, fn, horas=8, hsp=hs); a.plot(o["t"], o["H"], color=col, lw=2.3, label=lab)
    a.axhspan(82, 100, color=RED, alpha=.08); a.axvline(1, color=MUT, ls=":"); a.set_ylim(0, 100)
    a.set_xlabel("horas"); a.set_ylabel("nivel hopper (%)"); a.legend(frameon=False, fontsize=8.3, loc="lower right")
    a.set_title("C · Simulación: G0 sube 15 % a la hora 1", loc="left")
    return _guardar(fig, cfg, "05_circuito.png", "Modelo del circuito de pebbles: capacidad MP1250, setting y modo de operación",
                    f"k SAG1 {C.k1:.3f} · k SAG2 {C.k2:.3f} · reparto retorno SAG1 {C.s1:.2f} · hopper {C.kh:.1f} t/% · capacidad = mín(setpoint {C.Pmax:.0f} kW con E16 {C.E16:.2f} kWh/t, catálogo medio).")
def paridad_css(X, R, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.2), facecolor=BG, gridspec_kw=dict(wspace=.35)); [_sty(a) for a in ax]
    a = ax[0]; lim = (8, 36); xs = np.array(lim)
    a.fill_between(xs, xs - 2, xs + 2, color=GRN, alpha=.10, label="±2 mm")
    a.plot(xs, xs, color=INK, lw=1.2, label="recta 45°")
    a.scatter(X.css, X.css_fis.where(X.css_fis < lim[1]), s=12, color=MUT, alpha=.35, label="por plomada · catálogo")
    a.scatter(X.css, X.css_cal.where(X.css_cal < lim[1]), s=12, color=C1, alpha=.35, label="por plomada · calibrado a planta")
    B = pd.DataFrame(R["bins"])
    a.plot(B.css, B.css_fis, "s", color=INK, ms=9, mfc="white", mew=1.8, label="mediana por rango · catálogo")
    a.plot(B.css, B.css_cal, "o", color=RED, ms=9, label="mediana por rango · calibrado")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_aspect("equal")
    a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("CSS modelo físico (mm)")
    pc, pk, bc, bk = R["punto_catalogo"], R["punto_calibrado"], R["bins_catalogo"], R["bins_calibrado"]
    a.set_title(f"A · Paridad · {pc['n']} plomadas con una chancadora sola en carga\n"
                f"catálogo: sesgo {pc['sesgo']:+.1f} mm · calibrado por plomada: MAE {pk['mae']:.1f} mm\n"
                f"calibrado por rango: MAE {bk['mae']:.1f} mm, r {bk['r']:.2f}", loc="left")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=8, loc="lower right")
    a = ax[1]; cs = np.linspace(10, 30, 100)
    for cr, col in [(1, C1), (2, C2)]:
        d = X[X.cr == cr]; a.scatter(d.css, d.E, s=12, color=col, alpha=.35, label=f"CR00{cr} (n={len(d)})")
    a.plot(B.css, B.E, "o", color=INK, ms=8, label="mediana por rango")
    c, p = R["catalogo"], R["planta"]
    a.plot(cs, c["E16"] * (cs / 16) ** (-c["n"]), color=MUT, lw=2, ls="--", label=f"catálogo: E16 {c['E16']:.2f} kWh/t, n {c['n']:.2f}")
    a.plot(cs, p["E16"] * (cs / 16) ** (-p["n"]), color=RED, lw=2.5, label=f"planta: E16 {p['E16']:.2f} kWh/t, n {p['n']:.2f}")
    a.set_ylim(0.3, 1.3); a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("energía específica (P − P0)/Q  (kWh/t)")
    a.set_title(f"B · La forma física se cumple (n {p['n']:.2f} planta vs {c['n']:.2f} catálogo),\npero el catálogo sobrestima la energía {100 * (c['E16'] / p['E16'] - 1):.0f} %", loc="left")
    a.legend(frameon=False, fontsize=8.5)
    return _guardar(fig, cfg, "06_paridad_css_fisico.png", "CSS plomada vs modelo físico de energía de la MP1250",
                    "E = (P − P0 vacío)/Q en 10–70 min tras cada plomada, solo con esa chancadora sola en carga (Q = retorno). "
                    "CSS físico = 16·(E/E16)^(−1/n). Por plomada no sirve como sensor (el exponente 1/n ≈ 2 amplifica el ruido); en promedio sí sigue la plomada.")
def camara_f13(K, RC, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.6), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    cs = np.linspace(12, 24, 50); bins = [0, 13.5, 14.5, 15.5, 16.5, 18, 21, 45]
    B = K.groupby(pd.cut(K.css, bins), observed=True).agg(css=("css", "median"), P80=("P80", "median"), f=("f13_cam", "median"), n=("css", "size")).reset_index(drop=True)
    cm, pm, fm = K.css.median(), K.P80.median(), K.f13_cam.median()
    a = ax[0]
    for cr, col in [(1, C1), (2, C2)]:
        d = K[K.cr == cr]; a.scatter(d.css, d.P80, s=16, color=col, alpha=.45, label=f"CR00{cr} (n={len(d)})")
    a.plot(B.css, B.P80, "o", color=INK, ms=8, label="mediana por rango")
    a.plot(cs, 1.35 * cs, color=MUT, ls="--", lw=2, label="literatura: P80 = 1.35·CSS")
    s = RC["dP80_dCSS"]["valor"]; a.plot(cs, F13["P80_16"] + F13["b"] * (cs - 16), color=RED, lw=2.5, label=f"calibrada: P80 = {F13['P80_16']:.1f} + {F13['b']:.2f}·(CSS−16)")
    a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("P80 del producto (mm, cámara retorno)"); a.legend(frameon=False, fontsize=8.5)
    a.set_title(f"A · Nivel correcto: P80/CSS {RC['P80_sobre_CSS']:.2f} (supuesto 1.35), Schuhmann m {RC['m_schuhmann']:.2f} (0.98)\n"
                f"pero el P80 sube {s:.2f} mm por mm de CSS, no 1.35", loc="left")
    a = ax[1]
    for cr, col in [(1, C1), (2, C2)]:
        d = K[K.cr == cr]; a.scatter(d.css, d.f13_cam, s=16, color=col, alpha=.45)
    a.plot(B.css, B.f, "o", color=INK, ms=8, label="cámara · mediana por rango")
    a.plot(cs, f13_literatura(cs), color=MUT, ls="--", lw=2, label=f"f13 literatura ({RC['df13_dCSS_modelo']:+.3f}/mm a 16 mm)")
    sf = RC["df13_dCSS_camara"]; a.plot(cs, f13(cs), color=RED, lw=2.5,
            label=f"f13 calibrada, en uso ({sf['valor']:+.3f}/mm, IC90 {sf['ic90'][0]:+.3f} a {sf['ic90'][1]:+.3f})")
    a.set_ylim(0.2, 0.9); a.set_xlabel("CSS plomada (mm)"); a.set_ylabel("f13 = fracción > 12.7 mm del producto"); a.legend(frameon=False, fontsize=8.5)
    a.set_title(f"B · f13 medida {RC['f13_camara']:.2f} vs supuesta {RC['f13_modelo']:.2f}: mismo nivel,\n"
                f"sensibilidad al CSS ≈ 1/3 de la supuesta (igual que la pendiente de r en eventos)", loc="left")
    return _guardar(fig, cfg, "07_camara_f13.png", "Curva de producto de la MP1250 medida con la cámara del retorno (3220AI235)",
                    f"{RC['n']} plomadas desde may-26 (antes la cámara no representa el producto). Mediana 10–70 min tras cada plomada con esa chancadora sola en carga. "
                    "Pendientes con efecto fijo mes × chancadora; IC90 bootstrap.")
def _pts_modo(a, d):
    sube, baja = d.dh > 2, d.dh < -2; est = ~sube & ~baja
    a.scatter(d.css[est], d.gen[est], s=11, color=MUT, alpha=.5, label=f"horas reales: hopper estable ({int(est.sum())})")
    a.scatter(d.css[sube], d.gen[sube], s=13, color=RED, alpha=.75, label=f"horas reales: hopper sube > 2 %/h ({int(sube.sum())})")
    a.scatter(d.css[baja], d.gen[baja], s=13, color=C1, alpha=.75, label=f"horas reales: hopper baja > 2 %/h ({int(baja.sum())})")
def una_chancadora(C, Hm, ev, gen_med, cfg):
    from .circuito import cap_una
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.15)); [_sty(a) for a in ax]
    xs = np.linspace(12, 24, 100); eb = C.E_banda
    for a, (m, nom) in zip(ax, [(1, "CR001 sola"), (2, "CR002 sola")]):
        d = Hm[Hm.modo == m]; u = ev.get(nom, {})
        pc = C.par_cr[f"CR00{m}"]; cm = cap_una(C, xs, cr=m)
        a.fill_between(xs, cap_una(C, xs, cr=m, banda="p75"), cap_una(C, xs, cr=m, banda="p25"), color=INK, alpha=.12, label=f"pebble duro–blando (E16 {pc['E16_p75']:.2f}–{pc['E16_p25']:.2f} kWh/t)")
        a.plot(xs, cm, color=INK, lw=2.6, label=f"capacidad: SP {C.Pmax:.0f} kW, E16 {pc['E16']:.2f}, n {pc['n']:.2f} ({pc['origen']})")
        a.fill_between(xs, cm, 1500, color=RED, alpha=.06)
        a.text(12.2, 1440, "sobre la línea: el hopper se llena", color=RED, fontsize=9); a.text(12.2, 520, "bajo la línea: la chancadora alcanza", color=C1, fontsize=9)
        _pts_modo(a, d)
        a.axhline(gen_med, color=PUR, ls=":", lw=1.5); a.text(23.9, gen_med + 12, f"generado actual {gen_med:.0f} t/h", ha="right", color=PUR, fontsize=8.5)
        a.set_xlim(12, 24); a.set_ylim(500, 1500); a.set_xlabel("CSS de la chancadora en carga (mm, plomada vigente)"); a.set_ylabel("pebbles generados · balanza WIT018 (t/h)")
        a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper right")
        tx = f"{nom} · {u.get('horas', len(d))} h · capacidad a 16 mm {float(cap_una(C, 16.0, cr=m)):.0f} t/h"
        tx += f"\nacierto se llena / no se llena {u['acierto']:.0%}" if u else "\npocos datos"
        a.set_title(tx, loc="left")
    return _guardar(fig, cfg, "08_una_chancadora.png", "Operar con una sola chancadora: ¿cuánto pebble generado alcanza a chancar?",
                    f"Capacidad = (setpoint − {C.P0:.0f} kW en vacío) / (E16·(CSS/16)^−n), con E16 y n propios de cada chancadora (perfil de manto distinto). "
                    "Horas de los últimos 120 días con esa chancadora sola (la otra < 200 kW).")
def modos(C, Hm, ev, gen_med, cfg):
    from .circuito import cap_una
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.15)); [_sty(a) for a in ax]
    xs = np.linspace(12, 24, 100); eb = C.E_banda; ca, cb = cap_una(C, xs, cr=1), cap_una(C, xs, cr=2); c1 = np.minimum(ca, cb); c2 = ca + cb
    a = ax[0]
    a.fill_between(xs, 400, c1, color=C1, alpha=.10); a.fill_between(xs, c1, c2, color=YEL, alpha=.13); a.fill_between(xs, c2, 2600, color=RED, alpha=.10)
    a.plot(xs, ca, color=C1, lw=2.4, label="capacidad CR001 sola"); a.plot(xs, cb, color=C2, lw=2.4, label="capacidad CR002 sola")
    a.plot(xs, c2, color=INK, lw=2.4, ls="--", label="capacidad CR001 + CR002")
    a.fill_between(xs, cap_una(C, xs, cr=1, banda="p75") + cap_una(C, xs, cr=2, banda="p75"), cap_una(C, xs, cr=1, banda="p25") + cap_una(C, xs, cr=2, banda="p25"), color=INK, alpha=.10)
    a.text(23.8, 480, "1 chancadora alcanza", color=C1, fontsize=10, fontweight="bold", ha="right")
    a.text(23.8, 1250, "hacen falta 2 (o abrir CSS)", color="#8a6d00", fontsize=10, fontweight="bold", ha="right")
    a.text(12.3, 2050, "sobre el trip de faja: bajar fresca", color=RED, fontsize=10, fontweight="bold")
    trip = cfg["circuito"].get("trip_faja_pebbles_th", 1450)
    a.axhline(trip, color=RED, lw=1.8, ls="-."); a.text(12.2, trip + 25, f"trip faja de alimentación a pebbles {trip:.0f} t/h: límite real con 2 chancadoras", color=RED, fontsize=8.5)
    for m, col, nom in [(1, "#6fa8dc", "CR001 sola"), (2, "#f0a070", "CR002 sola"), (3, PUR, "ambas")]:
        d = Hm[Hm.modo == m]; a.scatter(d.css, d.gen, s=10, color=col, alpha=.55, label=f"horas reales · {nom} ({len(d)})")
    a.axhline(gen_med, color=PUR, ls=":", lw=1.5); a.text(23.9, gen_med + 20, f"generado actual {gen_med:.0f} t/h", ha="right", color=PUR, fontsize=8.5)
    a.set_xlim(12, 24); a.set_ylim(400, 2600); a.set_xlabel("CSS (mm) · con ambas, promedio de las dos"); a.set_ylabel("pebbles generados · balanza WIT018 (t/h)")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper right")
    a.set_title(f"A · Mapa de decisión: modo según pebble generado y CSS\n(setpoint {C.Pmax:.0f} kW, banda = pebble duro–blando)", loc="left")
    a = ax[1]; d = Hm[Hm.modo == 3].copy()
    d["cap"] = cap_una(C, d.css1, cr=1) + cap_una(C, d.css2, cr=2); util = float((d.ret / d.cap).median()) if len(d) else float("nan")
    lim = (400, 2000); a.plot(lim, lim, color=MUT, lw=1, ls=":", label="retorno = generado")
    sube, baja = d.dh > 2, d.dh < -2; est = ~sube & ~baja
    for m_, col, lab in [(est, MUT, "hopper estable"), (sube, RED, "hopper sube > 2 %/h"), (baja, C1, "hopper baja > 2 %/h")]:
        a.scatter(d.gen[m_], d.ret[m_], s=16, color=col, alpha=.75, label=f"{lab} ({int(m_.sum())})")
    a.scatter(d.gen, d.cap, s=12, marker="_", color=INK, alpha=.8, label="capacidad de las 2 en esa hora")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel("pebbles generados · balanza WIT018 (t/h)"); a.set_ylabel("retorno chancado · balanza WIT148 (t/h)")
    a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="upper left")
    a.set_title(f"B · Con ambas ({len(d)} h reales): sobra capacidad, operan al {util:.0%} de ella;\n"
                f"el nivel del hopper lo mueve el control, no la capacidad", loc="left")
    return _guardar(fig, cfg, "09_modos_operacion.png", "Modo de operación del chancado de pebbles: 1 chancadora (CR001 o CR002) o 2",
                    "Con ambas, el producto se mezcla y r usa la f13 ponderada; la capacidad es la suma. En la práctica, con 2 chancadoras el límite lo pone la faja de alimentación a pebbles (trip 1 450 t/h), no el chancado.")
def potencia(RE, DE, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2), facecolor=BG, gridspec_kw=dict(wspace=.25)); [_sty(a) for a in ax]
    cs = np.linspace(12, 24, 60); a = ax[0]
    for cr, col in [(1, C1), (2, C2)]:
        d = DE[DE.cr == cr]; a.scatter(d.css + np.random.default_rng(cr).uniform(-.15, .15, len(d)), d.E, s=12, color=col, alpha=.45, label=f"CR00{cr} ({len(d)} h)")
    for cr, col in [("CR001", C1), ("CR002", C2)]:
        p = RE["por_chancadora"][cr]; a.plot(cs, p["E16"] * (cs / 16) ** (-p["n"]), color=col, lw=2.8, label=f"{cr}: E16 {p['E16']:.2f}, n {p['n']:.2f} (IC {p['ic_n'][0]:.2f}–{p['ic_n'][1]:.2f})")
    a.plot(cs, 0.83 * (cs / 16) ** (-0.45), color=MUT, lw=2, ls="--", label="catálogo: E16 0.83, n 0.45")
    p = RE["pruebas"]; txt = " · ".join(f"{k}: {v['valor']:+.3f} (IC90 {v['ic90'][0]:+.3f} a {v['ic90'][1]:+.3f})" for k, v in p.items())
    a.set_ylim(0.4, 1.3); a.set_xlabel("CSS (mm)"); a.set_ylabel(f"energía específica (P − {cfg['setting']['P0_kw']:.0f} kW)/Q (kWh/t)"); a.legend(frameon=False, fontsize=8.3)
    a.set_title("A · E = E16·(CSS/16)^−n · c(pebble), por chancadora\nCR001 gana más al abrir CSS que CR002 (perfil de manto distinto)", loc="left")
    a = ax[1]
    ok = DE.cap_vivo.notna(); lim = (500, 1300)
    a.plot(lim, lim, color=INK, lw=1); a.fill_between(lim, [l * .9 for l in lim], [l * 1.1 for l in lim], color=GRN, alpha=.10, label="±10 %")
    a.scatter(DE.Q, DE.cap_fijo, s=11, color=MUT, alpha=.45, label=f"E16 fijo: error {RE['cap_error_fijo']['mae']:.1%}")
    a.scatter(DE.Q[ok], DE.cap_vivo[ok], s=12, color=RED, alpha=.55, label=f"E16 vivo ({RE['cap_error_vivo']['ventana']} previas): error {RE['cap_error_vivo']['mae']:.1%}")
    a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel("tonelaje real de la chancadora a boca llena (t/h)"); a.set_ylabel("capacidad predicha = (P − P0)/E (t/h)")
    a.legend(frameon=False, fontsize=8.3, loc="upper left"); a.set_title("B · Capacidad predicha vs real\nla energía de las últimas 24 h mejora el pronóstico", loc="left")
    a = ax[2]
    w = (DE.E * (DE.css / 16) ** RE["n"]).resample("W").median()
    a.plot(w.index, w.values, "o-", color=INK, lw=2, label="E16 semanal (competencia del pebble)")
    a.axhline(RE["E16"], color=RED, ls=":", lw=1.5, label=f"mediana {RE['E16']:.2f}")
    a.fill_between(w.index, RE["E16_p25"], RE["E16_p75"], color=INK, alpha=.08, label="p25–p75 horario")
    if "fP80" in DE:
        b = a.twinx(); f = DE.fP80.resample("W").median(); b.plot(f.index, f.values, color=C2, lw=1.8, alpha=.8, label="P80 alimentación (cámara)"); b.set_ylabel("P80 alimentación pebble (mm)", color=C2)
        b.spines["top"].set_visible(False)
    a.set_ylabel("E16 (kWh/t)"); a.legend(frameon=False, fontsize=8.3, loc="upper left"); a.xaxis.set_major_formatter(mdt.DateFormatter("%d-%b"))
    a.set_title("C · La competencia del pebble cambia semana a semana (±12 %)\nAxb no la explica; el tamaño de alimentación sí en parte", loc="left")
    return _guardar(fig, cfg, "10_potencia_capacidad.png", f"Modelo de potencia de la MP1250: P = {cfg['setting']['P0_kw']:.0f} kW (vacío) + E(CSS, pebble)·Q  →  capacidad = (setpoint − {cfg['setting']['P0_kw']:.0f})/E",
                    f"{RE['horas']} horas de una chancadora sola a boca llena (P > 750 kW, hopper > 55 %) desde {RE['desde'][:10]}; n con efecto fijo por mes. Efectos en ln E: {txt}.")
def taza(Z, RT, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    bins = [-1, 10, 25, 40, 55, 70, 110]; mid = [5, 17.5, 32.5, 47.5, 62.5, 85]
    for cr, col in [(1, C1), (2, C2)]:
        z = Z[(Z.cr == cr) & Z.css.between(14.5, 16.5)]; g = z.groupby(pd.cut(z.lv, bins), observed=False)
        m = g.median(numeric_only=True); ok = g.size() >= 50; x = np.array(mid)[ok.values]
        ax[0].plot(x, m.P[ok], "o-", color=col, lw=2.4, label=f"CR00{cr}")
        ax[1].plot(x, m.E[ok], "o-", color=col, lw=2.4, label=f"E CR00{cr}")
        b = ax[1].twinx() if cr == 1 else b
        b.plot(x, m.Q[ok], "s--", color=col, lw=1.6, alpha=.7, label=f"Q CR00{cr}")
        if "pP80" in m:
            ax[2].plot(x, m.pP80[ok], "o-", color=col, lw=2.4, label=f"CR00{cr}")
    a = ax[0]; a.set_xlabel("nivel de la taza (%) · LIT505 / LIT705"); a.set_ylabel("potencia (kW)"); a.legend(frameon=False)
    a.set_title("A · La potencia sube con la carga en la taza\n(CSS 14.5–16.5 mm, una chancadora sola)", loc="left")
    a = ax[1]; a.set_xlabel("nivel de la taza (%)"); a.set_ylabel("energía específica E (kWh/t) · línea continua"); b.set_ylabel("tonelaje Q (t/h) · línea punteada")
    b.spines["top"].set_visible(False); a.legend(frameon=False, loc="upper left"); b.legend(frameon=False, loc="lower right")
    r1, r2 = RT.get("CR001", {}), RT.get("CR002", {})
    a.set_title(f"B · El tonelaje lo pone el feeder; la taza llena sube los kWh/t\n"
                f"E +{100*(np.exp(r1.get('gamma_por_10pct', 0))-1):.0f} % (CR001) / +{100*(np.exp(r2.get('gamma_por_10pct', 0))-1):.0f} % (CR002) por cada 10 % de nivel (hasta 40 %)", loc="left")
    a = ax[2]; a.set_xlabel("nivel de la taza (%)"); a.set_ylabel("P80 del producto (mm, cámara retorno)"); a.legend(frameon=False)
    a.set_title("C · Taza llena: CR001 da producto más fino;\nCR002 no (perfil de manto distinto)", loc="left")
    return _guardar(fig, cfg, "11_taza_potencia.png", "Potencia de la MP1250: feeder → nivel de taza → kW",
                    "P = P0 + Q·E; E = E16·(CSS/16)^−n·exp(γ·nivel)·c(pebble). Medianas a 5 min desde may-26 con una chancadora sola; n y γ con efecto fijo por mes.")
def regimenes(ZR, RR, cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.8), facecolor=BG, gridspec_kw=dict(wspace=.28)); [_sty(a) for a in ax]
    cols = {"hambrienta": C1, "transición": YEL, "boca llena": RED, "taza saturada": PUR}
    for a, cr in zip(ax[:2], (1, 2)):
        z = ZR[ZR.cr == cr].sample(min(4000, (ZR.cr == cr).sum()), random_state=0)
        for nom, col in cols.items():
            x = z[z.reg == nom]; f = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == nom)["fraccion"]
            if len(x):
                a.scatter(x.Q, x.P, s=6, color=col, alpha=.35, label=f"{nom} ({f:.0%} del tiempo)")
        a.axhline(z.SP.median(), color=INK, ls=":", lw=1.5); a.text(1290, z.SP.median() + 8, f"setpoint {z.SP.median():.0f} kW", ha="right", fontsize=8.5)
        q = np.linspace(400, 1300, 10); a.plot(q, cfg["setting"]["P0_kw"] + 0.55 * q, color=C1, lw=1.5, ls="--", label="hambrienta: P ≈ P0 + 0.55·Q")
        a.set_xlim(400, 1300); a.set_ylim(200, 1000); a.set_xlabel("tonelaje de la chancadora (t/h, retorno WIT148 con ella sola)"); a.set_ylabel("potencia (kW)")
        a.legend(frameon=True, facecolor=BG, edgecolor="none", framealpha=.9, fontsize=7.8, loc="lower right")
        bl = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == "boca llena"); hb = next(r for r in RR[f"CR00{cr}"] if r["regimen"] == "hambrienta")
        a.set_title(f"{'A' if cr == 1 else 'B'} · CR00{cr} · boca llena: P − SP {bl['P_menos_SP']:+.0f} kW, r(P,Q) {bl['r_P_Q']:.2f}\n"
                    f"hambrienta: P − SP {hb['P_menos_SP']:+.0f} kW, r(Q,feeder) {hb['r_Q_feeder']:.2f}", loc="left")
    a = ax[2]; x = np.arange(4); w = .38
    for i, (cr, col) in enumerate([(1, C1), (2, C2)]):
        e = [next(r for r in RR[f"CR00{cr}"] if r["regimen"] == n).get("E", np.nan) for n in cols]
        a.bar(x + (i - .5) * w, e, w, color=col, alpha=.85, label=f"CR00{cr}")
        for xi, v in zip(x, e):
            if np.isfinite(v): a.text(xi + (i - .5) * w, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(x); a.set_xticklabels(list(cols)); a.set_ylabel("energía específica (kWh/t)"); a.legend(frameon=False)
    a.set_title("C · Los kWh/t los fija el régimen: la misma chancadora gasta\n~35–40 % más por tonelada a boca llena que hambrienta", loc="left")
    return _guardar(fig, cfg, "12_regimenes.png", "Dos regímenes de la MP1250: hambrienta (manda el feeder) y boca llena (manda la potencia)",
                    "Régimen por nivel de taza (LIT505/LIT705): hambrienta < 10 %, transición 10–40 %, boca llena 40–85 %, saturada > 85 %. 5 min, una chancadora sola, desde may-26. "
                    "Tonelaje por chancadora = retorno WIT148 (no hay balanza entre hopper y chancadoras).")
def cambio_forros(P, cambios, bt, cfg):
    from .css_linea import curva, CURVA
    fig, ax = plt.subplots(1, 3, figsize=(17, 6), facecolor=BG, gridspec_kw=dict(width_ratios=[1, 1, .9], wspace=.28)); [_sty(a) for a in ax]
    hh = np.linspace(0, 240, 200)
    for a, cr, col in [(ax[0], 1, C1), (ax[1], 2, C2)]:
        R = sorted(cambios.get(cr, [])); rows = []
        for k, t in enumerate(R):
            nxt = R[k + 1] if k + 1 < len(R) else t + pd.Timedelta("30D")
            po = P[(P.cr == cr) & (P.ts > t) & (P.ts < min(nxt, t + pd.Timedelta("10D")))].drop_duplicates("ts")
            pr = P[(P.cr == cr) & (P.ts < t - pd.Timedelta("4h"))].tail(1).css
            abre = len(po) and len(pr) and po[po.ts < t + pd.Timedelta("3D")].css.max() - pr.values[0] >= 3
            h = (po.ts - t).dt.total_seconds() / 3600
            a.plot(h, po.css, "-", color=col if abre else MUT, alpha=.22 if abre else .35, lw=.8, ls="-" if abre else "--")
            if abre:
                rows += [(x, y) for x, y in zip(h, po.css)]
        X = pd.DataFrame(rows, columns=["t", "y"]); b = pd.cut(X.t, np.arange(0, 241, 24))
        G = X.groupby(b, observed=True).agg(tc=("t", "median"), med=("y", "median"), p25=("y", lambda s: s.quantile(.25)), p75=("y", lambda s: s.quantile(.75)), n=("y", "size"))
        a.errorbar(G.tc, G.med, yerr=[G.med - G.p25, G.p75 - G.med], fmt="o", color=col, ecolor=col, elinewidth=2, capsize=3, ms=8, mec=INK, zorder=5, label="mediana diaria (p25–p75)")
        for x, y, n in zip(G.tc, G.p75, G.n):
            a.text(x, y + .4, f"n={n}", ha="center", fontsize=7.5, color=MUT)
        c = CURVA[cr]
        a.plot(hh, curva(cr, hh), color=INK, lw=2.4, label=f"ajuste a medianas: {c['base']:.1f} + {c['A']:.1f}·e^(−t/{c['tau']:.0f} h)")
        a.plot([], [], "--", color=MUT, label="desarme sin apertura (no entra al ajuste)")
        a.axhline(c["base"], color=MUT, ls=":", lw=1)
        a.set_xlim(0, 240); a.set_ylim(10, 32); a.set_xticks(range(0, 241, 24)); a.set_xticklabels([f"{x // 24}" for x in range(0, 241, 24)])
        a.set_xlabel("días desde el arranque"); a.set_ylabel("CSS plomada (mm)")
        a.set_title(f"{'A' if cr == 1 else 'B'} · CR00{cr} — {len(R)} arranques tras desmontar la taza", loc="left"); a.legend(frameon=False, fontsize=8.5, loc="upper right")
    a = ax[2]
    cats = ["cruza cambio de forros", "post cambio (<10 d)", "normal"]; y = np.arange(len(cats)); w = .2
    for j, (cr, col) in enumerate([(1, C1), (2, C2)]):
        b = bt[bt.cr == cr].set_index("cat").reindex(cats)
        a.barh(y + (j - .5) * 2 * w - w / 2, b.rmse_hold, height=w, color=col, alpha=.35, label=f"CR00{cr} última plomada")
        a.barh(y + (j - .5) * 2 * w + w / 2, b.rmse_nuevo, height=w, color=col, label=f"CR00{cr} + curva de forros")
        for yy, v0, v1, n in zip(y + (j - .5) * 2 * w, b.rmse_hold, b.rmse_nuevo, b.n):
            a.text(max(v0, v1) + .15, yy, f"{v0:.1f} → {v1:.1f}  (n={n:.0f})", va="center", fontsize=8.5, color=INK)
    a.set_yticks(y); a.set_yticklabels(["cruza el arranque", "10 días después", "operación normal"]); a.invert_yaxis(); a.set_xlim(0, 11)
    a.set_xlabel("error al predecir la siguiente plomada (RMSE, mm)"); a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("C · Backtest ene-25 → sep-26", loc="left")
    return _guardar(fig, cfg, "14_cambio_forros.png", "Forros nuevos: el CSS arranca abierto (~25–28 mm) y se asienta en ~5 días",
                    "Curva = mínimos cuadrados ponderados (peso n) sobre la mediana diaria, solo arranques que abrieron ≥ 3 mm. "
                    "Detección: H del registro de Metalurgia salta > +100 (forros nuevos); CR001 además salto del contador > 500 pulsos en parada ≥ 4 h.")
def vida_forros(df, est, cfg):
    from . import forros as fo
    Hs = fo.serie_H(cfg, df.index.tz)
    fig, ax = plt.subplots(2, 1, figsize=(16, 9), facecolor=BG, sharex=True, gridspec_kw=dict(hspace=.25)); [_sty(a) for a in ax]
    for a, cr, col in [(ax[0], 1, C1), (ax[1], 2, C2)]:
        M = fo.energia(df, cr); C = fo.campanas(Hs[cr], M); e = est.get(f"CR00{cr}", {})
        a.axhspan(fo.H_CAMBIO - fo.H_CAMBIO_SD, fo.H_CAMBIO + fo.H_CAMBIO_SD, color=RED, alpha=.10, lw=0)
        a.text(Hs[cr].index.min(), fo.H_CAMBIO + 12, f"cambio típico {fo.H_CAMBIO:.0f} ± {fo.H_CAMBIO_SD:.0f} mm", color=RED, fontsize=8.5)
        a.axhline(fo.H_MINIMO, color=RED, ls="--", lw=1); a.text(Hs[cr].index.min(), fo.H_MINIMO - 16, f"mínimo de planta {fo.H_MINIMO:.0f} mm", color=RED, fontsize=8.5)
        HF = fo.serie_H(cfg, df.index.tz, True)[cr]; wa = HF[HF.fuente == "whatsapp"]
        a.plot(wa.index, wa.H, "o", mfc="white", mec=col, ms=4.5, label="WhatsApp (hora real)")
        for c in C:
            x = c["x"]; t0 = x.index[0]; Ms = M.loc[t0: x.index[-1] + pd.Timedelta("1D")]; u = Ms - Ms.iloc[0]
            a.plot(x.index, x.values, "o", color=col, ms=3.5, alpha=.7)
            if np.isfinite(c["a"]):
                a.plot(u.index, c["H0"] - c["a"] * u.values ** fo.BETA, color=INK, lw=1.4, alpha=.8)
        if e:
            ahora = M.index[-1]; u_now = e["MWh_campana"]; ritmo = max(e["ritmo_7d_MWh_dia"], 1)
            for (nm, s), ls in zip(e["escenarios"].items(), ["-", "--"]):
                dias = np.linspace(0, s["MWh_restantes"] / ritmo, 60); uu = u_now + dias * ritmo; ua = e["MWh_al_ultimo_H"]
                a.plot([ahora + pd.Timedelta(days=d) for d in dias], e["H_ultimo"] - s["a"] * (uu ** fo.BETA - ua ** fo.BETA), ls=ls, color=col, lw=2.2,
                       label=f"{nm}: cambio ~{s['fecha_ritmo_7d']} (ritmo 7 d) · ~{s['fecha_si_opera_sola']} si opera sola")
            a.axvline(ahora, color=MUT, ls=":", lw=1)
        a.set_ylim(200, 540); a.set_ylabel("H altura del mantle (mm, wincha)")
        a.legend(frameon=False, fontsize=8.5, loc="upper right")
        a.set_title(f"{'A' if cr == 1 else 'B'} · CR00{cr} — H = H0 − a·MWh^{fo.BETA}  (puntos: registro · línea: ajuste por campaña · color: pronóstico)", loc="left")
    ax[1].xaxis.set_major_formatter(mdt.DateFormatter("%d-%b", tz=df.index.tz))
    return _guardar(fig, cfg, "15_vida_forros.png", "Vida de forros: H se estima con la energía acumulada y anticipa el cambio",
                    "H = registro de Metalurgia (●) + WhatsApp con hora real (○). Backtest: RMSE 5.3 días, 60 % dentro de ±5 días (campañas normales). "
                    "Operar más (una chancadora sola) acelera el cambio automáticamente vía MWh.")