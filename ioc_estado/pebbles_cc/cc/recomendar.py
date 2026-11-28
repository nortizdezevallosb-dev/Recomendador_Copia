import numpy as np
CORTES = [(12.7, 1.0)]
def f13(css, p, cortes=None):
    P80 = p["P80_16"] + p["b"] * (css - 16)
    f = sum(w * max(0.0, 1 - 0.8 * (mm / max(P80, 12.7)) ** p["m"]) for mm, w in (cortes or CORTES))
    return f, P80
def _cap(css, p, h, SP, P0):
    return (SP - P0) / (h * p["E16"] * (css / 16) ** (-p["n"]))
def evalua(PR, ids, css, G, h):
    capT = capP = capF = rs = P80 = 0.0; lim = []
    for i in ids:
        p = PR["cr"][i]; xp = _cap(css, p, h, PR["SP"], PR["P0"]); xf = p.get("Qfeed") or 1e9; x = min(xp, xf)
        lim.append("potencia" if xp <= xf else "feeder"); capT += x; capP += xp; capF += min(xf, 1e6)
        f, P = f13(css, p, PR.get("cortes")); rs += PR["k"] * f * x; P80 += P * x
    r = rs / capT
    p0 = PR["cr"][1] if PR["cr"][1].get("css") else PR["cr"][2]; c0 = p0.get("css") or 16
    G0 = G * (1 - PR["k"] * f13(c0, p0, PR.get("cortes"))[0]); req = G0 / (1 - r)
    return dict(c=css, cap=capT, req=req, m=capT / req - 1, r=r, P80=P80 / capT, dh=max(0.0, (req - capT) / PR["kh"]), lim=" / ".join(lim), capP=capP, capF=capF,
                hungry=len(ids) > 1 and req / capT < 0.7)
def mejor(PR, ids, G, h, M):
    todos = [evalua(PR, ids, c, G, h) for c in np.arange(13, 22.01, 0.5)]
    ok = [e for e in todos if e["m"] >= M]
    if ok:
        return True, sorted(ok, key=lambda e: e["P80"])[0]
    mx = max(e["cap"] for e in todos); seg = [e for e in todos if e["cap"] >= 0.995 * mx and e["capP"] >= (1 + M) * e["capF"]]
    near = seg or [e for e in todos if e["cap"] >= 0.995 * mx]
    near = sorted(near, key=(lambda e: e["P80"]) if seg else (lambda e: -e["c"]))
    return False, near[0]
def recomendar(PR, disponibles=None, G=None, M=0.08, h=None, vivo=None):
    av = disponibles if disponibles is not None else [i for i in (1, 2) if PR["cr"][i].get("opera")]
    G = G or PR["G"]; h = h or PR.get("h") or 1.0
    ops = []
    if 1 in av: ops.append(("Solo CR001", [1]))
    if 2 in av: ops.append(("Solo CR002", [2]))
    if len(av) == 2: ops.append(("CR001 + CR002", [1, 2]))
    res = []
    for n, ids in ops:
        ok, e = mejor(PR, ids, G, h, M); res.append(dict(n=n, ids=ids, ok=ok, e=e))
    pick = None
    ok1 = [x for x in res if x["ok"] and len(x["ids"]) == 1]
    if ok1:
        pick = sorted(ok1, key=lambda x: (x["e"]["P80"], -x["e"]["m"]))[0]
    elif res:
        both = [x for x in res if len(x["ids"]) == 2 and x["ok"]]; pick = both[0] if both else sorted(res, key=lambda x: -x["e"]["m"])[0]
    hop = (vivo or {}).get("hop", {}).get("v") if vivo else PR.get("hop")
    tasa = (vivo or {}).get("hop_tasa")
    colchon = max(0.0, (100 - hop) * PR["kh"] / G * 60) if (hop is not None and G) else None
    hop1h = min(100.0, max(0.0, hop + tasa)) if (hop is not None and tasa is not None) else None
    out = dict(G=G, dureza=h, margen_min=M, disponibles=av, hopper=hop, colchon_min=colchon, hopper_1h=hop1h, opciones=[dict(n=x["n"], ok=x["ok"], css=x["e"]["c"], cap=x["e"]["cap"], req=x["e"]["req"], m=x["e"]["m"]) for x in res])
    if not pick:
        out.update(estado="critico", accion="Sin chancadoras disponibles", css_objetivo=None, cap=None, req=None, margen=None, limite=None, ok=False, ids=[])
        return out
    e = pick["e"]; i = pick["ids"][0]; p = PR["cr"][i]; cur = p.get("css") or 16
    mover = abs(e["c"] - cur) >= 1
    otra = [j for j in (1, 2) if j not in pick["ids"]]
    if pick["ok"]:
        accion = (f"Llevar CSS de {cur:.1f} a {e['c']:.1f} mm" if mover else f"Mantener CSS ≈ {e['c']:.1f} mm") + " · " + pick["n"]
    else:
        accion = "Falta capacidad: " + (f"habilitar CR00{otra[0]} o " if otra and otra[0] not in av else "") + "bajar carga fresca" + (f" · CSS CR00{i} a {e['c']:.1f} mm" if len(pick["ids"]) == 1 else "")
    fs = p.get("fs"); limite = f"feeder al máximo ({fs:.0f} %)" if (fs is not None and fs >= 93) else ("feeder" if "feeder" in e["lim"] else "potencia")
    estado = "ok" if pick["ok"] else ("atencion" if e["m"] > -0.1 else "critico")
    out.update(estado=estado, accion=accion, opcion=pick["n"], ids=pick["ids"], ok=pick["ok"], css_objetivo=float(e["c"]), cap=float(e["cap"]), req=float(e["req"]), margen=float(e["m"]), limite=limite, dh=float(e["dh"]))
    return out