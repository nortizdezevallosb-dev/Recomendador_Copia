import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
rep('''HOLGURA_MAX = 300.0
''','''HOLGURA_MAX = 300.0
# el TPH sube 2–3 veces lo que da margen/(ganancia·τ): calibrado 10–23 oct 2026, respuesta a 30–60 min con el operador lejos
K_HOL = {"SAG1": 3.1, "SAG2": 2.3}
''')
rep('''                hol = float(np.clip(hol, -HOLGURA_MAX, HOLGURA_MAX))''','''                hol = float(np.clip(K_HOL[L] * hol, -HOLGURA_MAX, HOLGURA_MAX))''')
rep('''            ctx["_z0"] = dict(self.evaluar(T0, Ls, ch, off, share, horas)["Z"])
            ctx["_h0"] = float(ch["hopper_pct"] or 0.0)
''','''            ctx["_z0"] = dict(self.evaluar(T0, Ls, ch, off, share, horas)["Z"])
            ctx["_h0"] = float(ch["hopper_pct"] or 0.0)
            for L in LINEAS:          # el APC mide los pebbles de cada línea en otra base que el modelo: se lleva a su escala
                pv = ((AL.get(L) or {}).get("pebbles") or {}).get("pv")
                ctx[L]["k_peb"] = float(np.clip(pv / ctx["_z0"][L], 0.6, 1.4)) if (pv and ctx["_z0"][L] > 0) else 1.0
''')
rep('''            lim = lp.get(L) or Ls[L]["lim_linea"]
            if lim:
                m[f"pebbles {L} (APC)"] = (lim - Z[L]) / lim                     # estado sostenido''','''            lim = lp.get(L) or Ls[L]["lim_linea"]
            if lim:
                m[f"pebbles {L} (APC)"] = (lim - Z[L] * c.get("k_peb", 1.0)) / lim   # estado sostenido, escala del APC''')
rep('''"peb_esc": _f(ev["Z"][L])}''','''"peb_esc": _f(ev["Z"][L] * c.get("k_peb", 1.0)), "k_peb": _f(c.get("k_peb", 1.0), 2)}''')
open(p,'w').write(s); print('fix2 ok')