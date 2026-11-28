import sys
p=sys.argv[1]; s=open(p).read()
a='''        if AL:
            ctx["_z0"] = {L: (AL.get(L) or {}).get("pebbles", {}).get("pv") or Ls[L]["peb0"] for L in LINEAS}
            ctx["_h0"] = float(ch["hopper_pct"] or 0.0)
        self._apc = ctx
'''
b='''        self._apc = ctx
        if AL:                       # referencia del reparto: generación del propio modelo en el estado actual (misma escala)
            ctx["_z0"] = dict(self.evaluar(T0, Ls, ch, off, share, horas)["Z"])
            ctx["_h0"] = float(ch["hopper_pct"] or 0.0)
'''
assert s.count(a)==1; s=s.replace(a,b); open(p,'w').write(s); print('fixed')