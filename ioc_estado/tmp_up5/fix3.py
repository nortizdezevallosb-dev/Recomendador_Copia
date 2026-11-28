import sys
p=sys.argv[1]; s=open(p).read()
a='''        if lim and obs and ch0 and ch0.get("cap") and h_hoy > 10:'''
b='''        manio = [str(n)[-1] for n, c in viv.items() if c.get("opera") and (c.get("edad_h") if c.get("edad_h") is not None else 99) < 1.5]
        if manio:                     # plomada/seteo en la última hora: el balance del hopper incluye la detención
            nota = f"capacidad del modelo (CR00{'/CR00'.join(manio)} con plomada o seteo en la última hora: no se calibra con esa hora)"
        if lim and obs and ch0 and ch0.get("cap") and h_hoy > 10 and not manio:'''
assert s.count(a)==1; s=s.replace(a,b); open(p,'w').write(s); print('fix3 ok')