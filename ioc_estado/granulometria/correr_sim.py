import json, time, urllib.request
B="/home/datalab/.ioc_estado/granulometria/"
ESC=json.load(open(B+"escenarios_axb40.json"))
def post(d, t=900):
    r=urllib.request.Request("http://127.0.0.1:8851/api/simular_planta", data=json.dumps(d).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
for i in range(240):
    try:
        urllib.request.urlopen("http://127.0.0.1:8851/salud.json", timeout=5); r=post({}, 300)
        if not r.get("error"): break
    except Exception: pass
    time.sleep(30)
casos=[(a,g,g) for a in (34,36,38) for g in ("Fina","Base","Gruesa")]+[(36,"Fina","Gruesa"),(36,"Gruesa","Fina")]
OUT={"base_hoy":r,"casos":[]}
for a,g1,g2 in casos:
    e={"SAG1":{"axb":a,"finos":round(ESC["SAG1"][g1]["finos"],1),"f80":round(ESC["SAG1"][g1]["f80"],1)},
       "SAG2":{"axb":a,"finos":round(ESC["SAG2"][g2]["finos"],1),"f80":round(ESC["SAG2"][g2]["f80"],1)},"palancas":True}
    t=time.time()
    try: res=post(e)
    except Exception as ex: res={"error":str(ex)}
    OUT["casos"].append({"axb":a,"SAG1":g1,"SAG2":g2,"seg":round(time.time()-t),"res":res})
    json.dump(OUT,open(B+"sim_axb40_sabc.json","w"),ensure_ascii=False)
open(B+"sim_axb40_sabc.LISTO","w").write(time.strftime("%F %T"))