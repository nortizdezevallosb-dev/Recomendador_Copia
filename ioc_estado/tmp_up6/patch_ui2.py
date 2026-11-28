import shutil
P = '/home/datalab/.ioc_estado/app/static/estado_modelos.html'
shutil.copy(P, '/home/datalab/.ioc_estado/.respaldo/estado_modelos.html.antes_grafica_apc_2026-10-23')
h = open(P).read()
def rep(a, b):
    global h
    assert h.count(a) == 1, (h.count(a), a[:60]); h = h.replace(a, b)
CARD = '''<section class="card" id="apccard"><h3>Capa APC · <span id="apc_l"></span></h3>
    <div class="sub">qué frena el TPH en las últimas 24 h: límite del operador, techo por peso (lo fija metalurgia) y techo por pebbles; y hacia dónde va el peso</div>
    <div class="alerta" id="apc_t" style="margin-top:8px"></div>
    <div class="leg" id="lg_apc1" style="margin-top:8px"></div><div id="g_apc1"></div>
    <div class="leg" id="lg_apc2" style="margin-top:8px"></div><div id="g_apc2"></div>
    <div class="leg" id="lg_apc3" style="margin-top:8px"></div><div id="g_apc3"></div>
    <div class="sub" id="apc_nota" style="margin-top:6px"></div>
  </section>

  <section class="card" id="plcard">'''
rep('<section class="card" id="plcard">', CARD)
JS = r'''
/* ── capa gráfica del APC ── */
function apcMas(s,m){const d=new Date(new Date(s.replace(" ","T")).getTime()+m*6e4);const p=v=>String(v).padStart(2,"0");return `${d.getFullYear()}-${p(d.getMonth()+1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`}
function pintarAPC(){
  if(!$("apccard"))return;
  const A=DATOS&&DATOS.apc;
  if(!A||A.error||!A.lineas||!A.lineas[L]){$("apc_t").textContent="Capa APC: "+((A&&A.error)||"sin datos en este ciclo");return}
  const a=A.lineas[L],s=a.serie||{},x=(A.serie||{}).t||[],pz=a.peso||{},pm=a.peso_modelo||{},pr=pm.pred||{},o=a.optimizador||{},pb=a.pebbles||{};
  $("apc_l").textContent=`${L} · ${A.ts}`;
  const tn={sube:'<span class="pos">sube</span>',baja:'<span class="ok">baja</span>',estable:"estable"}[pm.tendencia]||"—";
  const p6=pr["60"]||{},p3=pr["30"]||{};
  $("apc_t").innerHTML=`<b>Manda: ${esc(a.restriccion||"—")}</b> · límite del operador ${fmt(a.lim_oper)} t/h (SP ${fmt(a.sp)}) · optimizador ${o.conectado==null?"—":o.conectado?"conectado ("+fmt(o.objetivo)+")":"desconectado"}`+
    `<br>Peso ${fmt(pz.pv,1)} t · límite APC ${fmt(pz.hi_apc,1)} (DCS ${fmt(pz.hi_dcs)}) · proyección del APC ${fmt(pz.ss,1)} · <b>modelo: ${tn}</b>`+
    (p6.delta!=null?` ${sgn(p3.delta,0)} t a 30 min / ${sgn(p6.delta,0)} t a 60 min (±${fmt(p6.mae)} t)`:"")+
    (pm.toca_limite_apc?' · <span class="pos">llega al límite del APC: el TPH se frena</span>':"")+
    `<br>Pebbles ${fmt(pb.pv)} / límite ${fmt(pb.lim_apc)} t/h`+(pb.activo?' <span class="pos">activo</span>':"")+` · RPM ${fmt(a.rpm,2)} / ${fmt(a.rpm_hi,2)} · 0.1 rpm ≈ ${fmt(pz.rpm_equiv_th_por_0p1)} t/h en el peso`;
  grafico("g_apc1",x,[{nombre:"TPH",y:s.tph,color:"var(--real)"},{nombre:"límite del operador",y:s.lim_oper,color:"var(--bad)",dash:true,w:1.3},
    {nombre:"techo por peso",y:s.cap_peso,color:"#c08a00",w:1.2},{nombre:"techo por pebbles",y:s.cap_peb,color:"#7a5cc4",w:1.2}],{h:190});
  leyenda("lg_apc1",[["var(--real)","TPH real"],["var(--bad)","límite del operador",1],["#c08a00","techo por peso"],["#7a5cc4","techo por pebbles (aprox.)"]]);
  const u=x.length?x[x.length-1]:null, x2=u?x.concat([apcMas(u,30),apcMas(u,60)]):x, pad=v=>(v||[]).concat([null,null]);
  const fc=x.map(()=>null); if(u&&p6.peso!=null){fc[fc.length-1]=pz.pv;fc.push(p3.peso??null,p6.peso)}else{fc.push(null,null)}
  grafico("g_apc2",x2,[{nombre:"peso",y:pad(s.peso),color:"var(--real)"},{nombre:"proyección APC",y:pad(s.peso_ss),color:"#888",w:1},
    {nombre:"límite alto APC",y:pad(s.peso_hi),color:"var(--bad)",dash:true,w:1.3},{nombre:"límite bajo APC",y:pad(s.peso_lo),color:"var(--bad)",dash:true,w:0.8},
    {nombre:"modelo 30/60 min",y:fc,color:"#c08a00",w:2}],{h:170});
  leyenda("lg_apc2",[["var(--real)","peso (t)"],["#888","proyección estacionaria del APC"],["var(--bad)","banda del APC",1],["#c08a00","modelo: peso a 30 y 60 min"]]);
  grafico("g_apc3",x,[{nombre:"pebbles",y:s.peb,color:"var(--real)"},{nombre:"límite APC",y:s.peb_lim,color:"var(--bad)",dash:true,w:1.3}],{h:140});
  leyenda("lg_apc3",[["var(--real)","pebbles de la línea (APC, t/h)"],["var(--bad)","límite de pebbles del APC",1]]);
  $("apc_nota").textContent=`Techo por peso = TPH + (límite − proyección) ÷ (ganancia × τ), con la respuesta real medida. Modelo de peso: acierta la dirección en ~${fmt(100*(p6.signo||0))} % de los movimientos > 8 t (prueba 20–23 oct).`;
}
'''
rep('/* ── simulador de planta (SAG1 + SAG2 + pebbles) ── */', JS + '/* ── simulador de planta (SAG1 + SAG2 + pebbles) ── */')
rep('function pintar(){\n', 'function pintar(){\n  try{pintarAPC()}catch(e){console.log("apc",e)}\n')
open(P, 'w').write(h); print('ui2 ok', len(h))