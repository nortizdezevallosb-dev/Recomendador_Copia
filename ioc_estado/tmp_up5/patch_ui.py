import shutil
P = '/home/datalab/.ioc_estado/app/static/estado_modelos.html'
shutil.copy(P, '/home/datalab/.ioc_estado/.respaldo/estado_modelos.html.antes_capa_apc_2026-10-23')
h = open(P).read()
def rep(a, b):
    global h
    assert h.count(a) == 1, (h.count(a), a[:60])
    h = h.replace(a, b)
rep('<table id="pl_res"></table></div>', '<table id="pl_res"></table></div>\n    <div class="scroll"><table id="pl_apc"></table></div>')
rep('Agua al SAG: cambio m³/h</td>', 'Agua al SAG: cambio m³/h</td>')
i = h.find('Agua al SAG: cambio m³/h</td>')
j = h.find('</tr>', i) + 5
h = h[:j] + '\n      <tr><td>Límite del operador t/h</td><td><input id="p1_lim" type="number" step="25"></td><td><input id="p2_lim" type="number" step="25"></td></tr>' + h[j:]
rep('const PL_K=["tph","rpm","peso","axb","finos","f80","bol","agua"]', 'const PL_K=["tph","rpm","peso","axb","finos","f80","bol","agua","lim"]')
rep('["agua","d_agua_m3h"]]', '["agua","d_agua_m3h"],["lim","lim_oper"]]')
rep('(rm?` · mismo total',
    '(j.optimo_sin_lim_oper?` · sin el límite del operador ${fmt(j.optimo_sin_lim_oper.total)} t/h (SAG1 ${fmt(j.optimo_sin_lim_oper.SAG1)} / SAG2 ${fmt(j.optimo_sin_lim_oper.SAG2)}) · ahí manda ${esc(j.optimo_sin_lim_oper.manda||"—")}`:"")+\n    (rm?` · mismo total')
JS = r'''
  const A=j.apc||{};
  if(A.error||!A.lineas){$("pl_apc").innerHTML=`<tr><td class="mut">Capa APC: ${esc(A.error||"sin datos")}</td></tr>`}else{
    const a1=A.lineas.SAG1||{},a2=A.lineas.SAG2||{},P=x=>x.peso||{},MD=A.modelo||{};
    const opt=x=>{const o=x.optimizador||{};return o.conectado==null?"—":o.conectado?`conectado · objetivo ${fmt(o.objetivo)}`:'<span class="pos">desconectado</span>'};
    const pe=x=>{const p=P(x);return `${fmt(p.pv,1)} t · proyección ${fmt(p.ss,1)} / límite APC ${fmt(p.hi_apc,1)} <span class="mut">(DCS ${fmt(p.hi_dcs)})</span>`};
    const mg=x=>{const p=P(x);return `${fmt(p.margen_ss_t,1)} t ≈ ${sgn(x.holgura_peso,0)} t/h`};
    const tn=x=>{const p=P(x);return p.pendiente_t_h==null?"—":`${sgn(p.pendiente_t_h,0)} t/h`+(p.min_a_limite!=null?` · toca el límite en ~${fmt(p.min_a_limite)} min`:"")};
    const pb=x=>`${fmt(x.peb_hoy)} / ${fmt(x.peb_lim_hoy)}`+(x.peb_activo?' <span class="pos">activo</span>':"");
    $("pl_apc").innerHTML=`<tr><th>Capa APC <span class="mut">${esc(A.ts||"")}</span></th><th class="n">SAG1</th><th class="n">SAG2</th><th>cómo entra al simulador</th></tr>`+
      fila("Restricción activa hoy",esc(a1.restriccion_hoy||"—"),esc(a2.restriccion_hoy||"—"),"lógica del explorador v8 (cuello de botella)")+
      fila("Límite del operador t/h",`${fmt(a1.lim_oper)} <span class="mut">(SP ${fmt(a1.sp)})</span>`,`${fmt(a2.lim_oper)} <span class="mut">(SP ${fmt(a2.sp)})</span>`,"techo de TPH del APC · editable arriba")+
      fila("Optimizador de planta",opt(a1),opt(a2),"recorta su objetivo con hopper ≥ 78 %")+
      fila("Peso",pe(a1),pe(a2),"el límite lo fija metalurgia; el APC frena el TPH cuando la proyección lo toca")+
      fila("Peso: margen de la proyección",mg(a1),mg(a2),`margen ÷ (ganancia TPH × τ ${fmt(P(a1).tau_min)} / ${fmt(P(a2).tau_min)} min)`)+
      fila("Peso: tendencia (15 min)",tn(a1),tn(a2),`0.1 rpm compensa ~${fmt(P(a1).rpm_equiv_th_por_0p1)} / ${fmt(P(a2).rpm_equiv_th_por_0p1)} t/h en el peso`)+
      fila("Capacidad por peso (escenario) t/h",fmt(a1.cap_peso),fmt(a2.cap_peso),`TPH hoy + margen + escenario (energía ${sgn(a1.d_energia,0)} / ${sgn(a2.d_energia,0)} · Axb ${sgn(a1.d_axb,0)} / ${sgn(a2.d_axb,0)} t/h)`,cl(S1.tph,a1.cap_peso,50),cl(S2.tph,a2.cap_peso,50))+
      fila("RPM / límite alto",`${fmt(a1.rpm,2)} / ${fmt(a1.rpm_hi,2)}`,`${fmt(a2.rpm,2)} / ${fmt(a2.rpm_hi,2)}`,"")+
      fila("Pebbles hoy / límite APC t/h",pb(a1),pb(a2),`presupuesto modelo ${fmt(A.presupuesto_hoy)} t/h · real ${fmt((a1.peb_lim_hoy||0)+(a2.peb_lim_hoy||0))}`)+
      fila("Pebbles escenario / límite t/h",`${fmt(a1.peb_esc)} / ${fmt(a1.peb_lim_esc)}`,`${fmt(a2.peb_esc)} / ${fmt(a2.peb_lim_esc)}`,
        `presupuesto ${fmt(A.presupuesto_esc)} t/h con hopper ${fmt(A.hopper_presupuesto,1)} % (≤80: 1,270 · 80–85: 1,120 · >85: 1,000) · SAG1 recibe 10 % + 0.81 × su fracción de generación`,
        cl(a1.peb_esc,a1.peb_lim_esc),cl(a2.peb_esc,a2.peb_lim_esc));
  }
  $("pl_av").innerHTML='''
rep('\n  $("pl_av").innerHTML=', JS)
open(P, 'w').write(h)
s = h[h.find('function pintarPlanta'):]
s = s[:s.find('</script>')]
open('/tmp/_pp.js', 'w').write('const $=()=>{};' + h[h.find('/* ── simulador de planta'):h.find('function pintarPlanta')] + s)
print('html ok', len(h))