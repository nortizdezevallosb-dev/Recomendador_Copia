# Model card — Modelo de CE SAG1 / SAG2

Versión `2026.09.22` · datos hasta 15-sep-2026 07:00 · responsable: IOC Quellaveco

> **Convención de turno y día (Quellaveco).** Turno día 07:00–19:00, turno noche 19:00–07:00 del día siguiente;
> el día operativo empieza a las 07:00. Las métricas por turno y por día usan esa convención
> (`resample("12h", offset="7h")` y `resample("24h", offset="7h")`). Un bloque de 8 h o un día calendario NO es un turno.

## 1. Qué hace y qué no

**Hace.** Estima el consumo específico (kWh/t) que cada SAG *debería* tener dado el mineral
alineado, la granulometría de alimentación, la velocidad, la carga y el desgaste del
revestimiento; lo compara con el real; responde what-if acotados y descompone cambios de CE.

**No hace.**
- No es causal. Está estimado sobre datos en lazo cerrado: el APC está dentro de cada coeficiente.
- No pronostica con variables de molino: RPM y peso futuros son respuesta del control.
- No mide llenado absoluto (Jt, Jb): falta la constante `C = offset + revestimiento nuevo`.

## 2. Estructura

    ln CE = b0 + Σ b_i·ln(x_i) + c1·Mt/10 + c2·exp(−Mt/0.6) + ancla(t) + ML(z)

| término | definición |
|---|---|
| CE | Potencia [kW] / TPH |
| x_i | Axb y BWI alineados (stockpile v3.1), F80, %−1", 1+%+6", φc, W |
| φc | RPM / N_crit(Mt), N_crit = 42.3 / √(D_eff − 0.127) |
| D_eff | 11.936 m + 2·(1.48·Mt + 0.086·Mt²)/1000 — sobre placa, Bradken |
| W | peso leído + acero perdido(Mt), en t, base revestimiento nuevo |
| acero(Mt) | k·(1.48·Mt + 0.086·Mt²); k = 6.26 t/mm SAG1, 6.67 t/mm SAG2 |
| Mt | millones de t molidas en la campaña (fresco + pebbles) |
| ancla | mediana móvil 24 h de las medianas horarias del residuo, rezagada 1 h (24 h en pronóstico) |
| ML(z) | HistGradientBoosting regularizado sobre el residuo; 16 variables, solo mineral y molino |

Las pendientes se estiman con efectos fijos de campaña y signos restringidos (Axb −, BWI +,
F80 +, %−1" −, %+6" +). En operación los efectos fijos se descartan y el nivel lo pone el ancla.

## 3. Datos

1 422 699 minutos, 01-ene-2024 a 15-sep-2026. Filtro "todos los rangos": se excluye solo mala
calidad de dato (molino detenido, zaranda baja o congelada, trip de faja, mineral no
publicable, CE fuera de 2.5–12, entradas inválidas). No se filtra `PLANTA_OK` ni `FULL`: eso es
régimen, y recortarlo quita la información dinámica. Cobertura: 67.4 % SAG1, 65.1 % SAG2.

| relineo | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|
| SAG1 | 15-ene-24 | 13-jul-24 | 19-ene-25 | 22-ago-25 | 15-mar-26 |
| SAG2 | 06-abr-24 | 06-oct-24 | 11-may-25 | 12-dic-25 | 08-jul-26 ⚠ |

⚠ SAG2-C7 detectada por salto de peso (+197 t), pendiente de confirmación oficial.

## 4. Validación

**Origen móvil**: entrena hasta el corte, prueba los 60 días siguientes. RMSE de ln CE a 1 min:

| corte | SAG1 físico / híbrido / pronóstico | SAG2 físico / híbrido / pronóstico |
|---|---|---|
| 30-sep-2025 | 7.04 / 6.79 / 11.64 % | 10.74 / 10.04 / 15.23 % |
| 31-dic-2025 | 10.78 / 10.47 / 14.87 % | 10.03 / 9.51 / 15.04 % |
| 31-mar-2026 | 7.84 / 7.29 / 11.34 % | 8.71 / 8.41 / 10.77 % |
| 30-jun-2026 | 11.74 / 11.25 / 15.02 % | 10.63 / 9.80 / 14.23 % |
| **promedio** | **9.35 / 8.96 / 13.22 %** | **10.03 / 9.42 / 13.82 %** |

MAPE a turno / día del híbrido: 4.29 / 3.10 % (SAG1), 4.74 / 3.68 % (SAG2).

**Compuertas de publicación** (`config.yaml`): RMSE ≤ 12 %, MAPE día ≤ 5 %, |sesgo| ≤ 3 %,
φc y W con estabilidad ≤ 100 %. La capa ML se desactiva sola si no gana en ≥ 3 de 4 ventanas.
Esta versión pasa todas.

**Equivalencia producción = validación**: el scoring minuto a minuto reproduce el modelo
validado con diferencia máxima 5e-7 sobre 2 días reales, incluyendo recuperación de atraso.

## 5. Coeficientes y cuánto creerles

> **Versión 2026.09.26b (vigente) · picos puntuales de TPH.** A 1 min el TPH tiene picos aislados: 0.8–1.0 % de los
> minutos se alejan más de 4 MAD de la mediana de 11 min durante 1–3 min (±180–300 t/h) y la potencia no se mueve
> (−0.1 %): son lecturas de balanza o transitorios, no cambios de alimentación. Aparecen en 27–32 % de las horas y en
> esas horas inflaban la variación del TPH (SAG1 3.3 → 4.0 %, SAG2 2.2 → 3.1 %). Las bajas de más de 3 min sí son reales
> (la potencia cae ~4 %). Cambios (`features.pico_tph`):
>
> - Minuto con pico → razón 7 ("pico puntual de TPH"): no entra al ajuste y no se puntea (no genera desviaciones falsas).
>   En esos minutos el error del modelo era el doble (16.7 % contra 8.6 % en SAG1).
> - La variación del TPH se separa en **vaivén** (MAD de Δ minuto a minuto, 60 min, sin picos ni cortes) y **cortes**
>   (fracción de los últimos 60 min bajo el 85 % de la mediana de 2 h por ≥ 5 min).
>
> | | SAG1 | SAG2 |
> |---|---|---|
> | `vaiven` | +1.76 (LOCO ±53 %: fuera del what-if) | +3.46 (±41 %) |
> | `cortes60` | +0.28 (±21 %) | +0.37 (±8 %) |
> | RMSE origen móvil (híbrido) 2026.09.26 → 26b | 8.71 → 8.11 % | 9.07 → 8.46 % |
> | MAPE turno | 3.77 → 3.48 % | 4.18 → 4.00 % |
>
> Parte de la mejora viene de no puntear los minutos de pico; en los minutos sin pico el error baja 8.62 → 8.31 %
> (SAG1) y 9.12 → 8.80 % (SAG2) solo por separar vaivén y cortes.

> **Versión 2026.09.26 (vigente) · cómo se alimenta el molino.** Sobre 2026.09.25 se suman tres términos lineales,
> solo en la variante de monitoreo (el pronóstico a 24 h no conoce la pila ni la estabilidad futura):
>
> | término | definición | SAG1 | SAG2 |
> |---|---|---|---|
> | `pila_baja` | max(0, 80 − nivel de pila)/10 | +0.050 (LOCO ±40 %) | +0.068 (±32 %) |
> | `edad` | edad p50 del mineral que sale hacia la línea, h | +0.011 (±21 %) | +0.010 (±31 %) |
> | `tph_cv` | desv./media del TPH en los últimos 60 min (causal) | +0.27 (±16 %) | +0.38 (±11 %) |
>
> Validación adicional: con CE horario calculado como energía/toneladas de la hora (sin sesgo por promediar cocientes)
> los tres efectos se mantienen; el de pila baja es igual con chancado primario normal (> 5 500 t/h) o detenido, así que
> no es solo subalimentación: el mineral que sale con la pila baja se muele peor (en SAG1 llega con 2–3 puntos menos de
> finos). En potencia estas variables no aportan (la potencia depende de carga y velocidad). En pebbles hay efectos
> estables (un feeder más ≈ −11 % de ZV; déficit y pila baja bajan la ZV) que quedan para la próxima versión del modelo
> de pebbles de SAG1, que hoy no usa la pila.
>
> | métrica (origen móvil) | 2026.09.25 → 2026.09.26 SAG1 | SAG2 |
> |---|---|---|
> | RMSE híbrido | 8.95 → 8.71 % | 9.36 → 9.07 % |
> | MAPE turno | 3.97 → 3.77 % | 4.42 → 4.18 % |
> | RMSE bloque físico | 9.29 → 8.98 % | 9.92 → 9.52 % |
>
> Con estos términos el BWI de SAG1 vuelve a ser estable (46 %) y el Axb queda en 48 % (SAG1) / 53 % (SAG2).

> **Versión 2026.09.25 (vigente).** El bloque físico suma **feeders efectivos de la línea** (`ln_nfeed`) y
> **sulfuros secundarios** (`ln_sec` = Cc + Bn + Cv alineados, el eje de enriquecimiento del patrón de mina).
> Validado con LOCO sobre C3–C7 y origen móvil. Compuertas: pasa.
>
> | | SAG1 | SAG2 |
> |---|---|---|
> | `ln_sec` | −0.045 (LOCO ±16 %) | −0.047 (±16 %) |
> | `ln_nfeed` | −0.038 (±191 %: fuera del what-if, solo dirección) | −0.085 (±36 %: 2→3 feeders ≈ −3.4 % de CE) |
> | Axb + secundarios juntos | ±35 % | ±33 % |
> | RMSE origen móvil (híbrido) | 8.96 → 8.95 % | 9.42 → 9.36 % |
> | MAPE turno | 4.29 → 3.97 % | 4.74 → 4.42 % |
>
> Axb y secundarios están correlacionados (ln sec ≈ 1.15·ln Axb): por separado el Axb queda en ±51–53 %, pero el
> efecto conjunto de un cambio de mineral es estable, así que el what-if y el diagnóstico los usan como un paquete
> (`estabilidad_LOCO_pct["mineral (Axb+sec)"]`). El BWI solo pasa a ±53 % (SAG1) y ±134 % (SAG2): sale del what-if.
>
> Probados y descartados (LOCO > 50 % o signo que cambia): intermedios 1 y 2, top size, montmorillonita, Cao,
> calcopirita y pirita. Patrones de mina (k-means sobre Axb, BWI, secundarios, Cpy, Mont, Cao y Py; 5 patrones
> estables entre mitades del tiempo, ARI 0.97): a igual Axb, BWI y liner, el **primario arcilloso** tiene +3.9 % de CE
> en SAG1 (LOCO +2.7 a +4.6 %) y el **enriquecido** −2.7 % en SAG2 (−5.3 a −1.3 %); la variable continua de
> secundarios recoge la mayor parte de ese efecto.

Estabilidad LOCO: rango del coeficiente al dejar fuera una campaña a la vez, en % de su valor.

| ∂lnCE/∂lnx | SAG1 | estab. | SAG2 | estab. | uso en what-if |
|---|---|---|---|---|---|
| φc | +1.349 | ±7 % | +1.231 | ±21 % | cuantitativo ¹ |
| W | +0.599 | ±9 % | +0.701 | ±31 % | cuantitativo SAG1, direccional SAG2 ² |
| Axb | −0.143 | ±24 % | −0.140 | ±47 % | direccional |
| BWI | +0.083 | ±29 % | +0.092 | ±65 % | direccional |
| F80 | +0.130 | ±113 % | 0 | nula | **rechazado** |
| %−1" | −0.051 | ±539 % | −0.025 | ±567 % | **rechazado** |
| 1+%+6" | 0 | nula | +0.045 | ±40 % | direccional, solo SAG2 |
| reloj Mt/10 | −0.065 | ±114 % | −0.139 | ±39 % | **rechazado** |
| break-in | +0.056 | ±217 % | +0.104 | ±68 % | **rechazado** |

¹ φc es ganancia de lazo cerrado (el APC sube velocidad cuando el mineral endurece), no
causalidad. No leer como "si subo RPM el CE sube 1.3 %".
² La elasticidad a W depende del k de acero (ver §6): se reporta siempre junto al reloj.

`whatif()` rechaza por defecto todo coeficiente con estabilidad > 50 %.

**Capa ML y what-if.** El efecto parcial del Axb en el ML varía 3.5× entre particiones de
campaña (−1.15 a −4.07 % en el p90), contra ±24 % del lineal. Por eso el ML nunca entra en
what-if ni en diagnóstico.

### Alcance de las variables

Las dos capas usan **solo mineral y molino**. En la v2026.09.22 salieron de la capa ML las
cuatro variables del circuito — nivel de pila, nivel de hopper, feeders efectivos y generación
de pebbles — porque no aportan y confunden el alcance del modelo:

| capa ML | SAG1 | SAG2 |
|---|---|---|
| con las 4 del circuito (v2026.09.21) | 8.91 % | 9.44 % |
| **sin ellas (actual, 16 variables)** | **8.96 %** | **9.42 %** |
| además sin impactos, arranque y \|ΔTPH\| | 9.17 % | 9.93 % |

Las tres últimas sí se quedan: son del molino y de su alimentación, y sacarlas cuesta 0.26 y
0.49 pp, un orden de magnitud más.

## 6. Constantes que NO se ajustan (no identificables desde el CE)

| constante | valor | evidencia de no identificabilidad |
|---|---|---|
| k de acero | 6.26 / 6.67 t/mm | k de 0 a 10: RMSE se mueve 0.005 pp; elasticidad a W va de 0.48 a 0.62 y el reloj compensa |
| tara de celdas | no se aplica | 0 a 700 t: RMSE se mueve 0.02 pp; elasticidad de carga va de 0.51 a 0.22 |
| ρ de carga, V efectivo | no entran | multiplicativos: se absorben en el intercepto |

Fuente del k de SAG1: 265 t de acero perdido a 15.2 Mt (escaneos Bradken). El k de SAG2 está
**escalado** desde SAG1 por la razón de saltos de peso en relineo: es la pieza más débil.

## 7. Límites conocidos

1. **El ancla hace mucho del trabajo.** En un diagnóstico de septiembre, 6.6 de los 8.5 puntos
   de caída explicada fueron ancla. El modelo acierta cuándo y cuánto; el porqué es parcial.
2. **R² del orden de 0.6.** Mineral y estado del molino explican una parte; el resto es control y ruido.
3. **El peso corregido sube 65 a 168 t por 10 Mt** en vez de quedar plano: o la carga crece o k
   sobrecorrige (haría falta k ≈ 3). Lo absorbe el reloj.
4. **El offset dinámico de la balanza** varía ±88 t (SAG1) y ±72 t (SAG2) entre paradas, sin
   estructura. W sirve para cambios de carga, no para nivel absoluto.
5. **Solo 5 campañas por línea**: la estabilidad LOCO se mide sobre pocas particiones.
6. **Variables prohibidas** (fuga algebraica con CE = P/TPH): %sólidos, agua, velocidad de
   feeders, torque, kg de bolas por tonelada.

## 8. Qué se probó y se descartó

Granulometría completa, balance de bolas (1–14 días e inventario), pebbles, impactos, nivel de
pila, hopper, feeders, transitorios, ln(φ)², Axb×J: ≤ 0.4 pp cada uno en el bloque físico (sí
entran en la capa ML). Forma JK (CE ∝ 1/Axb): igual. Jr = Jt − Jb con Jb constante: peor y mete
un supuesto no medido. Entrenar SAG1 solo con tramos limpios de taponamiento: sin cambio.

## 9. Datos que cerrarían los límites

- Par operación–estático en **cada** parada (10–30 min, bombas de lubricación encendidas).
- Masa de un set nuevo de revestimiento (lista de embarque Bradken) → cierra la constante C.
- Un escaneo a mitad de campaña → resuelve la discrepancia del k de acero.
- Un escaneo de SAG2 → reemplaza el k escalado.
- Un modelo de respuesta del APC (RPM y peso esperados ante el mineral) → habilita pronóstico completo.
