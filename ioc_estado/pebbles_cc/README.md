# Carga circulante de pebbles — Quellaveco IOC

**Qué responde:** cuánto del producto chancado vuelve a salir como pebble (r), cómo cambia con el setting de las MP1250, cuánto inventario tiene el hopper y cuándo una chancadora no alcanza.
**Qué no hace:** no publica señales en Seeq (solo lectura) y no modela el pebble nuevo desde el mineral (proyecto aparte, en afinamiento).

## Modelo final (corrida 28-sep-26, datos ene-25 → sep-26)
| Pieza | Valor | Fuente |
|---|---|---|
| r (recirculación del chancado) | 0.162 (IC90 0.158–0.169) · SAG1 0.187 · SAG2 0.136 | 916 paradas/arranques |
| Curva de producto MP1250 | f13 = 1 − 0.8·(12.7/P80)^0.95, P80 = 21.8 + 0.53·(CSS−16) | cámara retorno 3220AI235, 101 plomadas (may–sep 26) |
| r = k·f13(CSS) | k SAG1 0.352 · SAG2 0.276 · pendiente modelo +0.0035/mm vs medida +0.0038/mm | eventos + plomadas |
| Parrillas SAG1 | r 0.14 (C5) → 0.21 (72 mm): recalibrar k tras cada cambio | eventos |
| Hopper | 11.2 t por 1 % | balance 14 800 h |
| Techo de potencia | setpoint 3220JIC001/002.PID.SP (mediana 840 kW; tope 900) | Seeq |
| Energía a boca llena (E16) | CR001 0.76 · CR002 0.65 kWh/t (varía ±12 % con la dureza del pebble) | horas con una chancadora, hopper > 60 % |
| Una chancadora sola, límite de pebble nuevo a 16 mm | CR001 739 t/h · CR002 863 t/h (acierto 76 % / 69 %) | figura 08 |
| "Una sola" | la otra < 200 kW (a 250–350 kW sigue chancando) | config eventos.parada_kw |
| Axb / granulometría faja SAG | efecto ≤ 0.05 en r, signo opuesto entre líneas → monitoreo | figura 03 |


## Cómo trabaja la chancadora (conceptualización)
- **Tonelaje por chancadora** = retorno WIT148 cuando está sola en carga (la otra < 200 kW). No hay balanza entre el hopper y cada chancadora; cada una tiene su feeder (FE001 / FE002) y su lazo de potencia (JIC001 / JIC002).
- **El lazo de potencia mueve su feeder**: entra más pebble → sube el nivel de taza (LIT505 / LIT705) → sube la potencia hasta el setpoint.
- **Dos regímenes** (figura 12):
  - *Hambrienta* (taza < 10 %, ~13 % del tiempo, episodios de ~10 min): la chancadora traga todo, el tonelaje lo pone el feeder, P ~140 kW bajo setpoint, ~0.56–0.60 kWh/t.
  - *Boca llena* (taza 40–85 %, 53–68 % del tiempo): P ≈ setpoint y no depende del tonelaje; el tonelaje es la capacidad = (SP − 115 kW) / E(CSS, nivel, pebble), ~0.71–0.83 kWh/t.
  - *Taza saturada* (> 85 %) casi no ocurre (< 0.5 %): la capacidad la fija la potencia, no la cámara.
- La energía específica **no es una propiedad fija** de la chancadora: depende del régimen (nivel de taza), del CSS, del perfil de manto y de la competencia del pebble.
- Potencia en vacío **115 kW** medida (chancadora ON, feeder OFF).


## CSS en línea (soft sensor con calidad) — figura 13 y salida/css_estado.json
- Ningún sensor mide el CSS de forma confiable: 3220CSS001/002 (contador de la taza, 0.41 mm por pulso/diente) y HY002_EM*.CSSSP no siguen a la plomada (corr ≈ 0).
- CSS vigente = última plomada (registro de Metalurgia o WhatsApp) con banda por antigüedad: < 12 h ±0.6 · 12–48 h ±1.5 · > 48 h ±3 mm.
- Avisos: (1) maniobra del contador de taza CR001 después de la última plomada, sin plomada que la confirme; (2) CSS implícito por la cámara del producto a > 4 mm de la plomada; (3) chancadora sin carga.
- El registro de Metalurgia fecha las plomadas al inicio del turno (07:00 / 19:00); WhatsApp trae la hora real.

## Cómo correr
Abrir **correr.ipynb** y ejecutar todas las celdas (el kernel de Data Lab ya tiene sesión de Seeq; un python suelto desde la terminal no).
Para re-extraer todo: `run_pipeline.main(forzar=True)`. Salidas en `salida/`:
- `01_recirculacion.png` · `02_r_vs_setting.png` · `03_sensibilidad_axb_granulometria.png` · `04_balance_hopper.png` · `05_circuito.png` · `06_paridad_css_fisico.png` · `07_camara_f13.png` · `08_una_chancadora.png` … `12_regimenes.png`
- `resumen.json` (todos los números), `eventos.csv`, `plomadas.csv`, `sensibilidad.csv`, `tags_usados.csv`

Evento válido: chancado en el mismo estado ≥ 45 min antes y después (paradas y arranques quedan balanceados), ambos SAG > 2 000 t/h, Δ fresca < 300 t/h, Δ retorno > 400 t/h.

## Interfaz
Versión 2 (cc/interfaz2.py + cc/interfaz2_plantilla.html): sala de control oscura en una página — Decisión (acción + 4 indicadores), Circuito (sinóptico con hopper, feeders, taza, potencia, CSS y forros por chancadora), Tendencias (12/24/48 h, medido vs modelo), Acciones (qué pasa si, plomada nueva, plomadas faltantes) y Análisis plegado. La v1 (cc/interfaz.py) queda como respaldo.
`salida/interfaz.html` — una sola página con el estado actual (CSS soft sensor, forros, circuito) y todas las figuras y validaciones. Se regenera en cada corrida. Abrir en DataLab: clic derecho → Open With → HTML Viewer (Trust HTML), o en el navegador `<DataLab>/files/carga_circulante_pebbles/salida/interfaz.html`. Solo lectura: no publica señales en Seeq.

La sección "Qué hacer ahora" recomienda configuración y CSS según las chancadoras que marques como disponibles: elige la que da el producto más fino (menor P80) procesando el pebble generado con el margen pedido; prefiere una sola en boca llena y usa ambas solo si una no alcanza. Capacidad = (setpoint − P0)/(E16·(CSS/16)^−n × dureza), con la dureza medida en las últimas 8 h; requerido = G0/(1 − r(CSS)). Se calcula en el navegador; no escribe nada.

Plomada nueva desde la interfaz: se guarda en entrada/plomadas_ioc.csv (fuente "ioc"). Se puede ingresar "ahora", por turno (fecha + A/B, misma regla que el registro de Metalurgia: WhatsApp del turno › tras la última maniobra del turno › inicio de turno) o con hora exacta. Hora asignada en modo "ahora": si no, CR001 = 5 min después de la última maniobra del contador en las 12 h previas, y si no hubo, la hora de ingreso (CR002 no tiene contador). La recomendación se recalcula al instante con ese CSS (dureza incluida); el soft sensor la toma en la próxima corrida. Para guardar, abrir la página directo en el navegador.

## Tiempo real
- tiempo_real.ipynb → tr.iniciar(): proceso en segundo plano (cc/tiempo_real.py) que cada minuto (hh:mm:20) trae los últimos 15 min de 14 tags (potencias, SP, feeders, nivel de taza, hopper, WIT018, WIT148, contador de taza, cámara), recalcula plomadas alineadas, estado del CSS y recomendación, y regenera salida/interfaz.html. Cada 60 min corre el pipeline completo. Ciclo ≈ 6–7 s.
- La página abierta detecta la versión nueva (interfaz.ver) y se recarga sola conservando scroll, disponibilidad y ajustes; no recarga si estás escribiendo una plomada. Indicador "En vivo" / "Sin actualizar".
- Solo lectura: no publica señales en Seeq. Sesión con token en ~/.ccp_token: si la página dice "Sin actualizar", correr refrescar_token.ipynb (o tr.iniciar()). Si el proyecto se reinicia, volver a correr tr.iniciar().
- Tags por excepción (feeders, SP, contador) se mantienen con su último valor hasta 6 h.

## Estructura
| Archivo | Rol |
|---|---|
| `config.yaml` | tags, ventanas, umbrales, períodos de parrillas, parámetros MP1250 |
| `cc/datos.py` | extracción Seeq a 2 min, caché pickle por mes |
| `cc/eventos.py` | detección de paradas/arranques, r por evento, IC bootstrap, curva de tránsito |
| `cc/plomadas.py` | plomadas: registro manual (`entrada/css_manual_limpio.csv.gz`) + chat WhatsApp (`entrada/whatsapp/`: .zip, .txt o .csv) |
| `cc/setting.py` | CSS vigente por evento, f13 de la mezcla, k por SAG, pendiente medida vs física |
| `cc/sensibilidad.py` | prueba de Axb e intermedios/gruesos de la faja al SAG sobre r |
| `cc/hopper.py` | balance dH/dt = a·generado − b·retorno → t por % |
| `cc/circuito.py` | capacidad MP1250, régimen, umbral de 1 chancadora, simulación del hopper |
| `cc/graficos.py` | figuras |

## Actualizar plomadas
Exportar el chat "Seguimiento y monitoreo variables molino SAG1" (sin multimedia) y dejar el `.zip` en `entrada/whatsapp/`. El parser reconoce `*CR 001* / Setting: 20.5 mm`, `- CR2: 16.2mm` y "se verificó el setting de la chancadora de pebbles 02, está en 18.1 mm".

## Supuestos y límites (defensa del proyecto)
- r se mide en transitorios (paradas/arranques); paradas 0.159 vs arranques 0.176 → ±0.01 de incertidumbre.
- Error de ganancia de balanzas (±2–3 %) sesga r en la misma proporción; revisar cero de WIT018 en cada calibración.
- Plomada por turno + desgaste entre calibraciones → pendiente medida (≈ +0.004/mm) menor que la física (≈ +0.010/mm).
- k depende del estado de parrillas de cada SAG: no es constante; el pipeline lo recalcula con los eventos.
- Capacidad: validada para una chancadora a boca llena (ratio 0.98 CR001); el modo 2 chancadoras simultáneas tiene poca historia (≈5 % del tiempo) y sigue siendo extrapolación.


### Soft sensor de CSS (fig. 13, salida/css_soft_sensor.csv, salida/plomadas_alineadas.csv)
- CSS(t) = última plomada **alineada**; 0 si la chancadora está parada (< 200 kW sostenido ≥ 30 min). Banda (RMSE medido última→siguiente plomada, mar–sep 2026): CR001 ±1.1 / 1.7 / 4.2 · CR002 ±1.4 / 3.0 / 4.0 mm (< 12 h / 12–48 h / > 48 h). Aviso de cambio de forros si el contador salta > 100 pulsos.
- Alineación del registro de Metalurgia (sellado al inicio de turno): WhatsApp del turno › 5 min después de la última maniobra del contador en el turno (CR001) › inicio de turno.
- El contador de pulsos NO se integra: ~−4 pulsos/turno (≈ −26 cada 3 días) son compensación del desgaste; sumarlos a 0.41 mm/pulso lleva el error de predecir la siguiente plomada de 1.1 a 2.7 mm (backtest mar–sep 2026, n = 255). Se usa como alerta: maniobra sin plomada en 12 h.
- Mezcla plomada + cámara (peso cámara w por antigüedad, backtest may–sep 26, n = 56–73): w = 0.2–0.3 baja el error de 0.85 → 0.77 mm (< 12 h) y 0.92 → 0.86 mm (12–24 h); a 24–48 h empeora (0.76 → 1.0, n = 5). Ganancia < 0.1 mm: no se integra al soft sensor; la deriva de la cámara desde la plomada se muestra como referencia y genera aviso si supera 2 mm con plomada > 12 h.
- Cámara del producto: no mejora (sola 2.4 mm; mezclada 20 % 0.85 → 0.78, no robusto con WhatsApp) → solo referencia.

### Seteos físicos (señal del equipo)
- El motor del hidroset (3220HY002_EM / _EM2, DOL.FBKFWDOUT) arranca solo al setear: ~1.1 arranques/día por chancadora, concentrados a las 08–11 h y 19–22 h (inicio de turno). Un seteo completo (30-sep 08:59–09:05) = parada del motor principal ~6 min + contador de taza a −97 y reseteo a 0 + HY002 2 min + HY003 8 min.
- Uso: hora real de la plomada del registro (prioridad WhatsApp › seteo del hidroset › maniobra del contador › inicio de turno); aviso "seteo sin valor registrado"; aviso cuando la plomada del registro no coincide con un seteo (44 % de las manuales desde may-26: medición sin ajuste o valor copiado).
- Ajuste menor = parada corta del motor principal + pulsos del contador sin HY002 (p. ej. 29-sep 14:45, −6 pulsos): mueve el CSS 1–3 mm, no es calibración.

- Reproceso con seteos (may–sep 26): las plomadas manuales SIN seteo en su turno (64 CR001 / 28 CR002) no se descartan — quitarlas empeora el error de la siguiente plomada (CR001 1.05 → 1.27 mm; CR002 2.11 → 2.26): son mediciones sin ajuste (33 % copias exactas del valor previo, el resto cambia). Alinear por seteo no cambia el error (±0.05 mm). Lo que sí revela la señal: 27 % (CR001) y 29 % (CR002) de los seteos no tienen plomada registrada en ninguna fuente → esa es la brecha que persigue la alerta "seteo sin valor registrado".

### Cambio de forros y desarmes (fig. 14, salida/cambios_forros.csv, salida/css_backtest.csv)
- Forros nuevos = la columna H del registro de Metalurgia salta > +100 (arranque = fin de la parada ≥ 4 h previa). CR001 histórico (sin H): salto del contador > 500 pulsos en parada ≥ 4 h.
- Desarme sin forros nuevos (trip, mantenimiento): el CSS vuelve cerca del set previo (±1.5 mm, 4 casos CR001) → no se aplica curva; banda ±3 mm hasta plomada.
- Asentamiento con forros nuevos, ajustado por mínimos cuadrados ponderados sobre la mediana diaria (solo arranques que abrieron ≥ 3 mm):
  CR001 15.8 + 11.4·e^(−t/57 h) (10 eventos) · CR002 17.5 + 10.1·e^(−t/34 h) (3 eventos, preliminar).
- CSS ≥ 20 mm fuera de la ventana post-cambio existe (11 de 41 plomadas en CR001, 11 de 25 en CR002): aperturas deliberadas → no se usa el CSS alto para inferir cambio.
- Backtest: cruzando el arranque CR001 6.3 → 4.1 mm, CR002 9.7 → 0.8 mm (n = 3, en muestra); 10 días después 2.0 → 1.9 / 1.6 mm.

### Vida de forros (fig. 15, cc/forros.py, salida/vida_forros.json)
- H (registro de Metalurgia) baja con el desgaste: ~490–500 con forros nuevos; el cambio se hace con H ≈ 276 mm (261–288, 6 campañas; mínimo de planta 260 mm) → ~220 mm de recorrido útil; CR001 ≈ 0.42 mm/MWh, CR002 ≈ 0.6 mm/MWh.
- Estimación: H = H0 − a·MWh^0.8 por campaña (MWh = energía acumulada de la chancadora; operar más acelera el cambio automáticamente).
- Pronóstico del cambio: extrapolar hasta H = 283 al ritmo de MWh de los últimos 7 días (y escenario "opera sola" 17 MWh/día).
  Backtest: RMSE 6.9 días, sesgo −3 días, 61 % dentro de ±5 días, con 23 días de anticipación media.
- Qué es H: altura del mantle en mm, medida con wincha; baja con cada ajuste de la rosca de la taza. Cada cierre para compensar desgaste baja H → H acumula el desgaste; por eso sigue a la energía (desgaste ∝ energía) y el cambio ocurre al fin de recorrido útil (H ≈ 283).
- El contador de pulsos acompaña a H (r² 0.86–0.96 por campaña) pero con 0.2–0.75 de H por pulso y sin relación día a día (r = −0.13): no registra todas las maniobras → la energía es mejor estimador. Motores de ajuste (HY002_EM/EM2, XM, HY003/004) tampoco dan una relación estable.
- Aviso de coherencia: si el H registrado se aleja > 30 del esperado por la energía de la campaña, se pide verificar la medición y se agrega el escenario con H esperado.
- Dos escenarios: a de la campaña en curso (mejor backtest) y a típico de la chancadora (CR002 desgasta ~1.4× más rápido por MWh que CR001).

- Fuentes de H: registro de Metalurgia (sello de turno) + WhatsApp "Altura de vida remanente del bowl" con hora real (entrada/whatsapp/altura_bowl_whatsapp.csv; 179 lecturas abr–sep 26; plomadas.leer_altura_whatsapp lee chats .zip/.txt nuevos). El registro copia el WhatsApp (diferencia mediana 0 mm); digitaciones > 40 mm fuera de la mediana local se descartan.

### Qué determina el desgaste (salida/desgaste_por_campana.csv)
- Intervalos de 3 días (61, may–sep 2026): ΔH = E·(0.52 − 0.06·MWh_acum/100 + …). Energía y edad del forro significativos; % taza vacía, CSS y chancadora NO (t < 1.4) y no mejoran fuera de muestra.
- A nivel campaña, las dos campañas CR002 más rápidas (0.62–0.66 mm/MWh) tuvieron 43–48 % del tiempo con taza vacía: hipótesis, no confirmada.

## CSS del equipo: qué dice el hidroset cuando hay un seteo sin plomada

Pregunta: si nadie reporta la plomada tras un seteo, ¿puede el modelo leer al equipo y ajustar el CSS solo?

- **Setpoint del HMI (HY002_EM*.CSSSP.SP_OUT)**: el operador escribe el CSS objetivo antes de setear. Contra plomadas WhatsApp
  (independientes del registro de Metalurgia, que repite valores), seteos abr–sep 2026:
  - CR002 (n=48): |SP − plomada| mediana **0.1 mm**, 90 % dentro de ±1 mm, 98 % dentro de ±2. Si el SP cambió en el seteo (n=19): 0.1 mm, 84 % ±1, 100 % ±2.
    Persistir la plomada anterior (lo que hacía el soft sensor): 0.55 mm, 69 % ±1 → **el SP es el mejor estimador** en un seteo sin plomada.
  - CR001 (n=10, el tag se historiza desde ago-26): SP 0.15 mm, 100 % ±1. Pero el SP queda fijo cuando el operador setea a mano
    (26–30 sep: SP 18 mientras la plomada fue 20.5 → 21.8 → 21.0) → solo se usa si cambió en la ventana del seteo, o si el PV terminó en el SP
    ("cero + abrir al SP": el contador queda en 44 pulsos = 18.04 mm cuando SP = 18; 3/3 casos dentro de ±1 mm).
- **Contador de dientes (CSS001/002, CSSSP.PV_IN)**: 6–10 % dentro de ±1 mm → no sirve como CSS. El operador resetea el contador en
  distintos puntos del procedimiento (a veces en el contacto metal-metal, a veces en la posición final), y las maniobras sin HY002 FWD
  (marcha inversa, no historizada) mueven la taza sin que el contador sea trazable a un cero conocido.
- Regla implementada (css_linea.css_equipo / plomadas_equipo): seteo operativo sin plomada en las 8 h siguientes → ancla fuente **"equipo"**
  con CSS = SP del hidroset y banda ±0.7 mm ("sp cambiado" o "automático"); en CR002 también con SP vigente sin cambio (banda ±1.0).
  La interfaz lo marca en ámbar ("seteo sin plomada: CSS tomado del SP del hidroset — confirmar con plomada") y muestra el SP vigente del
  hidroset en cada tarjeta; si la plomada difiere del SP en >2 mm en ese seteo, avisa. Salidas: salida/css_equipo.csv, css_equipo_backtest.csv/.json.

## Modo deriva (CSS = ancla + w·horas en carga): descartado

La cámara del producto muestra un salto mediano de −1.3 mm en cada seteo de CR001 (el seteo "cierra"), lo que sugería que el CSS se abre
~0.07 mm/h entre seteos. Backtest contra plomadas WhatsApp sin seteo intermedio (ancla = plomada WhatsApp o con seteo):

| w (mm/h) | CR001 |err| med (n=25) | CR002 |err| med (n=21) |
|---|---|---|
| 0 | **0.20** | **0.50** |
| 0.03 | 0.53 | 1.17 |
| 0.07 | 0.74 | 1.18 |

El mejor w es 0 en ambas: entre seteos el CSS **no se abre de forma medible en <24 h** (pendiente robusta −0.04 / −0.06 mm/h, dentro del
ruido). El salto de la cámara en el seteo refleja también cambios de alimentación, no solo desgaste. Lo que sí abre el CSS son las
**maniobras** (pulsos sin HY002 FWD) y los **seteos no reportados**: por eso el modelo ancla en el SP del hidroset y avisa en cada maniobra,
en vez de sumar una deriva por horas. Una plomada repetida en el registro sin seteo ni maniobra sigue siendo un valor copiado, no una medición.

Evidencia de que la apertura real existe pero no es proporcional a las horas: el 29-sep turno B (sin seteo) la cámara subió +2.4 mm en 12 h
(18.3 → 20.7 mm relativo) y el seteo del 30-sep 09:02 la bajó 3.8 mm (20.9 → 17.1); la plomada posterior fue 21.0, así que antes del seteo el
CSS real estaba en ~24–25 mm, no en los 21.8 del registro. Por eso el aviso de deriva de cámara (>2 mm desde la plomada, edad >12 h) es la señal
operativa de "CSS abierto": pide seteo/plomada en vez de asumir un valor.
