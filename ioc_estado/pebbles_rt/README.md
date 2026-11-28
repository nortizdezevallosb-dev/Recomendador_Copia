# pebbles_rt — servicio de 1 minuto del modelo de pebbles (SAG1 / SAG2)

Lleva a línea el modelo de pebbles ya validado (híbrido: balance de masa en rango pebble + gradient boosting
con signos restringidos + ancla Kalman rezagada 1 h). **No re-modela nada**: usa los artefactos entrenados.

## v4 (2026-09-26) — reentrenado con "cómo se alimenta el molino"

**Qué cambió**
- GB reentrenado (la física, r_c, f_c y z_ref son los mismos del v3). Variables nuevas: `vaiven`, `cortes60`,
  `pila_baja`, `deficit_kt` (IOC.PILE31.DEFICIT_T) y `pos_ext` (extracción por los feeders de los extremos). Ver `alimentacion.py`.
- **TPH sin picos** en toda la línea (balance de masa, GB y máscara de operación), con un filtro **causal**
  (solo pasado; el CE usa uno centrado que aquí no sirve porque el servicio puntúa hasta el último minuto).
- Entrenado con TODA la historia hasta el 15-sep-2026 (el v3 llegaba al 14-ago). SAG1 700 árboles / SAG2 300 (elegidos en VAL).
- Banda: p05–p95 del residuo con ancla en la prueba (15-ago→15-sep): SAG1 ±21 %, SAG2 ±14 %.
- El pipeline de entrenamiento ahora se reproduce desde los parquet crudos con el mismo código del servicio: `_modelo/v4/`.
  El v3 dependía de un caché que no venía en el paquete.

**Validación** (error horario medio del esperado CON ancla, %; mismo pipeline, solo cambian las variables)

| Origen móvil (entrena hasta el corte, prueba el mes) | may | jun | jul | ago | media |
|---|---|---|---|---|---|
| SAG1 réplica v3 | 6.55 | 8.57 | 10.18 | 7.12 | 8.11 |
| **SAG1 v4** | 6.30 | 8.77 | 8.92 | 6.81 | **7.70** |
| SAG2 réplica v3 | 7.32 | 6.22 | 5.68 | 4.55 | 5.94 |
| **SAG2 v4** | 7.48 | 6.23 | 5.78 | 4.59 | **6.02** |

Sin ancla (respaldo si falla la ZV), media horaria: SAG1 15.4 → 15.4 · SAG2 9.5 → 9.2 %.
Contra el v3 en producción, en la prueba 15-ago→15-sep (con ancla): SAG1 6.72 → 6.78 % por minuto, 6.19 → 6.30 % por hora,
**1.64 → 1.14 % por día**; SAG2 4.59 → 4.60, 4.47 → 4.49, **1.53 → 1.04 %**.

**Lectura honesta:** en SAG1 la alimentación ayuda (−5 % del error horario, 3 de 4 ventanas); en SAG2 es un empate:
su modelo ya tenía el nivel y la edad de la pila. Lo que más aporta es `pos_ext` (−3 a −4 % de pebbles al pasar la
extracción a los extremos) y, en SAG1, la pila baja (+2 % de pebbles bajo 70 %). Probado y descartado: nivel de pila
bruto en SAG1 (empeora sin ancla), peso 2× a minutos FULL (no mejora) y TPH bruto con las mismas variables.

**Picos de TPH y pebbles:** a diferencia de la potencia, la ZV sí acusa las bajas puntuales de 1–3 min
(−11 % a los 5 min en SAG1, −4.5 % en SAG2; se recupera en ~10 min): son huecos reales de alimentación, cortos.
Las alzas puntuales casi no mueven la ZV (+2 %). Con el filtro, esas bajas quedan en el residuo, no en el esperado.

**Equivalencia servicio ↔ batch v4** (`prueba_equivalencia_v4.py`, 12 h en ciclos de 5 min, parte sin ancla):
SAG1 mediana 0.06 %, p95 0.55 %, máx 0.9 % · SAG2 0.00 %.

**Volver al v3:** copiar `05_pebbles/pebbles_final/modelo_HIBR_SAG{1,2}.joblib` (vienen en el zip, idénticos a los del v3) a
`modelos/v3/`; en `config.yaml` `gb: v3/modelo_HIBR_SAG{L}.joblib`, `filtrar_picos_tph: false` y las features de
`modelos/v3/features_v3.json`; copiar `modelos/v3/ancla.json` a `modelos/`; resembrar.

## Qué garantizaba el v3 (verificado)

| Garantía | Evidencia |
|---|---|
| **Equivalencia con el batch** | SAG1: máx 19.0 t/h (3.2 %), mediana 4.2 t/h · SAG2: máx 6.7 t/h (1.7 %), mediana 3.0 t/h (6 h, minuto a minuto, modelos finales) |
| **Tolerancia al atraso de balanza** | Con 7 min de atraso: máx 20.8 / 8.4 t/h. Se puntúa hasta el último minuto CERRADO con dato |
| **Recuperación de huecos** | Hueco de 40 min: repone los 41 minutos y el resultado no cambia frente al ciclo normal |
| **Variables idénticas al entrenamiento** | 129 de 135 columnas con diferencia ≤ 0.0002; las 6 restantes son estados físicos que el servicio calcula |
| **Arranque en frío** | La masa en rango pebble converge < 0.1 % en 2 h desde cualquier valor inicial |
| **Sentido de giro** | Signo del torque con RPM > 6, sostenido en paradas: 99.98 % (SAG1) y 99.99 % (SAG2) de coincidencia con el entrenamiento |
| **Estado robusto** | Un NaN ya no vacía la masa (se sostiene); el acumulado de campaña no cuenta dos veces los minutos solapados |

## Qué NO garantiza

- **Igualdad exacta con el batch.** El servicio solo usa horas COMPLETAS para el ancla; el batch ve la hora entera
  de una vez. Eso deja hasta 1 h de desfase en la deriva y explica el residuo de 2–3 %.
- **Publicación en Seeq.** `FuenteSeeq` es una interfaz declarada, sin implementar: faltan el mapa de tags,
  el publicador de `IOC Modelos` y la firma con la que `motor_ioc` registra el servicio.
- **Déficit de evacuación.** `DEFICIT_EVACUACION_PCT` todavía no se calcula: requiere las referencias de campaña
  (inicio limpio y campaña de comparación) en `estado/`, y no está disponible las 3 primeras semanas de una campaña.
- **Pronóstico.** No hay modelo validado de predicción a futuro; el servicio publica solo el minuto actual.
- **Campaña nueva.** Al relinear, el factor φ de la campaña nueva no existe hasta tener semanas de datos:
  el ancla absorbe la diferencia, pero conviene marcarlo.

## Instalación y uso

```bash
pip install "scikit-learn==1.8.0" "pyarrow-hotfix>=0.7" pyyaml joblib pandas numpy

python servicio_pebbles.py --inicializar --hasta "2026-09-14 06:00"   # siembra 3 días + acumulados de campaña
python servicio_pebbles.py --sin-publicar --hasta "2026-09-14 08:00"  # puntúa y escribe CSV en salida/
python servicio_pebbles.py --ciclo                                    # ciclo idempatente (publica; requiere FuenteSeeq)
python prueba_equivalencia.py "2026-09-14 06:00" 6 5                  # equivalencia: normal, con atraso y con hueco
```

`--inicializar` recorre 3 días con la MISMA ventana rodante del servicio (no una pasada larga) para que el ancla
llegue al mismo estado que tendrá en línea, e inicializa los acumulados de bolas desde el inicio de campaña.

### Para agregarlo al motor (`motor.yaml`)

```yaml
servicios:
  - nombre: pebbles
    modulo: pebbles_rt.servicio_pebbles
    funcion: servicio_motor        # firma (ahora, minutos) -> dict por línea; tope 180 min
    orden: 5                       # después de stockpile, geometría, CE y potencia
```
**Pendiente de confirmar contra `potencia_rt`:** la firma exacta y el contrato de retorno.

## Publicación (`IOC Modelos`, prefijo `IOC.PEB.SAG{L}`)
`REAL_TH`, `ESPERADO_TH`, `BANDA_INF_TH`, `BANDA_SUP_TH`, `RESIDUO_TH`, `DESVIACION_PCT`, `EXCLUIR`,
`MASA_RANGO_PEBBLE_T`, `DERIVA_ANCLA_PCT`. Las columnas totalmente vacías se omiten (Seeq no crea señales sin datos).
Faltan `DEFICIT_EVACUACION_PCT` y `RESPALDO_BALANZA`.

## Configuración relevante (`config.yaml`)
- `retraso_balanza_min: 7` — atraso de la ZV al historian.
- `ventana_min: 300` — 240 min de convergencia de la masa + 60 de ventanas móviles.
- `dias_siembra_ancla: 3` — el ancla tiene memoria efectiva de 5 h; 3 días es margen de sobra.
- `r_c_por_linea: {SAG1: 0.25, SAG2: 0.25}` — r_c COMÚN, igual que en los artefactos reentrenados. f_c también común (0.12).
- `inicio_campana` por línea — necesario para los acumulados de bolas; hoy se configura a mano.

## Estructura
`nucleo.py` (variables, física con estado, ancla, motor) · `fuente.py` (parquet implementado, Seeq declarado) ·
`servicio_pebbles.py` (CLI y ciclo) · `prueba_equivalencia.py` · `config.yaml` · `estado/` · `modelos/`

## Modelo final (reentrenado 22-sep-2026)
Sin dependencias de mediciones que no existen (área abierta/taponamiento frecuente, granulometría del producto
chancado, CSS, granulometría de alimentación comparable, grind-out):
- **f_c = 0.12 común a ambas líneas.** El mismo stockpile alimenta a los dos SAG; la diferencia entre molinos
  vive en la descarga (k_d): SAG1 kd0 = 0.143 con a_R = 4.38 · SAG2 kd0 = 0.074 con a_R = 5.61.
- **r_c = 0.25 común**, declarado como supuesto acotado (0.15–0.50 por CSS y zaranda de 13 mm).
- **Taponamiento, slots, Jb/Jc y curvas de potencia quedan FUERA** del modelo de producción.

| Molino | Modelo | R² 1 min | Error/min | Error/hora | Error/día | Picos | En banda |
|---|---|---|---|---|---|---|---|
| SAG1 | sin ancla | 0.37 | 10.5 % | 10.4 % | 9.1 % | 56 % | — |
| SAG1 | con ancla | 0.64 | 6.8 % | 6.2 % | 1.7 % | 56 % | 87 % |
| SAG2 | sin ancla | 0.64 | 6.6 % | 7.3 % | 5.9 % | 79 % | — |
| SAG2 | con ancla | 0.79 | 4.6 % | 4.7 % | 1.7 % | 79 % | 94 % |

El "sin ancla" usa el MISMO modelo sin la corrección del Kalman (ya no hay una variante aparte sin bolas).
