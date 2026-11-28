# Runbook — operación del modelo de CE SAG

## Rutina

| cuándo | qué | cómo |
|---|---|---|
| cada minuto | scoring y publicación | automático, notebook 03 agendado |
| diario | revisar deriva | `python -m ce_sag.pipeline.deriva` sobre las señales publicadas, o mirar `CE_SAG{L}_desviacion_pct` en Seeq |
| en cada relineo | agregar la fecha en `config.yaml` **antes** de arrancar el molino | el contador de Mt se reinicia solo al cruzar la fecha |
| al cerrar cada campaña | reentrenar | notebook 01; subir `version_modelo` antes |
| en cada parada | registrar par operación–estático de peso | 10–30 min después de detener, bombas de lubricación encendidas |

## Qué mirar en Seeq

- **`CE_SAG{L}_desviacion_pct`** es la señal operativa. Sostenida sobre +10 % por un turno =
  el molino consume bastante más de lo que el mineral justifica: revisar carga, bolas, parrillas.
- **`CE_SAG{L}_ancla`** creciendo durante días = algo del molino cambia y el modelo no lo ve
  (recarga de bolas, taponamiento, calibración de balanza). No es una causa, es una pista.
- **`CE_SAG{L}_razon`** distinto de 0 = ese minuto no se punteó y dice por qué.

## Fallas y qué hacer

| síntoma | causa probable | acción |
|---|---|---|
| no aparecen señales nuevas | job detenido o sesión de Seeq vencida | revisar el job en DataLab; renovar token; al volver recupera solo |
| `CE_esperado` NaN con `razon = 6` | tag de entrada sin datos | notebook 00 para ver cuál; revisar en Seeq |
| `razon = 4` por horas | el stockpile v3.1 no está publicando mineral | revisar ese modelo primero: este depende de él |
| `razon = 2` por horas | zaranda detenida o tag congelado | confirmar con operaciones |
| salto brusco del `CE_esperado` en un relineo | fecha de relineo no cargada en config | agregar la fecha y correr notebook 02 para re-inicializar el contador |
| `RuntimeError: Contador sin inicializar` | primer arranque o se borró `estado/` | notebook 02 |
| deriva en ALARMA | ver tabla siguiente | |
| advertencia "atraso de más de 24 h" | el job estuvo caído | recupera todo solo; revisar por qué se cayó |

**Deriva en ALARMA** (RMSE 7 días > 13 % o |sesgo| > 4 %):

1. ¿Coincide con un relineo? Verificar la fecha en `config.yaml`. Es lo más común.
2. ¿Hay un tag de entrada congelado o recalibrado? Revisar `W` y `phi_c`: un escalón en `W` sin
   relineo suele ser recalibración de balanza.
3. ¿Cambió el mineral fuera del rango entrenado? Comparar Axb y BWI con `rango_entrenado` en el JSON.
4. Si nada de lo anterior: reentrenar (notebook 01).

## Reentrenamiento

1. En `config.yaml`: subir `version_modelo`; agregar el último relineo si falta; agregar un corte
   de origen móvil nuevo al final de `cortes_origen_movil`.
2. Notebook 01. Si alguna compuerta falla, **no publica**: los artefactos quedan en
   `artifacts/candidatos/<versión>/` y el scoring sigue con la versión anterior.
3. Si publica, `artifacts/ACTUAL` apunta a la nueva versión. El scoring la toma en la
   siguiente corrida; no hace falta re-inicializar.
4. Volver a una versión anterior: escribir su nombre en `artifacts/ACTUAL`.

## Reglas que no se rompen

- **ML para predecir, física para explicar.** No usar la capa ML para what-if ni diagnóstico.
- **Nunca** agregar como variable %sólidos, agua, velocidad de feeders, torque ni kg de bolas
  por tonelada: contienen TPH o potencia y el modelo aprende la división, no el proceso.
- **No ajustar** k de acero, tara ni densidad de carga con los datos: no son identificables.
- **No publicar** llenado en puntos de Jc a partir de este modelo.
- **No borrar** `estado/` con el scoring corriendo: se pierde el contador de Mt.

## Migración a ADX / Databricks

Solo cambia la capa de datos. Implementar `FuenteDatos` (`ce_sag/io/base.py`) con `leer` y
`escribir` sobre ADX, escribir el mapeo de tags equivalente, y cambiar la fuente en los
notebooks. Modelo, variables, ancla y pruebas no se tocan. Correr `pytest` y la simulación de
equivalencia antes de cortar.
