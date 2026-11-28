> **Instalación y operación: seguir `PASO_A_PASO.md` en la raíz del paquete.** Todo lo que habla con Seeq se corre
> desde notebooks (la terminal no tiene sesión) y el ciclo de cada minuto lo corre `07_motor_ioc` dentro del Flask
> (DataLab no deja programar notebooks a menos de 15 min). Las instrucciones de programar notebooks cada minuto o de
> `nohup` que aparecen abajo quedaron reemplazadas.

# Stockpile v3.1 — instalación en Seeq DataLab (ciclo cada 1 minuto)

## Cómo corre cada minuto
`servicio_v31.py` es un proceso continuo que dispara el ciclo en hh:mm:15 de cada minuto,
calcula hasta hh:mm:00 y publica. Un ciclo tarda ≈ 1,5–2,5 s (la primera vez ≈ 10 s por la lectura de 48 h).
`vigilante_v31.ipynb`, programado cada 5 minutos, relanza el servicio si su latido
(`salida/latido.json`) tiene más de 3 minutos.

    cd /home/datalab/pile_v31
    mkdir -p log && nohup python servicio_v31.py >> log/servicio.log 2>&1 &
    # en DataLab, una vez, dentro de vigilante_v31.ipynb:  spy.jobs.schedule('every 5 minutes')

Alternativa sin proceso continuo: `motor: notebook` y programar `ciclo_v31.ipynb` con
`spy.jobs.schedule('every 1 minute')`. No usar las dos a la vez (el bloqueo evita choques, pero no tiene sentido).
Para detener el servicio: `pkill -f servicio_v31.py`.

## Qué hace cada minuto
1. Lee de Seeq solo las últimas 6 h a 1 min y las une a la caché de 48 h (`cache/datos_1min.parquet`).
   La relectura de 6 h recoge leyes de mina que llegan tarde. Si la caché falta o tiene un hueco,
   relee las 48 h completas. Borrar la caché nunca rompe nada.
2. Recalcula el modelo completo sobre 48 h a 1 min (≈ 1,5–2,5 s). No hay estado del modelo.
3. Publica los últimos 5 minutos (se sobrescriben: un minuto perdido no deja hueco).
4. La alarma de balance (7 días a 10 min) se relee una vez por hora.
5. Un bloqueo (`cache/ciclo.lock`) impide que dos ciclos corran a la vez; si el anterior sigue
   corriendo, el minuto se salta.

## Señales (prefijo según `servicio.modo`)
- `shadow` (por defecto): **IOC.PILE31.\*** — convive con el servicio actual sin pisarlo.
- `produccion`: **IOC.PILE.\*** y además los nombres heredados de `compatibilidad`
  (CU_CABEZA_EST, CU_PRON_60, CU_PRON_120, COBERTURA, ETA_P10/P50/P90, SALUD).

| Sufijo | Contenido |
|---|---|
| `<VAR>_ALINEADO` | 13 variables de mina alineadas al molino |
| `<VAR>_P60`, `<VAR>_P120` | Las 13 proyectadas (Cu también `CU_P30`) |
| `CU_ALINEADO_CORR`, `CU_PLANTA_P30/P60/P120` | Cu corregido y pronóstico del analizador |
| `ETA_P10/P50/P90` | Minutos que tardará en llegar al molino lo que entra ahora (residencia p10/p50/p90) |
| `COBERTURA`, `FRAC_EN_PILA_P60/P120` | Cobertura de la ley y fracción proyectada que ya está en la pila |
| `DEFICIT_T`, `ESTADO_CRATERES` | 0 llenándose · 1 balanceada · 2 abriéndose · 3 abiertos |
| `CONFIANZA`, `PUBLICABLE` | 0 alta · 1 media · 2 cráteres · 3 señal plana · 4 cobertura · 5 no publicable |
| `RESIDENCIA_MEDIA_MIN` | Tiempo de residencia medio de la pila en este momento (τ̄) |
| `EDAD_SALIDA_P10/P50/P90` | Hace cuánto entró el material que sale ahora (global) |
| `EDAD_SALIDA_SAG1_P50`, `EDAD_SALIDA_SAG2_P50` | Lo mismo por línea |
| `SALUD` | 0 ok · 1 cobertura parcial · 2 ley de mina atrasada > 30 min · 3 alarma de balance · 4 no publicable |
| `LATENCIA_LEY_MIN` | Minutos desde el último valor de Cu mina |
| `ALARMA_BALANCE`, `T_POR_PUNTO` | Radar o pesómetros fuera de banda |
| `FINOS_SAG1/2_P60/P120` | Finos esperados con el reparto actual |

## Pasos
1. Copiar la carpeta a `/home/datalab/pile_v31/`.
2. Los tags ya están en `config.yaml` (tomados de la configuración del servicio actual).
3. Primera prueba, sin publicar:
   `python ciclo_v31.py --sin-publicar`
   La primera vez lee 48 h completas (más lento); desde la segunda solo 6 h.
   Revisar en el log `lectura` y `total` en segundos, y `salida/ahora.json`.
4. Verificar en el log la línea `latencia=`: si la ley de mina llega con más de 30 min de atraso,
   `SALUD = 2` y la anticipación real es menor.
5. Lanzar `servicio_v31.py` y programar `vigilante_v31.ipynb` cada 5 minutos.
6. Dejar `modo: shadow` mientras se compara contra el servicio actual. Para pasar a producción:
   detener el servicio anterior (o su publicación de COBERTURA / ETA / CU_*),
   cambiar `modo: produccion` y listo: no hay que reiniciar nada.

## Diferencias con el servicio actual
- Paso del modelo 1 min (antes 10 min). Validado sobre 2,7 años a 1 min; resultado idéntico
  entre ciclo en ventana y corrida histórica.
- Sin archivo de estado ni calentamiento de 42 h: basta con que existan 48 h de datos en Seeq.
- `nivel_minimo` = 60 % (el servicio actual usa 45 %): con datos a 1 min la alineación se pierde
  bajo 60 % (r = 0,09).
- El total del chancado es el totalizador 2730WIC058; 2610WI001/101 solo ponderan la
  granulometría de cada faja, igual que en el servicio actual.
- RunStop (.HLT) con `runstop_invertido: false`, igual que el servicio actual.

## Replay y pruebas
    python ciclo_v31.py --fuente parquet --datos <carpeta_parquet> --ts "2026-06-12 10:00"
    python -m pytest tests -q            # 11 pruebas: modelo, Seeq simulado y servicio por minuto
    python herramientas/equivalencia.py  # ventana vs histórico

## Mantenimiento
- Corrección afín: recalibrar cada trimestre con `herramientas/correr_historico.py`.
- Sensor de finos: `correr_historico.py` reentrena `finos_gbm.joblib` → copiar a `pile_v31/artefactos/`.
