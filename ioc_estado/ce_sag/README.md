# ce_sag — Modelo de consumo específico SAG1 / SAG2

IOC Quellaveco · versión `2026.09.22` · Python ≥ 3.10

Estima minuto a minuto cuánta energía **debería** estar consumiendo cada SAG por tonelada,
dado el mineral y el estado del molino, y lo publica en Seeq junto a lo que realmente consume.
Sobre el mismo núcleo responde what-if ("¿qué pasa si el Axb baja 20 %?") y diagnóstico
("¿qué explicó que el CE cayera esta semana?").

| función | modelo | dónde |
|---|---|---|
| Seguimiento en línea | bloque físico + capa ML, ancla 24 h / rezago 1 h | señales `CE_SAG{L}_*` en Seeq, cada minuto |
| Pronóstico desde el plan de mina | solo mineral, ancla rezagada 24 h | señal `CE_SAG{L}_CE_mineral` |
| What-if | bloque físico, ancla congelada, **sin ML** | notebook 04 · `POST /api/ce/whatif` |
| Diagnóstico | bloque físico, ancla en fila aparte, **sin ML** | notebook 04 · `GET /api/ce/diagnostico` |

**Regla: ML para predecir, física para explicar.** Está impuesta en el código, no es una convención.

**Alcance de las variables.** Las dos capas usan solo mineral y molino. Nivel de pila, nivel de
hopper, feeders efectivos y generación de pebbles salieron de la capa ML en la v2026.09.22: son
del circuito, no del SAG, y costaban 0.04 pp (SAG1) y 0.03 pp (SAG2).

## Desempeño (validación con origen móvil, 4 ventanas de 60 días)

| | SAG1 | SAG2 |
|---|---|---|
| RMSE a 1 min | **8.96 %** | **9.42 %** |
| MAPE a turno / día | 4.29 / 3.10 % | 4.74 / 3.68 % |
| sesgo | +0.26 % | +0.81 % |
| mejora de la capa ML sobre el físico | 9.35 → 8.96 %, gana 4/4 | 10.03 → 9.42 %, gana 4/4 |
| pronóstico (solo mineral), RMSE / MAPE día | 13.22 / 6.70 % | 13.82 / 7.38 % |
| cobertura (minutos que pasan calidad de dato) | 67.4 % | 65.1 % |

Detalle completo en `artifacts/<versión>/reporte_validacion.json` y en `MODEL_CARD.md`.

## Estructura

```
config/
  config.yaml          relineos, constantes, filtros, ancla, ML, compuertas — todo lo operativo
  tags.yaml            nombre canónico -> ítem de Seeq  (COMPLETAR antes de desplegar)
ce_sag/
  config.py            carga y valida la configuración
  features.py          variables y filtros: UNA función para entrenar y para puntear
  model.py             núcleo: ajuste, ancla, predecir, whatif, diagnostico, excursiones
  io/                  adaptadores de datos: seeq.py (producción), parquet.py (offline)
  pipeline/
    entrenar.py        entrena + origen móvil + LOCO + compuertas + versionado
    puntear.py         scoring en línea cada minuto, con estado persistente
    contador_mt.py     Mt molidos por campaña (reloj de desgaste)
    deriva.py          ¿el modelo sigue acertando?
  api/blueprint.py     Flask: montar en el AppScore
notebooks/             00 verificar tags · 01 entrenar · 02 inicializar · 03 scoring · 04 what-if
tests/                 16 pruebas, incluida la equivalencia scoring-en-línea = batch
artifacts/<versión>/   modelos entrenados + reporte de validación;  ACTUAL = versión publicada
estado/                contador de Mt y buffer de residuos del scoring (no versionar)
```

## Despliegue en DataLab

1. Copiar el proyecto a `/home/datalab/.ioc_src/ce_sag/` (oculto para usuarios con permiso Read).
2. `pip install -r requirements.txt`
3. Completar `config/tags.yaml` con los ID de Seeq. Correr **00_verificar_tags**.
4. Confirmar en `config/config.yaml` la fecha del relineo SAG2-C7 (marcada PENDIENTE).
5. Correr **01_entrenar** (o usar los artefactos incluidos, entrenados hasta 15-sep-2026 07:00).
6. Correr **02_inicializar_scoring** una vez.
7. Abrir **03_scoring_programado** y ejecutar la primera celda: queda agendado cada minuto.
8. Opcional: montar el blueprint en el AppScore (ver `ce_sag/api/blueprint.py`).

Operación diaria, fallas y reentrenamiento: `RUNBOOK.md`.

## Pruebas

```
python -m pytest -q
```

La prueba que más importa es `test_scoring_en_linea_igual_a_batch`: corre el scoring minuto a
minuto con un atraso de 100 min en medio y exige que coincida con el modelo validado a 1e-6.
Sobre los 2 últimos días de datos reales la diferencia máxima es 5e-7.

## Señales publicadas (por línea, datasource `IOC Modelos`)

| señal | unidad | qué es |
|---|---|---|
| `CE_SAG{L}_CE_obs` | kWh/t | potencia / TPH |
| `CE_SAG{L}_CE_esperado` | kWh/t | lo que el modelo espera (híbrido) |
| `CE_SAG{L}_p5`, `_p95` | kWh/t | banda del 90 % |
| `CE_SAG{L}_desviacion_pct` | % | (obs / esperado − 1) · 100 — **la señal para el scorecard** |
| `CE_SAG{L}_fuera_banda` | 0/1 | obs fuera de p5–p95 |
| `CE_SAG{L}_ancla` | ln | nivel que el modelo no explica (estado del molino) |
| `CE_SAG{L}_CE_mineral` | kWh/t | CE esperado solo por mineral (pronóstico) |
| `CE_SAG{L}_W` | t | peso corregido por desgaste de revestimiento |
| `CE_SAG{L}_phi_c` | — | fracción de velocidad crítica con D efectivo |
| `CE_SAG{L}_Mt` | Mt | Mt molidos en la campaña |
| `CE_SAG{L}_razon` | código | 0 ok · 1 detenido · 2 zaranda · 3 trip de faja · 4 mineral no publicable · 5 CE fuera de rango · 6 entrada faltante |
