# ce_sag — de la entrega 2026.09.22 a producción

Versión del modelo: **2026.09.22** (la capa ML dejó fuera las variables de circuito: nivel de pila, nivel de tolva,
feeders efectivos y generación de pebbles; costaban 0.04 pp en SAG1 y 0.03 pp en SAG2).

Lo que se le agregó al paquete para que corra en DataLab (no viene en la entrega):

1. **`config/tags.yaml` completo** con los tags PCS del catálogo (`0_Exportar_Data_Mina_v4`) y el mineral alineado
   desde el stockpile (`IOC.PILE31.*`, cambia a `IOC.PILE` al pasar a producción).
2. **Adaptador Seeq de producción** (`ce_sag/io/seeq.py`): búsqueda por nombre exacto, tags PCS/DOM restringidos a
   `QVC-PHD-MES`, mensaje claro si falta un tag, columnas vacías omitidas al publicar (Seeq no crea una señal sin
   datos) y las dos columnas `DERIVADO`:
   - `n_feeders_efectivos_SAG{L}` (RunStop ≥ 0.5 y velocidad > 5)
   - `SAG{L}_kg_ult_24h` desde el totalizador, con `bolas_recargas` y eventos persistentes
3. **`retraso_min: 4`**: se puntúa hasta el último minuto cerrado, porque ZV1/ZV2 llegan con 2–7 min de atraso al
   historian. Sin esto el minuto en curso salía con `razon = 2` (filtro de zaranda).
4. **Relineos desde el registro único** (`geometria_sag/relineos.yaml`): SAG1 C7 pasa de 15-mar 07:00 a
   **19-mar 13:07** y SAG2 C7 a **11-jul 22:35**. Las pruebas se actualizaron a esas fechas.
5. **`01_entrenar` corre dentro del kernel** (`entrenar.correr(...)`) y puede entrenar desde los parquet
   (`FuenteParquet` lee solo las columnas del modelo y apila los periodos).
6. **`scikit-learn==1.8.0`** fijado, y hora Lima en todo el paquete (el servidor de DataLab está en UTC).

## Validación que trae la entrega

| | SAG1 | SAG2 |
|---|---|---|
| RMSE 1 min | 8.96 % | 9.42 % |
| MAPE turno / día | 4.29 / 3.10 % | 4.74 / 3.68 % |
| Sesgo | +0.26 % | +0.81 % |
| Pronóstico solo mineral, RMSE / MAPE día | 13.22 / 6.70 % | 13.82 / 7.38 % |
| Cobertura | 67.4 % | 65.1 % |

Coeficientes del bloque físico con estabilidad ≤ 50 % entre campañas (los únicos que entran al what-if estricto):
**SAG1** Axb (24 %), BWI (29 %), φc (7 %), W (9 %) · **SAG2** Axb (47 %), grueso (40 %), φc (21 %), W (31 %), reloj (39 %).
Fuera: F80 (113 % en SAG1, nula en SAG2), finos (539 % y 567 %), break-in (217 % y 68 %).


## 2026-09-25 · versión 2026.09.25

- Bloque físico: + `nfeed` (feeders efectivos de la línea) y + `sec` (Cc + Bn + Cv alineados). Ver MODEL_CARD §5.
- Estabilidad conjunta "mineral (Axb+sec)" en el reporte y en el artefacto; la consola la usa para el what-if.
- `tags.yaml`: + `Cc alineado`, `Bn alineado`, `Cv alineado` (IOC.PILE31.*, ya los publica el stockpile).
- Filtro de calidad: minuto válido requiere `nfeed ≥ 1` y `sec > 0`.
- Corregido: el entrenamiento desde parquet duplicaba FULL/PLANTA_OK/CHANCADO_OK y fallaba (opción A del notebook 01).


## 2026-09-26 · versión 2026.09.26

- Monitoreo: + `pila_baja`, `edad` (edad p50 del mineral hacia la línea) y `tph_cv` (variabilidad del TPH en 60 min).
  `LINEALES_POR` por variante: el pronóstico no los usa.
- `tags.yaml`: + `edad salida SAG1/SAG2 p50 (min)` (IOC.PILE31.EDAD_SALIDA_SAG{L}_P50, ya publicados por el stockpile).
- Minuto válido requiere nivel de pila, edad y 30 min de TPH en la última hora.


## 2026-09-26b · picos puntuales de TPH

- `features.pico_tph`: detecta picos de 1–3 min (> 4 MAD, piso 25 t/h), filtra el TPH y calcula vaivén y cortes.
- Razón 7 = pico puntual: no se ajusta ni se puntea.
- `tph_cv` → `vaiven` + `cortes60` en monitoreo. Prueba nueva: pico aislado marcado, corte de 20 min no es pico.
