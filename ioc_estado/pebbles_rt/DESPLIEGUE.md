# Despliegue — servicio de pebbles a 1 min (IOC Quellaveco)

Quinta pieza de la consola Mine-to-Mill. Se instala junto a stockpile, geometría, CE y potencia.

## 1. Ubicación y dependencias
```
ioc_molienda_produccion/
  05_pebbles/            <- copiar aquí el contenido de pebbles_rt/
    nucleo.py  fuente.py  servicio_pebbles.py  config.yaml  modelos/  estado/  prueba_equivalencia.py
```
`scikit-learn==1.8.0` · `pyarrow-hotfix>=0.7` · pandas, numpy, joblib, pyyaml. Hora Lima en todo (el servidor está en UTC).

## 2. Antes de encender
1. **Tags**: completar en `config.yaml` el mapa de señales canónicas (`nucleo.SENALES`) a tags del historian `QVC-PHD-MES`.
2. **Campañas**: reemplazar `inicio_campana` por la lectura de `relineos.yaml` (ya existe en producción).
3. **Adaptador Seeq**: implementar `fuente.FuenteSeeq` con el patrón de `04_potencia` (nombre exacto restringido al
   historian + token cosechado) y el publicador de `IOC Modelos`.
4. **Mineral**: `IOC.PILE31.*` (futuro `IOC.PILE`); si faltan minutos, completar con la proyección P60 hasta 60 min;
   más allá, marcar `EXCLUIR = 1`.

## 3. Puesta en marcha
```bash
python servicio_pebbles.py --inicializar                  # siembra 3 días + acumulados de bolas de la campaña
python servicio_pebbles.py --sin-publicar --minutos 60    # verificación: CSV en salida/, sin tocar Seeq
python prueba_equivalencia.py "<fecha>" 6 5               # equivalencia contra el batch (debe dar ≤ 5 % )
python servicio_pebbles.py --ciclo                        # ciclo real (publica)
```

## 4. Registro en el motor (`motor.yaml`)
```yaml
  - nombre: pebbles
    modulo: 05_pebbles.servicio_pebbles
    funcion: servicio_motor        # (ahora, minutos) -> dict por línea; tope 180 min
    orden: 5
```
El vigilante de 15 min no cambia: renueva token, relanza y recupera minutos perdidos (el ciclo es idempotente).

## 5. Señales publicadas (`IOC Modelos`, prefijo `IOC.PEB.SAG{L}`)
`REAL_TH` · `ESPERADO_TH` · `BANDA_INF_TH` · `BANDA_SUP_TH` · `RESIDUO_TH` · `DESVIACION_PCT` · `EXCLUIR` ·
`MASA_RANGO_PEBBLE_T` · `DERIVA_ANCLA_PCT`. Las columnas vacías se omiten (Seeq no crea señales sin datos).
Pendientes: `DEFICIT_EVACUACION_PCT` y `RESPALDO_BALANZA`.

## 6. Operación
- **Respaldo si falla la ZV**: < 24 h, se mantiene la última deriva; > 24 h, corregir el nivel con el promedio de 24 h
  del balance (retorno total − ZV de la otra línea), sin actualizar cuando no hay chancadora en carga.
- **Relineo**: recalibrar. El factor de campaña nuevo no existe hasta tener semanas de datos; el ancla lo absorbe
  mientras tanto, pero conviene marcarlo.
- **Cambio de zaranda (PDP 16 mm)**: obliga a recalibrar r_c y f_c (cambia la definición de rango pebble).
- **Monitoreo**: cobertura de banda (esperada 87 % SAG1 y 94 % SAG2), sesgo diario y deriva del ancla.

## 7. Qué NO hace
- No pronostica dentro del ciclo de 1 min (el pronóstico es a ≥ 8 h, bajo demanda, con `pronosticar.py`).
- No publica el what-if ni el diagnóstico todavía.
- No reemplaza la balanza para efectos contables: es soft sensor y respaldo.
