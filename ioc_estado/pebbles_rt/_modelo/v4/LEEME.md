# Reentrenamiento v4 del pebbles (2026-09-26)

Se corre desde una carpeta de trabajo (los parquet intermedios quedan ahí). Datos: `PEB_DATOS` = carpeta con
`mina_planta_SIN_alineamiento_1min_*.parquet` y `minerales_alineados_1min.parquet`.

```bash
mkdir -p ~/peb_v4 && cd ~/peb_v4
V=<ruta>/05_pebbles/pebbles_rt/_modelo/v4
python $V/ds.py                                   # base_1min.parquet con las columnas que lee el servicio
python $V/feat.py SAG1 f; python $V/feat.py SAG2 f   # variables con el MISMO código del servicio (f = TPH sin picos)
python $V/feat.py SAG1 b; python $V/feat.py SAG2 b   # (b = TPH bruto, solo para comparar)
python $V/train.py SAG1 D; python $V/train.py SAG2 D # TRAIN→jun-26 · VAL jul–14 ago · TEST 15 ago–15 sep
python $V/train.py SAG1 A; python $V/train.py SAG2 A # réplica del v3 para comparar
python $V/origen.py SAG1 D; python $V/origen.py SAG1 A   # origen móvil, 4 ventanas mensuales
python $V/final.py                                # modelo final con toda la historia + ancla.json
python $V/pdp.py                                  # qué aprendió de la alimentación
```
Cada `train.py` tarda ~12–15 min por línea. Variantes: A réplica v3 · B +alimentación con nivel de pila bruto ·
C = B con TPH sin picos · **D (adoptada) = alimentación sin nivel bruto + TPH sin picos** · E = D con TPH bruto · sufijo `w` = peso 2× en minutos FULL.
