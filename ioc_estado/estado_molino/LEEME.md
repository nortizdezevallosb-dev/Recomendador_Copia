# estado_molino — base física común para llegar al prescriptor (EN PRUEBA, no publica)

Carpeta de pruebas: /home/datalab/.claude_peb/estado_molino/. Nada aquí toca producción ni Seeq.

## Qué resuelve
1. **Relineo SAG1 sin registrar.** SAG1 se relineó del 02-oct 04:01 al 05-oct 17:28 (+170 t de peso, liners y
   parrillas Bradken). V10 sigue contando C7: Mt 18, ~300 t de acero perdido sumadas al peso y J = 0.43. Con C8: 1.4 Mt y J ≈ 0.26.
2. **Balanzas.** Calibradas con las inspecciones: SAG2 lee ~100 t menos que la masa real (crash stop +118, grinding out
   +79); SAG1 lee ~120 t más (inicio de C8, una sola medición → provisional).
3. **Bolas.** El balance se reinicia con cada medición. Validación SAG2: el balance daba 662 t a 15.4 Mt; medido 718 t (−8 %).
4. **J.** SAG2 antes del crash stop: 0.336 (medido 0.317). Con balanzas corregidas, K de la física: SAG1 0.78 · SAG2 0.87
   (antes 0.73 · 0.90): parte de la diferencia entre gemelos era la balanza.
5. **Lado de la curva potencia–carga** (para el prescriptor): kW por +10 t y peso de potencia máxima, cada 15 min.

## Archivos
| archivo | qué |
|---|---|
| inspecciones.yaml | mediciones de planta (crash stop, grinding out, inicio de campaña) |
| relineos_pendientes.yaml | C8 de SAG1, hasta pasarlo al registro único |
| estado_molino.py | estado por minuto: campaña, Mt, acero, volumen, bolas, desfase, J, curva potencia–carga |
| calibrar.py | desfase de balanza y K → cal_estado.json |
| prueba_seco.py | historia + caché en vivo de potencia_rt, sin publicar, con verificación |
| potencia_hibrido_SAGx_estado.pkl | híbridos de potencia reentrenados con este estado, para la sombra |

## Validación de potencia (origen móvil mar→oct 2026, ancla 24 h / 1 h, kW)
| | explicativo actual | híbrido actual | híbrido con estado calibrado |
|---|---|---|---|
| SAG2 | 738 | 721 | 729 (sep 627 · oct 482) |
| SAG1 | 639 | 587 | 584 (oct 527 → 364 por el relineo) |

## Requiere OK de Johan (escribe en producción)
1. Agregar C8 de SAG1 a geometria_sag/relineos.yaml y reinicializar: contador Mt de CE, Mt y bolas de potencia,
   campaña de pebbles, geometría. Afecta CE esperado de SAG1 desde el 05-oct.
2. Pasar estado_molino a .ioc_src y al motor (después de geometría, antes de CE/potencia/pebbles), publicando IOC.EST.SAGx.*.
3. Sombra de 4 semanas de los híbridos con estado calibrado junto a los vigentes.

## Mediciones que faltan
- Crash stop de SAG1 (su desfase sale de una sola medición).
- Prueba escalón de sólidos ±1 % por 2 h con TPH y velocidad fijos (el APC mueve la consigna cada minuto; el efecto
  histórico tiene dirección clara pero magnitud incierta).
- Grinding out en cada relineo y cada inspección: entra directo a inspecciones.yaml.
