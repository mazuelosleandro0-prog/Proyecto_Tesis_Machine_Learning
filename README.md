# Predicción de la demanda en una panadería artesanal de Pisco con Machine Learning

Este proyecto compara seis modelos de aprendizaje automático para predecir la **demanda diaria de panes** de una panadería artesanal de Pisco (Ica, Perú). Forma parte de una tesis de pregrado y busca identificar qué modelo ofrece el mejor desempeño con los registros históricos de ventas del negocio, respetando el orden cronológico de los datos.

## Datos

Los datos son **reales**. Corresponden a las ventas diarias de una panadería artesanal de Pisco, que el negocio anota a diario en un cuaderno y luego consolida en una hoja de cálculo. Por confidencialidad, no se publican el nombre del negocio ni su información comercial.

- **Periodo:** del 2 de enero de 2024 al 10 de marzo de 2026.
- **Registros:** 681 días de operación (de lunes a sábado; la panadería no opera los domingos).
- **Variable objetivo:** ventas diarias totales en panes (no por producto).

| Variable | Descripción |
|---|---|
| `Fecha` | Día de operación. De ella se derivan el día de la semana, el mes y el año |
| `Ventas en Panes` | Cantidad de panes vendidos en el día (variable objetivo) |
| `Feriado` | 1 si el día fue feriado |
| `Feriado_Largo` | 1 si el feriado forma parte de un fin de semana largo |
| `Temporada_Escolar` | 1 si el día cae en periodo escolar |
| `Invierno` | 1 si el día cae en invierno |
| `lag_1`, `lag_2`, `lag_3`, `lag_6` | Ventas de 1, 2, 3 y 6 días de operación anteriores |
| `media_movil_6` | Promedio de las seis ventas anteriores |

## Procedimiento

El notebook sigue esta secuencia:

1. **Carga y depuración.** Se carga la base, se eliminan las columnas vacías, se convierte la fecha al formato correspondiente y se verifican los valores nulos y los tipos de dato.
2. **Variables temporales.** Se construyen los rezagos y la media móvil de seis observaciones, calculada solo con información anterior a cada día. Al crear `lag_6` se pierden las seis primeras filas, por lo que quedan 675 observaciones para modelar.
3. **División cronológica.** Los datos se dividen en 80 % para entrenamiento (540 registros) y 20 % para prueba (135 registros), sin mezclar las fechas.
4. **Análisis exploratorio.** Se realiza únicamente con los datos de entrenamiento: comportamiento de la demanda, patrones por día de la semana, mes y año, y efecto de las condiciones del calendario.
5. **Preprocesamiento.** Un *pipeline* construye las variables de calendario a partir de la fecha: el mes con codificación cíclica (seno y coseno), el día de la semana con *One-Hot Encoding* y el año estandarizado. El resultado son 17 variables predictoras.
6. **Modelos.** Se aplican seis modelos: Regresión Lineal (con regularización ElasticNet), Random Forest, Gradient Boosting, Extra Trees, XGBoost y Decision Tree.
7. **Validación cruzada temporal.** Se usa `TimeSeriesSplit` con 5 pliegues sobre seis bloques consecutivos: en cada pliegue, el modelo se entrena con los bloques anteriores y se valida con el siguiente. El criterio principal de comparación es el **MAPE**.
8. **Optimización de hiperparámetros.** Los modelos de árboles se optimizan con `RandomizedSearchCV` (MAPE como criterio) y la regresión lineal con `ElasticNetCV`.
9. **Selección.** Los modelos se comparan con un modelo ingenuo estacional, el *Baseline* `lag_6`, que predice cada día con la venta del mismo día de la semana anterior.
10. **Evaluación final.** El modelo seleccionado se evalúa una sola vez en el conjunto de prueba con MAPE, MAE, RMSE y R², y se cuantifica su mejora frente al *Baseline* mediante un *bootstrap* pareado.

## Resultados

### Comportamiento de la demanda

En los datos de entrenamiento, la demanda tiene un promedio de 5838 panes por día y una variabilidad global baja (coeficiente de variación de 8,02 %). Las ventas son mayores los lunes y sábados, y menores los martes y miércoles, con un aumento entre junio y agosto y descensos en enero y febrero. Se identificaron 8 observaciones extremas (1,48 %), cinco de ellas en feriados, que se conservaron por ser picos reales de la demanda.

![Análisis exploratorio de la demanda](images/01_analisis_exploratorio_demanda.png)

### Variables del calendario

Las ventas promedio son más altas en invierno (6162 frente a 5706 panes), en temporada escolar (5941 frente a 5626), en feriados (6620 frente a 5825) y, sobre todo, en feriados largos (7198 frente a 6157).

![Ventas promedio según las condiciones del calendario](images/02_variables_calendario.png)

### Correlación con las ventas

El rezago de seis días de operación (`lag_6`) tiene la correlación más alta con las ventas (0,82). Como la panadería opera de lunes a sábado, equivale a la misma jornada de la semana anterior, por lo que se eligió como modelo ingenuo de referencia.

![Correlación de las variables con las ventas](images/03_correlacion_con_ventas.png)

### Comparación de modelos

La optimización redujo el MAPE de validación cruzada en los seis modelos:

| Modelo | MAPE antes (%) | MAPE después (%) |
|---|---|---|
| Regresión Lineal (L1) | 3,10 | 3,05 |
| XGBoost | 3,56 | 3,06 |
| Extra Trees | 3,28 | 3,12 |
| Gradient Boosting | 3,23 | 3,20 |
| Random Forest | 3,44 | 3,28 |
| Decision Tree | 4,86 | 3,71 |

La regresión lineal con regularización fue la de menor MAPE (3,05 %), apenas por debajo de XGBoost (3,06 %). Solo el Decision Tree no logró superar al *Baseline* (3,69 %).

![MAPE de los modelos optimizados y del Baseline](images/04_comparacion_mape_modelos.png)

### Modelo seleccionado

La optimización de la regresión lineal eligió `alpha` ≈ 5,41 y `l1_ratio` = 1, es decir, una regularización Lasso pura. Esta descartó cuatro de las 17 variables (`Mes_cos`, el año, `lag_2` y `media_movil_6`) y dejó las demás con coeficientes diferenciados, con lo que simplificó el modelo.

![Coeficientes de la regresión lineal sin regularizar y con ElasticNet](images/05_coeficientes_regresion_vs_elasticnet.png)

### Evaluación final

En el conjunto de prueba, el modelo obtuvo:

| Métrica | Valor |
|---|---|
| MAPE | 2,25 % |
| MAE | 126,99 panes |
| RMSE | 151,24 panes |
| R² | 0,87 |

Frente al *Baseline* (MAPE de 3,34 % en prueba), la mejora relativa fue de **32,40 %**, con un intervalo de confianza del 95 % de 21,29 % a 43,32 % obtenido mediante *bootstrap* pareado con 10 000 remuestreos. El intervalo no incluye el cero, por lo que la ventaja del modelo es estadísticamente consistente.

![Distribución bootstrap de la mejora del MAPE frente al Baseline](images/06_bootstrap_mejora_mape.png)

## Alcance y limitaciones

- La demanda se aproxima con las ventas diarias registradas.
- El conjunto de prueba (135 registros posteriores al 1 de octubre de 2025) no incluye la temporada de invierno. El invierno sí está representado en el entrenamiento y en la validación cruzada.
- Los resultados corresponden a este negocio y a este periodo, y no deben asumirse para otras panaderías.

## Autores

Tesis de **Leandro Richard Mazuelos Pastrana** y **Joshep Franshesco Salcedo Escate**
Universidad Tecnológica del Perú

Repositorio mantenido por [@mazuelosleandro0-prog](https://github.com/mazuelosleandro0-prog)