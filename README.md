# Despliegue de redes 5G mediante UAV para comunicaciones de emergencia
Máster Universitario en Ingeniería de Telecomunicación, UOC.

Jeniffer Tatiana Shulca Quinaupa

## Instalación y ejecución

```bash
python -m pip install -r requirements.txt
python main.py
```

La ejecución calcula las 33 configuraciones de la campaña principal y sus 33 referencias de cobertura, las búsquedas espaciales, los análisis de sensibilidad y las comprobaciones SINR. Genera resultados, tablas de datos y figuras en una nueva carpeta de `salidas/`.

## Dimensionar otro escenario

Editar `configuracion.json` (o copiarlo y utilizar `--config ruta.json`) y ejecutar:

```bash
python main.py --modo escenario
```

- `usuarios`: identificadores únicos, coordenadas locales en metros y demanda UL en bit/s. Se pueden añadir o eliminar usuarios.
- `mdt`, `origen_utm_m` y `area`: GeoTIFF MDT de 5 m, una banda, EPSG:25830, norte arriba, con cobertura suficiente para interpolar todo el dominio; origen UTM y dimensiones locales en metros.
- `altura_ue_m`, `area.hmin_m`, `area.hmax_m`: alturas AGL en metros.
- `radio`: frecuencia, ancho de canal, recurso UL equivalente, potencia, ganancias, figura de ruido, pérdidas, margen y entorno A2G.
- `busqueda`: semilla, iteraciones, tamaño de población y `max_k` (límite de búsqueda; `null` permite hasta el número de usuarios).

El resultado incluye K, posiciones, asociación, cobertura, servicio, carga y comprobación SINR. El mínimo bajo SNR se certifica únicamente si se obtiene servicio completo con K igual a la cota inferior. SINR se comprueba posteriormente, sin reoptimizar posiciones ni asociación.

## Verificación

`python main.py --modo pruebas` ejecuta las pruebas independientes. Las seis pruebas de integración que requieren la campaña se ejecutan al finalizar el modo completo.

## Organización y datos

- `tfm_uavbs/`: modelo A2G, terreno y Fresnel, MILP, DE, SINR, configuración y evaluación.
- `datos/`: entradas del caso de estudio, MDT05 y ortofotografía PNOA.
- `tests/`: pruebas del modelo y de integración.
- `procedencia.json`: huellas SHA-256 de los datos de entrada.

Cartografía: Instituto Geográfico Nacional / Centro Nacional de Información Geográfica (IGN/CNIG), MDT05 y PNOA, [Centro de Descargas](https://centrodedescargas.cnig.es/). Se incluyen los recortes empleados.
