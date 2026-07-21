# FF7 Rebirth Piano Vision Bot

Bot visual en Python para asistir el minijuego de piano de **Final Fantasy VII Rebirth** usando captura de pantalla, OpenCV y entrada por gamepad virtual/teclado.

El proyecto esta enfocado en el modo de vision en tiempo real:

- Captura la pantalla donde se ve Chiaki/Chiaki-ng o Remote Play.
- Detecta las dos ruletas del piano.
- Detecta el sector activo por color cian.
- Detecta el avance de la nota por el arco amarillo.
- Ejecuta la direccion correspondiente en el stick izquierdo o derecho.

> Proyecto experimental. La precision depende mucho de la latencia de Remote Play, FPS reales de captura, resolucion, posicion de la ventana y calibracion local.

## Estado actual

Esta version esta calibrada principalmente para Windows + Chiaki/Chiaki-ng + PS5.

Configuracion usada como base:

- Windows 10/11 y Python 3.12.
- Monitor y stream de Chiaki a 1920x1080.
- Chiaki visible a pantalla completa en el monitor seleccionado.
- Captura en ROI para reducir coste.
- Entrada preferida: `vgamepad` como mando virtual DS4.
- Ventana de debug y logs desactivados por defecto para maximizar rendimiento.
- Ajuste probado: `vision.radius_px=148`.

## Requisitos

- Windows 10/11.
- Python 3.12 de 64 bits.
- [Chiaki-ng](https://github.com/streetpea/chiaki-ng) configurado y funcionando con la PS5.
- ViGEmBus instalado si se usa `vgamepad`.
- El juego debe estar visible en pantalla, no minimizado.

Las versiones Python probadas estan fijadas en `requirements.txt` y `pyproject.toml`.

## Descargar el proyecto

Desde GitHub:

1. Pulsa `Code`.
2. Pulsa `Download ZIP`.
3. Extrae el ZIP en una carpeta local.
4. Abre PowerShell dentro de esa carpeta.

Tambien puedes clonarlo con Git:

```powershell
git clone <URL-DEL-REPOSITORIO>
cd ff7-rebirth-piano-vision
```

Todos los comandos siguientes deben ejecutarse desde la raiz del proyecto, donde se encuentran `README.md` y `ff7_piano.properties`.

## Preparar Chiaki y el mando virtual

Antes de instalar el bot:

1. Configura Chiaki-ng y comprueba que puedes controlar la PS5 manualmente.
2. Configura el stream preferiblemente a `1920x1080` y `60 FPS`.
3. Muestra Chiaki a pantalla completa en el monitor que vas a capturar.
4. Instala [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases) si `vgamepad` no consigue crear el mando virtual.

El proyecto envia un mando DS4 virtual. Chiaki debe aceptar ese mando y transmitirlo a la consola.

Dependencias Python utilizadas:

- `keyboard`
- `mss`
- `numpy`
- `opencv-python`
- `pynput`
- `vgamepad`

## Instalacion

Desde PowerShell, en la raiz del proyecto:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -U pip
.\venv\Scripts\python.exe -m pip install .
```

No es necesario ejecutar tambien `pip install -r requirements.txt`: `pip install .` instala las mismas dependencias declaradas en `pyproject.toml`.

Si el comando `py -3.12` falla, instala Python 3.12 y asegurate de incluir el Python Launcher durante la instalacion.

Para comprobar la instalacion:

```powershell
.\venv\Scripts\python.exe -m ff7_piano --help
```

La salida debe mostrar los modos `vision` y `test`.

## Arranque

Activa el entorno:

```powershell
.\venv\Scripts\Activate.ps1
```

Ejecuta el modo visual:

```powershell
python -m ff7_piano vision
```

Tambien puedes usar el comando instalado:

```powershell
ff7-piano vision
```

Si PowerShell bloquea la activacion del entorno:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

## Primera ejecucion recomendada

Sigue este orden antes de intentar una cancion:

1. Abre Chiaki y conecta con la PS5.
2. Deja visible el minijuego del piano, mostrando las dos ruletas.
3. Comprueba el mando virtual:

```powershell
python -m ff7_piano test L N
python -m ff7_piano test R N
```

4. Confirma que el stick izquierdo y derecho se mueven hacia arriba y vuelven al centro.
5. Activa temporalmente el debug en `ff7_piano.properties`:

```properties
vision.show_debug=true
vision.show_radar=true
```

6. Ejecuta:

```powershell
python -m ff7_piano vision
```

7. Comprueba que los circulos y sensores dibujados coinciden con las ruletas.
8. Ajusta monitor, centros y radio si es necesario.
9. Cuando la calibracion sea correcta, vuelve a desactivar debug/radar para obtener el mejor rendimiento.

## Configuracion

La configuracion runtime vive en:

```text
ff7_piano.properties
```

Valores importantes:

```properties
vision.mon_idx=2
vision.left_center_pct=0.188,0.468
vision.right_center_pct=0.3955,0.468
vision.radius_px=148
vision.input_backend=gamepad
vision.show_debug=false
vision.benchmark_log=false
vision.event_log_enabled=false
vision.press_shots_enabled=false
vision.timeline_shots_enabled=false
```

### Monitor

`vision.mon_idx` selecciona el monitor capturado por `mss`.

Al arrancar se muestra algo parecido a:

```text
[INFO] Monitor 2: 1920x1080 (left=1920, top=0)
```

Si captura la pantalla equivocada, cambia:

```properties
vision.mon_idx=1
```

o el indice que corresponda.

El indice depende del orden de monitores detectado por `mss`, no necesariamente del numero mostrado por Windows.

### Posicion de ruletas

Estos valores indican el centro relativo de cada ruleta:

```properties
vision.left_center_pct=0.188,0.468
vision.right_center_pct=0.3955,0.468
```

El radio del detector:

```properties
vision.radius_px=148
```

Si activas debug (`vision.show_debug=true`) podras ver los sensores dibujados y ajustar posicion/radio.

Las coordenadas incluidas estan calibradas para el entorno original. Es normal que otro ordenador necesite ajustar estos tres valores antes de funcionar correctamente.

Los cambios realizados con `F1` a `F10` solo afectan a la ejecucion actual. Copia los valores mostrados por el HUD a `ff7_piano.properties` para conservarlos.

### Rendimiento

Para jugar, se recomienda mantener:

```properties
vision.show_debug=false
vision.show_radar=false
vision.benchmark_hud=false
vision.benchmark_log=false
vision.event_log_enabled=false
vision.press_shots_enabled=false
vision.timeline_shots_enabled=false
vision.video_record_enabled=false
```

Activa logs/capturas solo para diagnostico, porque pueden afectar al rendimiento.

## Controles durante ejecucion

Con el programa en marcha:

| Tecla | Accion |
| --- | --- |
| `ESC` | Salir |
| `0` | Reiniciar contadores |
| `TAB` | Mostrar/ocultar ventana debug |
| `R` | Mostrar/ocultar radar |
| `B` | Mostrar/ocultar benchmark HUD |
| `N` | Activar/desactivar CSV de benchmark |
| `V` | Activar/desactivar grabacion de video |
| `P` | Activar/desactivar captura por pulsacion |
| `C` | Activar/desactivar capturas periodicas |
| `F12` | Test automatico de direcciones L/R |
| `T` | Enviar triangulo |
| `X` | Enviar cruz |
| `F1/F2` | Mover centro L en X |
| `F3/F4` | Mover centro L en Y |
| `F5/F6` | Cambiar radio |
| `F7/F8` | Mover centro R en X |
| `F9/F10` | Mover centro R en Y |

## Test manual de input

Para comprobar que cada direccion mueve el stick correcto:

```powershell
python -m ff7_piano test L N
python -m ff7_piano test L NE
python -m ff7_piano test R S
python -m ff7_piano test R SW
```

Direcciones validas:

```text
N NE E SE S SW W NW
```

Si el stick se mueve en pantalla pero el juego no registra la nota, revisa:

- que Chiaki tenga el foco;
- que `vision.input_backend=gamepad`;
- que ViGEmBus este instalado;
- que no haya otra aplicacion capturando el mando virtual;
- que la latencia de Remote Play sea estable.

## Logs y capturas

Los archivos de diagnostico se escriben en:

```text
benchmark_logs/
```

Tipos posibles:

- resumen de benchmark;
- CSV de tiempos por frame;
- capturas por pulsacion;
- capturas temporales;
- video de la ventana procesada.

Esta carpeta esta ignorada por Git y no deberia subirse al repositorio.

## Estructura del proyecto

```text
.
|- ff7_piano.properties      # configuracion local del bot
|- pyproject.toml            # metadatos de paquete
|- requirements.txt          # dependencias directas
|- README.md
|- LICENSE
|- src/
|  `- ff7_piano/
|     |- __main__.py         # CLI: vision/test
|     |- cli/
|     |  `- vision.py        # entrypoint del modo visual
|     |- core/
|     |  `- mappings.py      # direcciones y teclas por stick
|     |- config.py           # lectura de ff7_piano.properties
|     |- vision.py           # bucle principal y maquina de estados
|     |- vision_detection.py # deteccion/geometria OpenCV
|     |- vision_overlay.py   # dibujo debug/HUD
|     `- vision_telemetry.py # benchmark, logs y capturas
`- tests/
   `- manual/
```

## Que no se debe subir a GitHub

No forman parte del codigo fuente:

- `venv/`
- `benchmark_logs/`
- `__pycache__/`
- `*.egg-info/`
- `build/`
- `dist/`

`src/ff7_rebirth_piano_tools.egg-info/` es metadato generado por herramientas de instalacion. Si aparece, se puede borrar sin perder codigo.

## Solucion de problemas

### No detecta la pantalla correcta

Cambia `vision.mon_idx` en `ff7_piano.properties`.

### Detecta pero pulsa tarde

Revisa estos valores:

```properties
vision.left_trigger_progress=0.52
vision.right_trigger_progress=0.45
vision.left_latency_compensation_ms=80
vision.right_latency_compensation_ms=80
```

### La deteccion visual no coincide con las ruletas

Activa temporalmente:

```properties
vision.show_debug=true
vision.show_radar=true
```

Ajusta:

```properties
vision.left_center_pct
vision.right_center_pct
vision.radius_px
```

### El mando virtual no funciona

- Instala ViGEmBus.
- Reinicia Chiaki/Chiaki-ng.
- Prueba `python -m ff7_piano test L N`.
- Como fallback, puedes probar `vision.input_backend=keyboard`, aunque el modo recomendado es `gamepad`.

## Licencia

MIT. Ver `LICENSE`.
