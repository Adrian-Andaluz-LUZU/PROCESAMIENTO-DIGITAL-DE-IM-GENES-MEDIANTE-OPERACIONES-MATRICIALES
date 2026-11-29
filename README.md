# Procesamiento Digital de Imágenes mediante Operaciones Matriciales

Aplicación web local para el proyecto de Álgebra Lineal. Utiliza Python, Flask, NumPy y Pillow. La interfaz se abre automáticamente en el navegador y las imágenes se procesan localmente.

## 1. Requisitos

El archivo `requirements.txt` solicita NumPy 2.5.5 o superior y Pillow 12.0 o superior, versiones con soporte para Python 3.14. La opción `--only-binary=:all:` obliga a pip a utilizar wheels y evita intentar compilar dependencias desde código fuente.

- Python 3.14 de 64 bits.
- Conexión a Internet solo durante la instalación de dependencias.
- Navegador moderno.

## 2. Crear entorno e instalar

Abra PowerShell en esta carpeta:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
```

Si PowerShell bloquea la activación, no es obligatorio activar el entorno. Ejecute:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

## 3. Ejecutar

Con el entorno activado:

```powershell
python app.py
```

El navegador abrirá `http://127.0.0.1:5000`. Para cerrar, vuelva a PowerShell y presione `Ctrl+C`.

## 4. Funcionalidades

- Cargar JPG, JPEG, PNG, BMP, TIFF y WEBP (máximo 15 MB).
- Ejecutar matriz demostrativa RGB de 2 × 2.
- Escala de grises, brillo, negativo y umbralización.
- Combinar operaciones en el orden: grises → brillo → negativo → umbral.
- Mostrar imagen original y resultado, dimensiones, tipo de dato y muestra matricial de hasta 5 × 5.
- Descargar el resultado en PNG.
- Validar archivos corruptos, formatos no permitidos, límites y errores de entrada.

Las operaciones de brillo, negativo y umbralización se aplican sobre la matriz de intensidad Y en escala de grises. Si se marca alguna de estas operaciones, el sistema convierte internamente la imagen a escala de grises aunque la casilla de escala de grises no esté marcada.

## 5. Verificación manual 2 × 2

Matrices de entrada:

```text
R = [[100, 200],
     [ 50,   0]]

G = [[150, 100],
     [ 50,   0]]

B = [[200,  50],
     [ 50,   0]]
```

Fórmula:

`Y = round(0.299R + 0.587G + 0.114B)`

Resultado esperado:

```text
Y = [[141, 124],
     [ 50,   0]]
```

Con brillo `k = +30`:

```text
Yb = [[171, 154],
      [ 80,  30]]
```

Con brillo `k = -200`, se aplica saturación en cero:

```text
Yb = [[  0,   0],
      [  0,   0]]
```

Para comprobar saturación superior, usa una matriz de prueba con un píxel de intensidad 240 y aplica `k=30`: el resultado debe ser 255, no 270.

Negativo de la matriz Y:

```text
Yn = [[114, 131],
      [205, 255]]
```

Umbral `t=128` aplicado a Y:

```text
T = [[255,   0],
     [  0,   0]]
```

Nota: los resultados dependen del orden de operaciones seleccionado. En la interfaz el orden es fijo: grises, brillo, negativo y finalmente umbral.

## 6. Estructura

```text
procesamiento_matricial/
├── app.py
├── requirements.txt
├── README.md
└── tests/
    └── test_matrices.py
```

## 7. Ejecutar pruebas automáticas

```powershell
python -m unittest discover -s tests -v
```

## 8. Notas

- El servidor escucha únicamente en `127.0.0.1`; no publica la aplicación en la red.
- No se suben imágenes a servicios externos.
- NumPy opera con arreglos y operaciones matriciales/vectorizadas.
- Pillow realiza la lectura y escritura de imágenes.
