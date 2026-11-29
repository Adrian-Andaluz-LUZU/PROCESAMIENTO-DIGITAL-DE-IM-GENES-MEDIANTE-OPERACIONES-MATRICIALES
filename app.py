from __future__ import annotations

import base64
import io
import logging
import webbrowser
from threading import Timer
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, jsonify, make_response, render_template_string, request, send_file

HOST = "127.0.0.1"
PORT = 5000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("procesamiento_matricial")

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
_LAST_RESULT: bytes | None = None
_LAST_FILENAME = "imagen_procesada.png"


PAGE = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Procesamiento matricial de imágenes</title>
<style>
:root{--bg:#f3f6fb;--panel:#fff;--ink:#172033;--muted:#64748b;--line:#dce4ef;--accent:#315eea;--accent2:#eaf0ff;--good:#087443;--bad:#b42318}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}
header{background:linear-gradient(120deg,#14254b,#315eea);color:#fff;padding:28px 20px}
header .wrap,main{max-width:1180px;margin:auto}h1{margin:0 0 7px;font-size:clamp(24px,4vw,36px)}header p{margin:0;color:#e1e8ff;max-width:800px}
main{padding:22px 18px 45px}.layout{display:grid;grid-template-columns:340px 1fr;gap:18px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 5px 18px #15264a0a}
h2{font-size:18px;margin:0 0 13px}h3{font-size:15px;margin:0 0 8px}
.field{margin:13px 0}.field label.title{display:block;font-weight:650;margin-bottom:6px}
input[type=file]{width:100%;padding:10px;border:1px dashed #aebbd0;border-radius:10px;background:#fafcff}
input[type=number]{width:100%;padding:9px;border:1px solid var(--line);border-radius:9px;font:inherit}
.check{display:flex;gap:9px;align-items:center;margin:10px 0}.check input{width:17px;height:17px;accent-color:var(--accent)}
button{border:0;border-radius:10px;padding:11px 14px;background:var(--accent);color:white;font-weight:700;cursor:pointer}
button.secondary{background:var(--accent2);color:#2448bd}button:disabled{opacity:.55;cursor:wait}
.actions{display:flex;flex-wrap:wrap;gap:9px;margin-top:16px}.hint{color:var(--muted);font-size:13px}
.notice{padding:11px 12px;border-radius:10px;background:#f1f5fb;color:#40516d;font-size:13px;margin-top:12px}
#status{margin:13px 0;font-weight:650}#status.error{color:var(--bad)}#status.ok{color:var(--good)}
.results{display:grid;grid-template-columns:1fr 1fr;gap:14px}.preview{min-width:0}
.preview img{display:block;width:100%;height:280px;object-fit:contain;background:#f6f8fc;border:1px solid var(--line);border-radius:12px}
.meta{font-size:13px;color:var(--muted);margin-top:7px;overflow-wrap:anywhere}
.info-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}
.metric{background:#f7f9fd;border:1px solid var(--line);border-radius:11px;padding:11px}.metric strong{display:block;font-size:18px}
pre{white-space:pre-wrap;overflow:auto;background:#101a2e;color:#e5edff;border-radius:10px;padding:13px;font-size:12px;min-height:90px}
.math{background:#f7f9fd;border:1px solid var(--line);padding:12px;border-radius:10px;margin-top:12px;font-family:ui-monospace,monospace;font-size:13px}
.full{margin-top:18px}.download{display:none;margin-top:12px;text-decoration:none;color:#2448bd;font-weight:700}
footer{color:var(--muted);font-size:12px;text-align:center;padding:20px}
@media(max-width:850px){.layout{grid-template-columns:1fr}.results{grid-template-columns:1fr 1fr}}
@media(max-width:560px){.results{grid-template-columns:1fr}.preview img{height:230px}.info-grid{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<header><div class="wrap"><h1>Procesamiento digital de imágenes</h1>
<p>Laboratorio de Álgebra Lineal: representación de píxeles como matrices y aplicación de transformaciones numéricas.</p></div></header>
<main>
<div class="layout">
<section class="card">
<h2>1. Entrada y operaciones</h2>
<div class="field"><label class="title" for="file">Selecciona una imagen</label><input id="file" type="file" accept="image/*">
<div class="hint">JPG, PNG, BMP, TIFF o WEBP. Máximo 15 MB.</div></div>
<div class="notice">También puedes ejecutar la matriz demostrativa 2 × 2 sin cargar una imagen.</div>
<div class="field"><label class="title">Transformaciones</label>
<label class="check"><input id="gray" type="checkbox" checked> Escala de grises</label>
<label class="check"><input id="brightnessOn" type="checkbox"> Modificar brillo</label>
<div class="field"><label for="brightness">Ajuste k (−255 a 255)</label><input id="brightness" type="number" min="-255" max="255" value="30"></div>
<label class="check"><input id="negative" type="checkbox"> Negativo</label>
<label class="check"><input id="thresholdOn" type="checkbox"> Filtro binario</label>
<div class="field"><label for="threshold">Umbral t (0 a 255)</label><input id="threshold" type="number" min="0" max="255" value="128"></div>
</div>
<div class="actions"><button id="process">Procesar imagen</button><button class="secondary" id="demo">Prueba 2 × 2</button></div>
<div id="status" role="status" aria-live="polite">Carga una imagen o ejecuta la prueba.</div>
<div class="hint">Orden de aplicación: escala de grises → brillo → negativo → umbralización. Si seleccionas otra operación sin marcar escala de grises, el sistema convierte internamente a grises porque esas operaciones se definen sobre Y.</div>
</section>
<section class="card">
<h2>2. Comparación de resultados</h2>
<div class="results">
<div class="preview"><h3>Imagen original</h3><img id="original" alt="Imagen original"><div id="originalMeta" class="meta">Sin imagen</div></div>
<div class="preview"><h3>Imagen procesada</h3><img id="processed" alt="Imagen procesada"><div id="processedMeta" class="meta">Sin resultado</div></div>
</div>
<a id="download" class="download" href="/api/download">↓ Descargar imagen procesada (PNG)</a>
<div class="full">
<h2>3. Información matricial</h2>
<div class="info-grid">
<div class="metric"><span class="hint">Dimensiones</span><strong id="dimensions">—</strong></div>
<div class="metric"><span class="hint">Canales</span><strong id="channels">—</strong></div>
<div class="metric"><span class="hint">Tipo de matriz</span><strong id="dtype">—</strong></div>
</div>
<h3 style="margin-top:16px">Muestra de matriz (hasta 5 × 5)</h3>
<pre id="matrix">Los valores de píxeles aparecerán aquí.</pre>
<h3>Muestra de cálculo</h3><div id="calculation" class="math">Se mostrará la fórmula aplicada y un ejemplo numérico.</div>
</div>
</section>
</div>
<section class="card full">
<h2>4. Fundamento matemático</h2>
<p><b>Escala de grises:</b> Y = 0.299R + 0.587G + 0.114B</p>
<p><b>Brillo:</b> Y<sub>b</sub> = min(255, max(0, Y + k))</p>
<p><b>Negativo:</b> Y<sub>n</sub> = 255J − Y, donde J es una matriz de unos.</p>
<p><b>Umbralización:</b> T<sub>ij</sub> = 255 si Y<sub>ij</sub> ≥ t; en caso contrario, 0.</p>
<p class="hint">Las operaciones se calculan con NumPy. Pillow se utiliza para decodificar y exportar imágenes.</p>
</section>
</main><footer>Proyecto académico de Álgebra Lineal · Servidor local · No se envían imágenes a Internet</footer>
<script>
const $ = id => document.getElementById(id);
function status(message, kind=""){ $("status").textContent=message; $("status").className=kind; }
function options(){
 const k=Number($("brightness").value), t=Number($("threshold").value);
 if(!Number.isInteger(k)||k < -255||k>255) throw Error("El brillo k debe ser un entero entre -255 y 255.");
 if(!Number.isInteger(t)||t<0||t>255) throw Error("El umbral t debe ser un entero entre 0 y 255.");
 return {grayscale:$("gray").checked, brightness_enabled:$("brightnessOn").checked,
 brightness:k, negative:$("negative").checked, threshold_enabled:$("thresholdOn").checked, threshold:t};
}
function showResult(data){
 $("original").src=data.original_data_url; $("processed").src=data.processed_data_url;
 $("originalMeta").textContent=`${data.width} × ${data.height} píxeles · imagen de entrada`;
 $("processedMeta").textContent=`${data.width} × ${data.height} píxeles · resultado`;
 $("dimensions").textContent=`${data.height} × ${data.width}`;
 $("channels").textContent=data.channels;
 $("dtype").textContent=data.dtype;
 $("matrix").textContent=data.matrix_text;
 $("calculation").textContent=data.calculation;
 $("download").style.display="inline-block";
 status("Procesamiento completado correctamente.","ok");
}
async function send(endpoint, body, isForm=false){
 $("process").disabled=true; $("demo").disabled=true; status("Procesando…");
 try{
  const response=await fetch(endpoint,{method:"POST",headers:isForm?{}:{"Content-Type":"application/json"},body:isForm?body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok||!data.ok) throw Error(data.error||"No se pudo procesar la imagen.");
  showResult(data);
 }catch(error){status(error.message||"Error inesperado.","error");}
 finally{$("process").disabled=false;$("demo").disabled=false;}
}
$("process").addEventListener("click",()=>{
 try{
  const file=$("file").files[0]; if(!file) throw Error("Selecciona una imagen antes de procesar.");
  const form=new FormData();form.append("image",file);form.append("options",JSON.stringify(options()));
  send("/api/process",form,true);
 }catch(e){status(e.message,"error");}
});
$("demo").addEventListener("click",()=>{try{send("/api/demo",options());}catch(e){status(e.message,"error");}});
</script>
</body></html>"""


def _json_error(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


def _validate_options(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Las opciones de procesamiento no tienen un formato válido.")
    k = raw.get("brightness", 30)
    threshold = raw.get("threshold", 128)
    if isinstance(k, bool) or not isinstance(k, (int, float)) or not float(k).is_integer():
        raise ValueError("El brillo k debe ser un número entero.")
    if not -255 <= int(k) <= 255:
        raise ValueError("El brillo k debe estar entre -255 y 255.")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not float(threshold).is_integer():
        raise ValueError("El umbral t debe ser un número entero.")
    if not 0 <= int(threshold) <= 255:
        raise ValueError("El umbral t debe estar entre 0 y 255.")
    return {
        "grayscale": bool(raw.get("grayscale", True)),
        "brightness_enabled": bool(raw.get("brightness_enabled", False)),
        "brightness": int(k),
        "negative": bool(raw.get("negative", False)),
        "threshold_enabled": bool(raw.get("threshold_enabled", False)),
        "threshold": int(threshold),
    }


def _decode_image(file_bytes: bytes) -> Image.Image:
    if not file_bytes:
        raise ValueError("El archivo está vacío.")
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            image.verify()
        with Image.open(io.BytesIO(file_bytes)) as image:
            image = ImageOps.exif_transpose(image)
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"La imagen supera el límite de {MAX_IMAGE_PIXELS:,} píxeles.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("No se pudo leer la imagen. Comprueba que el archivo sea una imagen válida y no esté dañado.") from exc


def _to_data_url(png_bytes: bytes) -> str:
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _png_bytes(array: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(output, format="PNG")
    return output.getvalue()


def _process_rgb(rgb: np.ndarray, options: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    # RGB se convierte a matriz Y cuando se solicita gris o alguna operación definida sobre intensidad.
    needs_gray = options["grayscale"] or options["brightness_enabled"] or options["negative"] or options["threshold_enabled"]
    if needs_gray:
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        y_float = 0.299 * r + 0.587 * g + 0.114 * b
        y = np.clip(np.rint(y_float), 0, 255).astype(np.uint8)
        result = y.copy()
        calculation = "Y = round(0.299R + 0.587G + 0.114B). "
        calculation += f"Primer píxel: round(0.299×{int(r[0,0])} + 0.587×{int(g[0,0])} + 0.114×{int(b[0,0])}) = {int(y[0,0])}."
        if options["brightness_enabled"]:
            before = int(result[0, 0])
            result = np.clip(result.astype(np.int16) + options["brightness"], 0, 255).astype(np.uint8)
            calculation += f" Brillo: clip({before} + {options['brightness']}, 0, 255) = {int(result[0,0])}."
        if options["negative"]:
            before = int(result[0, 0])
            result = (255 - result.astype(np.uint16)).astype(np.uint8)
            calculation += f" Negativo: 255 − {before} = {int(result[0,0])}."
        if options["threshold_enabled"]:
            before = int(result[0, 0])
            result = np.where(result >= options["threshold"], 255, 0).astype(np.uint8)
            calculation += f" Umbral: {before} ≥ {options['threshold']} → {int(result[0,0])}."
        return y, result, calculation
    # Si no se selecciona ninguna transformación, conservar RGB.
    return rgb[:, :, 0], rgb.copy(), "No se seleccionó ninguna transformación; se conserva la imagen RGB."


def _response_payload(original_rgb: np.ndarray, processed: np.ndarray, calculation: str) -> dict[str, Any]:
    global _LAST_RESULT, _LAST_FILENAME
    original_png = _png_bytes(original_rgb)
    processed_png = _png_bytes(processed)
    _LAST_RESULT = processed_png
    _LAST_FILENAME = "imagen_procesada.png"
    matrix = processed if processed.ndim == 2 else processed[:, :, 0]
    h, w = matrix.shape
    sample = matrix[: min(5, h), : min(5, w)]
    matrix_text = np.array2string(sample, separator="  ", max_line_width=100)
    return {
        "ok": True,
        "width": int(w),
        "height": int(h),
        "channels": "1 (intensidad)" if processed.ndim == 2 else "3 (RGB)",
        "dtype": str(processed.dtype),
        "matrix_text": matrix_text,
        "calculation": calculation,
        "original_data_url": _to_data_url(original_png),
        "processed_data_url": _to_data_url(processed_png),
    }


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/process")
def process_image():
    try:
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            return _json_error("No se recibió ningún archivo de imagen.")
        filename = uploaded.filename.lower()
        if not any(filename.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            return _json_error("Formato no admitido. Utiliza JPG, PNG, BMP, TIFF o WEBP.")
        raw = uploaded.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return _json_error("El archivo supera el límite de 15 MB.", 413)
        try:
            options = _validate_options(__import__("json").loads(request.form.get("options", "{}")))
        except (ValueError, TypeError, __import__("json").JSONDecodeError) as exc:
            return _json_error(str(exc))
        image = _decode_image(raw)
        rgb = np.asarray(image, dtype=np.uint8)
        _, processed, calculation = _process_rgb(rgb, options)
        return jsonify(_response_payload(rgb, processed, calculation))
    except ValueError as exc:
        return _json_error(str(exc))
    except Exception:
        logger.exception("Error inesperado al procesar la imagen")
        return _json_error("Ocurrió un error interno al procesar la imagen.", 500)


@app.post("/api/demo")
def demo():
    try:
        options = _validate_options(request.get_json(silent=True) or {})
        # Matrices RGB de 2x2 utilizadas en el ejemplo del informe.
        r = np.array([[100, 200], [50, 0]], dtype=np.uint8)
        g = np.array([[150, 100], [50, 0]], dtype=np.uint8)
        b = np.array([[200, 50], [50, 0]], dtype=np.uint8)
        rgb = np.stack((r, g, b), axis=2)
        _, processed, calculation = _process_rgb(rgb, options)
        calculation += " Matriz de prueba RGB 2×2: R=[[100,200],[50,0]], G=[[150,100],[50,0]], B=[[200,50],[50,0]]."
        return jsonify(_response_payload(rgb, processed, calculation))
    except ValueError as exc:
        return _json_error(str(exc))
    except Exception:
        logger.exception("Error en la prueba demostrativa")
        return _json_error("No se pudo ejecutar la prueba demostrativa.", 500)


@app.get("/api/download")
def download_result():
    if _LAST_RESULT is None:
        return make_response("Todavía no existe una imagen procesada.", 404)
    return send_file(io.BytesIO(_LAST_RESULT), mimetype="image/png",
                     as_attachment=True, download_name=_LAST_FILENAME)


@app.errorhandler(413)
def too_large(_error):
    return _json_error("El archivo supera el límite máximo permitido de 15 MB.", 413)


def main() -> None:
    url = f"http://{HOST}:{PORT}"
    Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"\nAplicación disponible en: {url}")
    print("Para detener el servidor, presiona Ctrl+C en esta ventana.\n")
    app.run(host=HOST, port=PORT, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
