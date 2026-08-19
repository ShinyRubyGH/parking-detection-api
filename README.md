# Microservicio de IA - Detección de Estacionamientos (YOLO)

Este es el microservicio encargado del análisis y procesamiento de imágenes mediante Inteligencia Artificial. Está construido en **Python** utilizando **FastAPI** para la exposición de endpoints y **Ultralytics (YOLOv8)** para la inferencia sobre nuestro modelo de visión computacional.

Su función principal es recibir una fotografía desde el backend de Node.js, identificar cuántos y cuáles espacios de estacionamiento están en estado `free_space` (libres) u `occupied_space` (ocupados), y retornar las coordenadas exactas de cada vehículo/cajón.

---

## 📋 Requisitos Previos

1. **Python** (Se recomienda la versión 3.8 a 3.11).
2. Opcional pero recomendado: Dependiendo del hardware, tener instalados los drivers de **CUDA (NVIDIA)** si se desea acelerar la inferencia por GPU. Por defecto, funciona perfectamente utilizando la CPU.

---

## ⚙️ Archivos Vitales Necesarios

Para que este microservicio pueda levantar y funcionar correctamente, necesitas asegurarte de que el siguiente archivo esté presente en la raíz de esta carpeta:

- **`modelo_entrenado.pt`**: Son los "pesos" o el cerebro del modelo previamente entrenado. Pesa aproximadamente 51 MB. Sin este archivo, la IA no tendrá el conocimiento para reconocer las imágenes y el servidor lanzará un error.

*(Nota: También existe un archivo `Modelo_ya_entrenado.ipynb` con propósitos de investigación visual, pero no es estrictamente necesario para levantar el servidor).*

---

## 🚀 Instalación y Configuración

Es una buena práctica correr las aplicaciones de Python dentro de un entorno virtual para no ensuciar tu computadora con librerías globales.

Abre tu terminal en la carpeta `microservicio_modelo` y ejecuta:

1. **Crear y activar el entorno virtual**
   - **En Windows:**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **En Mac/Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

2. **Instalar Dependencias**
   Instala todas las librerías necesarias (`fastapi`, `uvicorn`, `ultralytics`, `python-multipart`, etc.) a través del archivo de requerimientos:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ ¿Cómo correr el código?

Con tu entorno virtual activado, ejecuta el siguiente comando para levantar el servidor:

```bash
uvicorn app:app --host 0.0.0.0 --port 5000 --reload
```

- `--port 5000`: Fija el puerto en el 5000 (OBLIGATORIO para que el Backend de Node pueda comunicarse de forma predeterminada con este servicio).
- `--reload`: Hace que el servidor se reinicie automáticamente si detecta algún cambio en el archivo `app.py`.

---

## 🌐 Endpoints y Documentación Interactiva

Una vez que el servidor reporte *"Application startup complete"*, FastAPI autogenera una ventana de pruebas interactiva (Swagger) igual que la que tenemos en Node.

Puedes visualizarla y probar subir imágenes de forma directa accediendo en tu navegador a:
👉 **http://localhost:5000/docs**

### Endpoints principales:
- **`POST /analyze`**: Recibe un archivo tipo `multipart/form-data` con la llave `image`. Retorna un JSON con conteos y la propiedad `detections` conteniendo cajas limitadoras (`[x1, y1, x2, y2]`) de cada auto y espacio vacío, así como el nivel de confianza (confidence) del algoritmo.
