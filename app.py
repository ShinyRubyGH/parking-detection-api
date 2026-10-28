import os
import io
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO

app = FastAPI(
    title="Parking Detection API",
    description="Microservicio de IA para detección de espacios de estacionamiento usando YOLO",
    version="1.0.0"
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar el modelo pre-entrenado al iniciar (prioriza el nuevo best(1).pt)
MODEL_CANDIDATES = ["best(1).pt", "best.pt", "modelo_entrenado.pt"]
MODEL_PATH = None

for candidate in MODEL_CANDIDATES:
    if os.path.exists(candidate):
        MODEL_PATH = candidate
        break

if MODEL_PATH and os.path.exists(MODEL_PATH):
    print(f"Cargando modelo YOLO desde: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print(f"Clases del modelo cargado: {model.names}")
else:
    model = None
    print(f"Advertencia: No se encontró ningún modelo en los candidatos: {MODEL_CANDIDATES}")

@app.get("/")
def read_root():
    return {
        "message": "Parking Detection Microservice is running. Visita /docs para probar.",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "classes": model.names if model else {}
    }

@app.post("/predict")
async def predict_parking(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=500, content={"error": "El modelo no está cargado."})

    try:
        # Leer la imagen subida
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(status_code=400, content={"error": "El archivo subido no es una imagen válida."})

        # Realizar la inferencia
        results = model(img)
        
        # Procesar los resultados
        detections = []
        free_count = 0
        occupied_count = 0

        # Asumiendo batch=1 (una sola imagen a la vez)
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            raw_class_name = str(model.names.get(class_id, class_id)).strip().lower()

            # Soporte completo para el nuevo modelo (vacio, ocupado) y modelos previos (free_space, occupied_space)
            if raw_class_name in ["vacio", "vacío", "free_space", "free", "libre", "empty"]:
                standard_name = "free_space"
                free_count += 1
            elif raw_class_name in ["ocupado", "occupied_space", "occupied", "busy"]:
                standard_name = "occupied_space"
                occupied_count += 1
            else:
                standard_name = raw_class_name
                # Fallback por índice numérico si las etiquetas son 0 = vacio, 1 = ocupado
                if class_id == 0:
                    standard_name = "free_space"
                    free_count += 1
                elif class_id == 1:
                    standard_name = "occupied_space"
                    occupied_count += 1

            detections.append({
                "class_id": class_id,
                "class_name": standard_name,
                "raw_label": raw_class_name,
                "confidence": round(confidence, 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            })

        # Recinto completamente ocupado si no hay plazas libres y hay al menos 1 ocupada
        is_occupied = free_count == 0 and occupied_count > 0

        return {
            "summary": {
                "free_spaces": free_count,
                "occupied_spaces": occupied_count,
                "total_spaces": free_count + occupied_count,
                "is_fully_occupied": is_occupied,
                "model_used": MODEL_PATH
            },
            "detections": detections
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    # Corre el servidor en el puerto 5000 por defecto
    uvicorn.run(app, host="0.0.0.0", port=5000)
