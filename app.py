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

# Cargar el modelo pre-entrenado al iniciar
# Asume que el archivo 'modelo_entrenado.pt' está en la misma carpeta
MODEL_PATH = "modelo_entrenado.pt"
if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)
else:
    model = None
    print(f"Advertencia: No se encontró el modelo en {MODEL_PATH}")

@app.get("/")
def read_root():
    return {"message": "Parking Detection Microservice is running. Visita /docs para probar."}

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
            
            class_name = model.names[class_id]

            if class_name == "free_space":
                free_count += 1
            elif class_name == "occupied_space":
                occupied_count += 1

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            })

        # La lógica de "isOccupied" general podría ser que si hay al menos un lugar libre,
        # el estacionamiento (recinto) no está completamente ocupado.
        # O si es una foto de un solo cajón, dependemos de class_name.
        is_occupied = free_count == 0 and occupied_count > 0

        return {
            "summary": {
                "free_spaces": free_count,
                "occupied_spaces": occupied_count,
                "total_spaces": free_count + occupied_count,
                "is_fully_occupied": is_occupied
            },
            "detections": detections
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    # Corre el servidor en el puerto 5000 por defecto
    uvicorn.run(app, host="0.0.0.0", port=5000)
