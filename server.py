import asyncio
import websockets
import json
from ultralytics import YOLO
import cv2

model = YOLO("elmasmejorxd.pt")
WEBCAM_INDEX = 0
CONF_THRESHOLD = 0.6
IMGSZ = 640
CAP_BACKEND = cv2.CAP_AVFOUNDATION

cap = cv2.VideoCapture(WEBCAM_INDEX, CAP_BACKEND)
if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

detections_for_ws = []
running = True

async def websocket_server(websocket):
    global detections_for_ws, running
    while running:
        await asyncio.sleep(0.01)
        if detections_for_ws:
            await websocket.send(json.dumps({"detections": detections_for_ws}))

async def main():
    global running, detections_for_ws
    ws_server = await websockets.serve(websocket_server, "localhost", 8765)
    print("Servidor WebSocket iniciado en ws://localhost:8765")

    try:
        while running:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(source=frame, imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False, show=False)
            annotated_frame = results[0].plot()

            detections_for_ws = []
            for box in results[0].boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = results[0].names[cls]
                xyxy = box.xyxy[0].tolist()
                detections_for_ws.append({"class": name, "confidence": conf, "bbox": xyxy})

            cv2.imshow("Detección en Tiempo Real", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False
                break

            await asyncio.sleep(0)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        ws_server.close()
        await ws_server.wait_closed()
        print("Detección finalizada y WebSocket cerrado")

asyncio.run(main())
