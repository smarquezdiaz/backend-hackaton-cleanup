from ultralytics import YOLO
import cv2

# model = YOLO("MejorModeloYOLO.pt")

model = YOLO("elmasmejorxd.pt")

WEBCAM_INDEX = 0
CONF_THRESHOLD = 0.6
IMGSZ = 640
CAP_BACKEND = cv2.CAP_AVFOUNDATION

cap = cv2.VideoCapture(WEBCAM_INDEX, CAP_BACKEND)
if not cap.isOpened():
    print("ERROR FATAL: No se pudo abrir la cámara. Revisa permisos en macOS.")
    exit()

print("Cámara abierta. Iniciando detección en tiempo real (presiona 'q' para salir)...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer el frame. Terminando stream.")
        break

    results = model.predict(source=frame, imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False, show=False)
    annotated_frame = results[0].plot()

    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = results[0].names[cls]
        print(f"Clase: {name} | Confianza: {conf:.2f}")

    cv2.imshow("Detección en Tiempo Real", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n--- Detección finalizada ---")

