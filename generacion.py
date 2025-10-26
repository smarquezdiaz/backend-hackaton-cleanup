from ultralytics import YOLO

# =====================================
# 1️⃣ Cargar modelo preentrenado más preciso
# =====================================
# YOLO small (más preciso que nano)
model = YOLO("yolo11s.pt")

# =====================================
# 2️⃣ Entrenamiento con dataset balanceado
# =====================================
# Asegurate de que tu data.yaml esté correcto y balanceado
# data.yaml debe apuntar a:
# - train: ruta a carpeta con imágenes de entrenamiento
# - val: ruta a carpeta con imágenes de validación
# - nc: número de clases
# - names: nombres de clases
dataset_yaml = "Clasificación-de-residuos-1/data.yaml"

results = model.train(
    data=dataset_yaml,
    epochs=40,        # aumentar cantidad de iteraciones
    imgsz=640,        # tamaño de imagen
    batch=16,         # batch size, ajustá si tu Mac no aguanta
    patience=10,      # early stopping
    plots=True        # guarda gráficos de entrenamiento
)

# =====================================
# 3️⃣ Guardar modelo entrenado
# =====================================
# Al final del entrenamiento, el modelo se guarda automáticamente
# pero podés forzar un nombre específico así:
model_path = "MejorModeloYOLO_small.pt"
model.save(model_path)
print(f"Modelo entrenado guardado en: {model_path}")

# =====================================
# 4️⃣ Tips para aumentar dataset y augmentations
# =====================================
# - Tomar más fotos por clase desde diferentes ángulos
# - Usar data augmentation:
#   - Rotaciones ±15°
#   - Zoom 0.9-1.1
#   - Brillo y contraste
#   - Flip horizontal/vertical
# Esto se puede hacer desde Roboflow o usando Albumentations
