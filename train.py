# train.py - Обучение YOLOv8 на датасете дронов

import warnings
import random
import numpy as np
import torch
from ultralytics import YOLO

warnings.filterwarnings('ignore')

seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)

print("🔥 Настройка завершена")

print("🚀 Загружаем YOLOv8...")
model = YOLO("yolov8n.pt")

print("🔥 Начинаем обучение...")
print("⏳ Это займёт 30-60 минут")

results = model.train(
    data="drone_dataset/data.yaml",  # <--- ЭТОТ ПУТЬ ПРОВЕРЬ
    epochs=50,
    imgsz=640,
    batch=16,
    seed=seed,
    save_period=10,
    project="runs",
    name="drone_detector",
    exist_ok=True,
)

print("✅ Обучение завершено!")

metrics = model.val()

print("\n" + "="*50)
print("📈 ИТОГОВЫЕ МЕТРИКИ:")
print("="*50)
print(f"mAP@0.5:      {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Precision:    {metrics.box.mp:.4f}")
print(f"Recall:       {metrics.box.mr:.4f}")
print("="*50)

print("\n🎉 Всё готово! Модель обучена.")