import glob
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

# Загружаем обученную модель
model = YOLO("runs/detect/train/weights/best.pt")

# Ищем картинки для теста
test_paths = glob.glob("drone_dataset/valid/images/*.jpg") + glob.glob("drone_dataset/valid/images/*.png")

print(f"📸 Найдено картинок: {len(test_paths)}")

# Показываем первые 8 результатов
for i, path in enumerate(test_paths[:8]):
    result = model.predict(path)[0]
    img = Image.fromarray(result.plot())
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Дрон #{i+1} (уверенность: {result.boxes.conf[0]:.2%}" if result.boxes else "Нет дронов")
    plt.show()