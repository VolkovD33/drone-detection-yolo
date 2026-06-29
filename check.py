import os

print("Проверка началась")

# Текущая папка
print("Мы в:", os.getcwd())

# Проверяем папки
print("drone_dataset существует:", os.path.exists("drone_dataset"))
print("data.yaml существует:", os.path.exists("drone_dataset/data.yaml"))

# Смотрим картинки
if os.path.exists("drone_dataset/train/images"):
    files = os.listdir("drone_dataset/train/images")
    print("Картинок в train:", len(files))
else:
    print("Папка train/images не найдена!")

print("Проверка закончена")