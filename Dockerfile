# Базовый легковесный образ Python 3.11
FROM python:3.11-slim

WORKDIR /app

# Системные библиотеки для OpenCV и перекодирования видео H.264 для браузера
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Устанавливаем PyTorch (резервный режим CPU для запуска на любом компьютере) и зависимости проекта
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Копируем конфигурации и исходный код приложения
COPY configs/ configs/
COPY src/ src/

# Каталоги для весов, логов и временных видео (монтируются через volumes в docker-compose.yml)
RUN mkdir -p models logs temp

EXPOSE 8000 8501

# По умолчанию запускается сервер REST API (сервис ui переопределяет команду в docker-compose.yml)
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
