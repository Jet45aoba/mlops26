# MLOps26 — Inside Airbnb

## Описание проекта

Проект предназначен для предсказания стоимости аренды жилья на основе датасета Inside Airbnb

Реализованы загрузка данных из S3, анализ и предобработка данных, обучение модели RandomForestRegressor, сохранение модели в Pipeline и REST API для получения предсказаний

## Структура проекта

```text
mlops26/
├── notebooks/
├── src/
│   ├── api.py
│   ├── pipeline.py
│   └── train.py
├── Dockerfile
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
└── README.md
```

## Технический стек

- python
- pandas
- numpy
- scikit-learn
- boto3
- Docker
- FastAPI

## Настройка

Для доступа к Yandex Object Storage создайте в корне проекта файл `secretkeys.py`:

```python
KEY_ID = "ваш_ключ"
ACCESS_KEY = "ваш_секретный_ключ"
```

Установите зависимости:

```powershell
pip install -r requirements.txt
```

## Запуск проекта

Перед запуском Docker Compose загрузите ключи в переменные окружения:

```powershell
$env:KEY_ID = python -c "import secretkeys; print(secretkeys.KEY_ID)"
$env:ACCESS_KEY = python -c "import secretkeys; print(secretkeys.ACCESS_KEY)"
```

Запустите обучение и API:

```powershell
docker compose up --build
```

Сначала выполняется обучение модели, затем запускается API

## API

Адрес API: `http://localhost:8000`

Документация: `http://localhost:8000/docs`

Для получения предсказания отправьте POST-запрос на `/predict`.

Пример запроса в PowerShell:

```powershell
$body = @{
    latitude = 40.72
    longitude = -73.99
    accommodates = 2
    bathrooms = 1
    bedrooms = 1
    beds = 1
    minimum_nights = 2
    neighbourhood_cleansed = "Bedford-Stuyvesant"
    property_type = "Entire rental unit"
    room_type = "Entire home/apt"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

Пример ответа:

```json
{
    "prediction": 124.63
}
```
