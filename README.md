
# MLOps26 — Inside Airbnb

## Описание проекта

Проект предназначен для предсказания стоимости аренды жилья на основе датасета Inside Airbnb.

Реализованы:
- загрузка данных из Yandex Object Storage (S3);
- анализ и предобработка данных;
- обучение модели RandomForestRegressor;
- Pipeline для предобработки признаков и обучения модели;
- эксперименты и сравнение моделей с помощью MLflow;
- автоматические тесты с использованием pytest;
- CI с помощью GitHub Actions;
- REST API на FastAPI;
- интерактивное приложение на Streamlit для получения и анализа прогнозов.

## Структура проекта

```text
mlops26/
├── .github/
│   └── workflows/
│       └── tests.yml
├── notebooks/
│   └── 03_mlflow.ipynb
├── src/
│   ├── api.py
│   ├── pipeline.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   └── test_pipeline.py
├── app.py
├── Dockerfile
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
└── README.md
```

## Технический стек

- Python
- pandas
- numpy
- scikit-learn
- boto3
- MLflow
- pytest
- FastAPI
- Streamlit
- Plotly
- Docker
- GitHub Actions

## Настройка окружения

Для доступа к Yandex Object Storage создайте в корне проекта файл `secretkeys.py`:

```python
KEY_ID = "ваш_ключ"
ACCESS_KEY = "ваш_секретный_ключ"
```

Файл `secretkeys.py` не должен добавляться в Git.

Установите зависимости:

```powershell
pip install -r requirements.txt
```

Перед запуском приложения загрузите ключи в переменные окружения:

```powershell
$env:KEY_ID = python -c "import secretkeys; print(secretkeys.KEY_ID)"
$env:ACCESS_KEY = python -c "import secretkeys; print(secretkeys.ACCESS_KEY)"
```

## Обучение модели

Для загрузки данных из S3, обучения модели и сохранения Pipeline выполните:

```powershell
python -m src.train
```

Модель сохраняется в директории `models/`.

## MLflow

Эксперименты с различными параметрами модели реализованы в ноутбуке:

`notebooks/03_mlflow.ipynb`

В ноутбуке выполняется:
- обучение моделей с разными гиперпараметрами;
- логирование параметров и метрик;
- сохранение обученных моделей;
- сравнение результатов экспериментов с помощью `mlflow.search_runs()`.

Для запуска откройте ноутбук в Jupyter и выполните его ячейки последовательно.

## Тестирование

Для запуска автоматических тестов выполните:

```powershell
python -m pytest tests/ -v
```

Тесты проверяют:
- загрузку данных;
- работу Pipeline и предобработки признаков;
- обработку неизвестных категорий;
- сохранение и загрузку модели;
- работу API `/predict`.

## CI

Автоматический запуск тестов настроен с помощью GitHub Actions.

Workflow находится в файле:

`.github/workflows/tests.yml`

Тесты запускаются при отправке изменений в GitHub и создании Pull Request.

## Запуск REST API

Перед запуском Docker Compose загрузите ключи в переменные окружения, как описано в разделе «Настройка окружения».

Запустите обучение и API:

```powershell
docker compose up --build
```

Сначала выполняется обучение модели, затем запускается API.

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

## Запуск Streamlit

Streamlit-приложение самостоятельно загружает обучающие данные из Yandex S3 и обучает модель при первом запуске.

Перед запуском необходимо настроить переменные окружения `KEY_ID` и `ACCESS_KEY`.

Запустите приложение:

```powershell
python -m streamlit run app.py
```

Откройте в браузере:

`http://localhost:8501`

Возможности приложения:
- загрузка CSV-файла с новыми объектами недвижимости;
- получение прогнозов стоимости;
- просмотр результатов в таблице;
- расчет статистики прогнозов;
- интерактивная гистограмма распределения прогнозов;
- интерактивный boxplot для сравнения распределений;
- скачивание результатов прогнозирования в CSV.

Загружаемый CSV-файл должен содержать следующие признаки:

- `latitude`
- `longitude`
- `accommodates`
- `bathrooms`
- `bedrooms`
- `beds`
- `minimum_nights`
- `neighbourhood_cleansed`
- `property_type`
- `room_type`
