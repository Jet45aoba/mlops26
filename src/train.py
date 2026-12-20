
import os
import pickle
import boto3
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.pipeline import create_pipeline


# Настройка путей
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_DIR / "models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "model.pkl"


# Настройки S3
S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")

S3_ENDPOINT_URL = os.getenv(
    "S3_ENDPOINT_URL",
    "https://storage.yandexcloud.net"
)

S3_REGION = os.getenv("S3_REGION", "ru-central1")


# Загрузка данных из Yandex S3
def read_data():
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=os.getenv("KEY_ID"),
        aws_secret_access_key=os.getenv("ACCESS_KEY"),
        region_name=S3_REGION
    )

    response = s3.get_object(
        Bucket=S3_BUCKET,
        Key=S3_KEY
    )

    return pd.read_csv(response["Body"])


# Основной процесс обучения модели
def main():
    # Загружаем данные
    df = read_data()

    # Отделяем признаки от целевой переменной
    X = df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = df["price"]

    # Разделяем данные на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Определяем числовые и категориальные признаки
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Создаём Pipeline с предобработкой и моделью
    model = create_pipeline(
        numeric_features,
        categorical_features
    )

    # Обучаем модель
    model.fit(X_train, y_train)

    # Получаем прогнозы
    y_pred = model.predict(X_test)

    # Рассчитываем метрики качества
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")

    # Сохраняем обученную модель
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    print(f"Модель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
