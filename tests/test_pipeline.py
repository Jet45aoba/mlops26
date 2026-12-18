import pickle

import pandas as pd

from src.pipeline import create_pipeline


# Создаём искусственные данные для тестирования
def create_test_data():
    X = pd.DataFrame({
        'latitude': [55.7, 55.8, None, 55.9, 55.6, 55.5],
        'accommodates': [2, 4, 3, None, 2, 5],
        'property_type': [
            'Apartment', 'House', 'Apartment',
            None, 'Hotel', 'House'
        ],
        'room_type': [
            'Entire home', 'Private room', 'Entire home',
            'Shared room', 'Private room', 'Entire home'
        ]
    })

    y = pd.Series([100, 200, 150, 120, 180, 250])

    return X, y


# Проверяем, что Pipeline обучается и обрабатывает пропуски
def test_pipeline_fits_with_missing_values():
    X, y = create_test_data()

    model = create_pipeline(
        numeric_features=['latitude', 'accommodates'],
        categorical_features=['property_type', 'room_type']
    )

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert all(pd.notna(predictions))


# Проверяем, что Pipeline обрабатывает неизвестные категории
def test_pipeline_handles_unknown_categories():
    X, y = create_test_data()

    model = create_pipeline(
        numeric_features=['latitude', 'accommodates'],
        categorical_features=['property_type', 'room_type']
    )

    model.fit(X, y)

    new_data = pd.DataFrame({
        'latitude': [55.7],
        'accommodates': [2],
        'property_type': ['New property type'],
        'room_type': ['New room type']
    })

    predictions = model.predict(new_data)

    assert len(predictions) == 1


# Проверяем, что сохранённая и загруженная модели дают одинаковые предсказания
def test_pipeline_save_and_load(tmp_path):
    X, y = create_test_data()

    model = create_pipeline(
        numeric_features=['latitude', 'accommodates'],
        categorical_features=['property_type', 'room_type']
    )

    model.fit(X, y)
    predictions_before = model.predict(X)

    model_path = tmp_path / 'model.pkl'

    with open(model_path, 'wb') as file:
        pickle.dump(model, file)

    with open(model_path, 'rb') as file:
        loaded_model = pickle.load(file)

    predictions_after = loaded_model.predict(X)

    assert (predictions_before == predictions_after).all()