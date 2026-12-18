import pickle

import numpy as np
from fastapi.testclient import TestClient

from src import api


# Создаём тестовую модель
class TestModel:
    def predict(self, data):
        return np.array([123.456])


# Проверяем работу запроса POST /predict
def test_predict_endpoint(tmp_path, monkeypatch):
    # Сохраняем тестовую модель во временный файл
    model_path = tmp_path / 'model.pkl'

    with open(model_path, 'wb') as file:
        pickle.dump(TestModel(), file)

    # Указываем API путь к тестовой модели
    monkeypatch.setattr(api, 'MODEL_PATH', model_path)

    # Отправляем тестовый запрос
    with TestClient(api.app) as client:
        response = client.post('/predict', json={
            'latitude': 55.7,
            'longitude': 37.6,
            'accommodates': 2,
            'bathrooms': 1,
            'bedrooms': 1,
            'beds': 1,
            'minimum_nights': 2,
            'neighbourhood_cleansed': 'Центральный',
            'property_type': 'Apartment',
            'room_type': 'Entire home'
        })

    # Проверяем ответ API
    assert response.status_code == 200
    assert response.json() == {'prediction': 123.46}