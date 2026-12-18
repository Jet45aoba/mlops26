from io import BytesIO
from unittest.mock import patch

import pandas as pd

from src.train import read_data


# Проверяем, что функция правильно загружает и читает CSV-файл
def test_read_data():
    csv_data = (
        b'latitude,longitude,price\n'
        b'55.7,37.6,100\n'
        b'55.8,37.5,200\n'
    )

    fake_response = {
        'Body': BytesIO(csv_data)
    }

    with patch('src.train.boto3.client') as mock_client:
        mock_client.return_value.get_object.return_value = fake_response

        result = read_data()

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (2, 3)
    assert list(result.columns) == ['latitude', 'longitude', 'price']
    assert result['price'].tolist() == [100, 200]

    mock_client.return_value.get_object.assert_called_once()