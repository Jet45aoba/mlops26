
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split

from src.train import read_data
from src.pipeline import create_pipeline


# Настройки страницы
st.set_page_config(
    page_title="Airbnb Price Prediction",
    layout="wide"
)

st.title("Прогнозирование стоимости Airbnb")
st.write(
    "Загрузите CSV-файл с характеристиками объектов недвижимости, "
    "чтобы получить прогноз стоимости."
)


# Загрузка данных и обучение модели
@st.cache_resource
def load_model_and_baseline():
    # Загружаем обучающие данные из Yandex S3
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

    # Определяем типы признаков
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Создаём и обучаем модель
    model = create_pipeline(
        numeric_features,
        categorical_features
    )

    model.fit(X_train, y_train)

    # Получаем прогнозы на тестовой выборке
    baseline_predictions = model.predict(X_test)

    return model, baseline_predictions, X.columns.tolist()


# Загружаем модель
try:
    with st.spinner("Загружаем данные и обучаем модель..."):
        model, baseline_predictions, feature_columns = (
            load_model_and_baseline()
        )

    st.success("Модель успешно обучена и готова к работе.")

except Exception as error:
    st.error(
        "Не удалось загрузить данные или обучить модель. "
        "Проверьте настройки доступа к Yandex S3."
    )
    st.exception(error)
    st.stop()


# Загрузка пользовательского CSV-файла
st.header("Загрузка новых данных")

uploaded_file = st.file_uploader(
    "Выберите CSV-файл",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        # Читаем загруженный файл
        new_data = pd.read_csv(uploaded_file)

        if new_data.empty:
            st.error("Загруженный файл не содержит данных.")
            st.stop()

        st.subheader("Загруженные данные")
        st.dataframe(new_data.head())

        # Проверяем наличие необходимых признаков
        missing_columns = [
            column for column in feature_columns
            if column not in new_data.columns
        ]

        if missing_columns:
            st.error(
                "В файле отсутствуют обязательные столбцы: "
                + ", ".join(missing_columns)
            )
            st.stop()

        # Оставляем признаки, использованные при обучении
        X_new = new_data[feature_columns]

        # Получаем прогнозы
        predictions = model.predict(X_new)

        # Добавляем прогнозы в таблицу
        result = new_data.copy()
        result["predicted_price"] = predictions

        st.subheader("Результаты прогнозирования")
        st.dataframe(result)

        # Основные показатели
        st.header("Статистика прогнозов")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Количество объектов",
                len(predictions)
            )

        with col2:
            st.metric(
                "Средняя прогнозируемая цена",
                f"{np.mean(predictions):,.2f}"
            )

        with col3:
            st.metric(
                "Медианная прогнозируемая цена",
                f"{np.median(predictions):,.2f}"
            )

        st.write(
            f"Минимальная прогнозируемая цена: "
            f"{np.min(predictions):,.2f}"
        )

        st.write(
            f"Максимальная прогнозируемая цена: "
            f"{np.max(predictions):,.2f}"
        )

        # Интерактивная гистограмма распределений
        st.header("Сравнение распределений прогнозов")

        all_predictions = np.concatenate([
            baseline_predictions,
            predictions
        ])

        # Используем общие границы интервалов для обоих распределений
        x_min = float(np.min(all_predictions))
        x_max = float(np.max(all_predictions))

        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5

        bin_size = (x_max - x_min) / 30

        fig1 = go.Figure()

        fig1.add_trace(go.Histogram(
            x=baseline_predictions,
            name="Тестовая выборка",
            opacity=0.65,
            histnorm="probability",
            xbins=dict(
                start=x_min,
                end=x_max,
                size=bin_size
            ),
            hovertemplate=(
                "Интервал: %{x}<br>"
                "Доля объектов: %{y:.2%}<extra></extra>"
            )
        ))

        fig1.add_trace(go.Histogram(
            x=predictions,
            name="Новые данные",
            opacity=0.65,
            histnorm="probability",
            xbins=dict(
                start=x_min,
                end=x_max,
                size=bin_size
            ),
            hovertemplate=(
                "Интервал: %{x}<br>"
                "Доля объектов: %{y:.2%}<extra></extra>"
            )
        ))

        fig1.update_layout(
            title="Распределение прогнозируемых цен",
            xaxis_title="Прогнозируемая цена",
            yaxis_title="Доля объектов",
            barmode="overlay",
            hovermode="x unified",
            legend_title="Выборка"
        )

        st.plotly_chart(fig1, use_container_width=True)

        # Интерактивный boxplot
        fig2 = go.Figure()

        fig2.add_trace(go.Box(
            y=baseline_predictions,
            name="Тестовая выборка",
            boxmean=True
        ))

        fig2.add_trace(go.Box(
            y=predictions,
            name="Новые данные",
            boxmean=True
        ))

        fig2.update_layout(
            title="Сравнение распределений прогнозов",
            yaxis_title="Прогнозируемая цена",
            xaxis_title="Выборка",
            showlegend=False
        )

        st.plotly_chart(fig2, use_container_width=True)

        # Скачивание результатов
        csv_result = result.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Скачать результаты прогнозирования",
            data=csv_result,
            file_name="predictions.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error("Ошибка при обработке файла.")
        st.exception(error)
