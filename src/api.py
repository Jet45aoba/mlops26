
import os
import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "/app/models/model.pkl")
)

model = None


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    print(f"Модель загружена: {MODEL_PATH}")
    yield


app = FastAPI(
    title="MLOps26 API",
    description="API для предсказания стоимости аренды жилья",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {"message": "MLOps26 API работает"}


@app.post("/predict")
def predict(listing: Listing):
    data = pd.DataFrame([listing.model_dump()])
    prediction = model.predict(data)

    return {
        "prediction": round(float(prediction[0]), 2)
    }
