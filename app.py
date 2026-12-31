from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
from pydantic import BaseModel, Field
import sqlite3


#this is the API that will serve our model
app = FastAPI(title="Saudi Rent Detection System")
#load the model and the columns used for training once when the API starts, so we don't have to load it every time a request is made
saved_model = joblib.load("model.joblib")
model = saved_model["model"]
columns = saved_model["columns"]

#we create table once if it doesnt exist, so we can save the predictions to it
conn = sqlite3.connect("predictions.db")
conn.execute("""
CREATE TABLE IF NOT EXISTS predictions (
id INTEGER PRIMARY KEY,
city TEXT,
district TEXT,
size REAL,
price INTEGER,
details TEXT,
created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()
conn.close()

#what the user must send to the API to get a prediction
class House(BaseModel):
    city: str
    district: str
    size: float = Field(gt=0)
    property_age: int = Field(ge=0)
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    livingrooms: int = Field(ge=0)
    #option fields, these are used if the user leaves them out
    kitchen: int = 1 
    garage: int = 0
    driver_room: int = 0
    maid_room: int = 0
    furnished: int = 0
    ac: int = 0
    roof: int = 0
    pool: int = 0
    frontyard: int = 0
    basement: int = 0
    duplex: int = 0
    stairs: int = 0
    elevator: int = 0
    fireplace: int = 0


@app.get("/") #if user visits then run the function below
def home(): #function that will run when user visits the home page
    return {"message": "API is working!"}
@app.get("/price-per-square-meter") #this will return the price per sqm from the user
def price_per_square_meter(price: float, size: float):
    if size <= 0:
        return {"error": "Size must be greater than zero."}
    price_per_sqm = price / size
    return {"price_per_square_meter": price_per_sqm}
#---------------------------
@app.post("/predict") #this will return the predicted price from the user
def predict(house: House):
    data = house.model_dump() #convert the house object to a dictionary
    city = "city_" + data.pop("city").strip() #get the city and remove it from the dictionary
    district = "district_" + data.pop("district").strip() #get the district and remove it from the dictionary
    #raising exceptions if the city or district is not in the columns used for training
    if city not in columns:
        raise HTTPException(status_code=422, detail="Unknown city: " + city)
    if district not in columns:
        raise HTTPException(status_code=422, detail="Unknown district: " + district)


    row = pd.DataFrame([data]).reindex(columns=columns, fill_value=0)
    row[city] = 1
    row[district] = 1

    price = model.predict(row)[0]
    price = round(price)

    conn = sqlite3.connect("predictions.db")
    conn.execute(
        "INSERT INTO predictions (city, district, size, price, details) VALUES (?, ?, ?, ?, ?)",
        (house.city, house.district, house.size, price, house.model_dump_json()),
    )
    conn.commit()
    conn.close()

    return {"predicted_price": price}

@app.get("/history") #this will return the history of predictions made by the API
def history():
    conn = sqlite3.connect("predictions.db")
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    return {"Prediction": rows}




