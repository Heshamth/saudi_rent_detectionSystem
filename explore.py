import pandas as pd
#to make it easier to read
pd.options.display.float_format = "{:,.0f}".format
df = pd.read_csv("data/SA_Aqar.csv")

# Translate city names to English
cities = {
    "الرياض": "Riyadh",
    "جدة": "Jeddah",
    "الدمام": "Dammam",
    "الخبر": "Khobar",
}
df["city"] = df["city"].str.strip().replace(cities)
print(df["city"].unique())

# Hide the Arabic columns when printing
print(df.drop(columns=["district", "front", "details"]).head())
print(df.shape)
#ifno about the dataset
df.info()
print(df.isna().sum())
print(df["price"].describe())
#count duplicate rows
print(df.duplicated().sum())
#find median by city
print(df.groupby("city")["price"].median())

#print the values based on the price and from 3 columns city size and price cheapest to most expensive
print(df.sort_values("price")[["city", "size", "price"]].head(10))
print(df.sort_values("price")[["city", "size", "price"]].tail(10))