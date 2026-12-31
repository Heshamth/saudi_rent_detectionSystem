import pandas as pd

df = pd.read_csv("data/SA_Aqar_cleaned.csv")
print("Houses of 100 m2 or less:", (df["size"] <=100).sum())

hittin = df[df["district"].str.strip() == "حي حطين"]
print("Houses in حي حطين:", len(hittin))
print(hittin.sort_values("size")[["size", "price", "bedrooms","property_age"]].head(10))
