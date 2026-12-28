import pandas as pd
#to make it easier to read
pd.options.display.float_format = "{:,.0f}".format
df = pd.read_csv("data/SA_Aqar.csv")

#for translation now
cities = {
    "الرياض": "Riyadh",
    "جدة": "Jeddah",
    "الدمام": "Dammam",
    "الخبر": "Khobar",
}
df["city"] = df["city"].str.strip().replace(cities)
print(df["city"].unique())
#1 now to remove the duplicates
print("Before:", len(df))
df = df.drop_duplicates()
#2After removing duplicates
print("After:", len(df))
#3 adding a price per square meter column
df = df[df["size"] > 0]
df ["price_per_sqm"] = df["price"] / df["size"]
#4 seeing whats normal
print(df["price_per_sqm"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]))

#choosing the lower limit
low = df[df["price_per_sqm"].between(11,92)]
print(low.sort_values("price_per_sqm")[["city", "size", "price", "price_per_sqm"]].to_string())

#5 now we keep realistic prices only
df = df[df["price_per_sqm"].between(25, 954)]
print("After filter:", len(df))

#6 we remove the helper column and then save it to a new csv file
df = df.drop(columns=["price_per_sqm"])
df .to_csv("data/SA_Aqar_cleaned.csv", index=False)
print("cleaned data has been saved!")
