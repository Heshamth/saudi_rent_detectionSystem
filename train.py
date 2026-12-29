import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

df = pd.read_csv("data/SA_Aqar_cleaned.csv")
df["district"] = (df["district"].str.strip())
df = pd.get_dummies(df, columns=["city","district"])

#1 ffirst we split the data into train and test sets
train, test = train_test_split(df, test_size=0.2, random_state=42)
print("Train:", len(train)) 
print ("Test:", len(test)) 
#---------------------------
#2 Baseling: we guess the same price for every house
guess = train["price"].median()
print("Guess:", guess)
#---------------------------
#3 how wong is our guess on avg?
error = (test["price"] - guess).abs().mean()
print("average error:", round(error))
#---------------------------
#4 we seperate the classes X from the answer Y
not_clues = ["price","front","details"]
X_train = train.drop(columns=not_clues)
print("Number Of clues:", X_train.shape[1])
X_test = test.drop(columns=not_clues)
y_train = train["price"]
y_test = test["price"]
#---------------------------
#5 we train the model then predict the prices
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
#---------------------------
#6 How wrong is our model   on avg?
model_error = (y_test - predictions).abs().mean()
print("average model error:", round(model_error))
#---------------------------
#7 we make a better model using Random Forest
forest_model = RandomForestRegressor(random_state=42)
forest_model.fit(X_train, y_train)
forest_predictions = forest_model.predict(X_test)
forest_model_error = (y_test - forest_predictions).abs().mean()
print("average forest model error:", round(forest_model_error))
#---------------------------
#8 we use cross validation to see how well our model performs on unseen data with 5 exams
linear_scores = -cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
print("linear scores:", linear_scores)
print("linear avg:", round(linear_scores.mean()))
#---------------------------
forest_scores = -cross_val_score(forest_model, X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
print("forest scores:", forest_scores)
print("forest avg:", round(forest_scores.mean()))
#---------------------------
#9 what clues are the most important for the model?
importance = pd.Series(forest_model.feature_importances_, index=X_train.columns)
print("Feature Importance:")
print(importance.sort_values(ascending=False).head(10).round(3))
#---------------------------
#10 we save the model to use it later
joblib.dump({"model": forest_model, "columns": list(X_train.columns)}, "model.joblib")
print("model saved succesfully!")
