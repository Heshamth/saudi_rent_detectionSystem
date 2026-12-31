# Saudi Rent Predictor

A machine learning API that predicts the yearly rent of a house in Riyadh, Jeddah, Dammam or Khobar.

## the Results
Average error on 296 test houses:

| Model | Average error (SAR) |
|---|---|
| Baseline (median) | 42,699 |
| Linear regression + city + district | 27,624 |
| **Random forest + city + district** | **27,291** |

I chose the random forest, which averages the answers of many decision trees. The two models were close on the test houses, so I also compared them with 5-fold cross-validation. The forest won all 5 rounds, with an average error of 27,960 against 30,057 for linear regression.

## What I learned from the data
- **Duplicates:** 2,197 of the 3,718 rows (59%) were duplicates. I removed them because the same house could end up in both the training and test data, which makes the model look better than it is.
- **Unrealistic rents:** some normal-sized houses were listed for only 3,000 to 7,500 SAR a year. They were probably monthly rents entered by mistake. I removed houses below 25 or above 954 SAR per square meter.
- **District matters:** adding the district lowered the forest's cross-validation error from 32,903 to 27,960. It could still improve with more details about each house.

## Limitations of this program/model
- Small houses: only one house in the data is 100 m^2 or less, so the model can't predict small houses well.
- Districts with few listings: Hittin has only 7 houses, and the model's predictions there look too low.
- The listings show asking prices, not final rents.

## How to run it
1. Download the [Aqar dataset](https://www.kaggle.com/datasets/lama122/saudi-arabia-real-estate-aqar) and save it as `data/SA_Aqar.csv`
2. Install the libraries: `pip install -r requirements.txt`
3. Run `python clean.py`, then `python train.py`
4. Build it: `docker build -t saudi-rent .`
5. Run it: `docker run -p 8000:8000 saudi-rent`
6. Open http://127.0.0.1:8000/docs

## Built with the following:
Python, pandas, scikit-learn, FastAPI, SQLite, Docker