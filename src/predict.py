import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.clean import clean
from src.features import add_features, FEATURES

train = pd.read_csv("data/train-test.csv", parse_dates=["date"])
val = pd.read_csv("data/validation.csv", parse_dates=["date"])

# Clean both together so the fixes and the category codes match
n = len(train)
both = add_features(clean(pd.concat([train, val], ignore_index=True)))
train = both.iloc[:n].copy()
val = both.iloc[n:].copy()

# Learn from ALL the training loads (minus the impossible prices)
train["rpm"] = train.posted_rate / train.distance
train = train[train.rpm.between(1.2, 5)]


def forest_data(df):
    X = df[FEATURES].copy()
    for col in ["pickup", "delivery", "equipment"]:
        X[col] = X[col].cat.codes
    return X.fillna(train.weight.median())


forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=1)
forest.fit(forest_data(train), train.rpm)

# Predict rate per mile, then multiply by distance to get the price
val["predicted_rate"] = forest.predict(forest_data(val)) * val.distance

# Fill the template in its original order and save
template = pd.read_csv("data/validation-predictions-template.csv")
template["predicted_rate"] = template.load_id.map(val.set_index("load_id").predicted_rate).round(2)
template.to_csv("outputs/validation_predictions.csv", index=False)

print("rows:", len(template))
print("blank predictions:", template.predicted_rate.isna().sum())
print(template.predicted_rate.describe().round(0))


# ---- December chart ----
dec = pd.read_csv("data/december-chart-inputs.csv", parse_dates=["date"])
X = dec.copy()

# Coordinates for the two cities, copied from the training data
p = train[train.pickup == "Lexington"].iloc[0]
d = train[train.delivery == "Fort Wayne"].iloc[0]
X["pickup_lat"], X["pickup_lon"] = p.pickup_lat, p.pickup_lon
X["delivery_lat"], X["delivery_lon"] = d.delivery_lat, d.delivery_lon

# Market data: each day's average from validation.csv
daily = val.groupby("date")[["market_index", "quote_signal"]].mean()
X["market_index"] = X.date.map(daily.market_index)
X["day_market"] = X.market_index
X["quote_signal"] = X.date.map(daily.quote_signal)
X["day_quote"] = X.quote_signal
X["day_of_week"] = X.date.dt.dayofweek

# Same category codes as the training data
for col in ["pickup", "delivery", "equipment"]:
    X[col] = pd.Categorical(X[col], categories=train[col].cat.categories)

dec["predicted_rate"] = (forest.predict(forest_data(X)) * dec.distance).round(2)
dec.to_csv("outputs/december_predictions.csv", index=False)
print(dec[["date", "predicted_rate"]].describe().round(0))