import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.clean import clean
from src.features import add_features, FEATURES

train = pd.read_csv("data/train-test.csv", parse_dates=["date"])
train = add_features(clean(train))
train["rpm"] = train.posted_rate / train.distance

# Split by time: learn from Jan-Aug, test on Sep-Oct
learn = train[train.date < "2025-09-01"]
test = train[train.date >= "2025-09-01"]

# Remove impossible prices from the learning data only
learn = learn[learn.rpm.between(1.2, 5)]
print("learn rows:", len(learn), "| test rows:", len(test))


def score(name, predicted_rate):
    error = (predicted_rate - test.posted_rate).abs()
    print(name, "| average error $", round(error.mean()), "| average error %", round((error / test.posted_rate).mean() * 100, 1))


# 1. Baseline: average rate per mile for each equipment type
avg_rpm = learn.groupby("equipment", observed=True).rpm.mean()
score("Baseline", test.equipment.map(avg_rpm).astype(float) * test.distance)


# 2. Linear regression (needs numbers only, so equipment becomes 0/1 columns)
def linear_data(df):
    X = pd.get_dummies(df[["equipment"]], dtype=float)
    X["log_distance"] = np.log(df.distance)
    X["weight"] = df.weight.fillna(learn.weight.median())
    X["market_index"] = df.market_index
    X["quote_signal"] = df.quote_signal
    return X


linear = LinearRegression().fit(linear_data(learn), learn.rpm)
score("Linear regression", linear.predict(linear_data(test)) * test.distance)


# 3. Random forest (needs numbers only and no blanks)
def forest_data(df):
    X = df[FEATURES].copy()
    for col in ["pickup", "delivery", "equipment"]:
        X[col] = X[col].cat.codes
    return X.fillna(learn.weight.median())


forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=1)
forest.fit(forest_data(learn), learn.rpm)
score("Random forest", forest.predict(forest_data(test)) * test.distance)

# 4. LightGBM
model = LGBMRegressor(objective="l1", n_estimators=500, learning_rate=0.05, verbose=-1)
model.fit(learn[FEATURES], learn.rpm)
score("LightGBM", model.predict(test[FEATURES]) * test.distance)

# 5. Try a few settings for each of the two best models
print("\n--- trying settings ---")

for objective in ["l1", "regression"]:
    for leaves in [31, 63]:
        m = LGBMRegressor(objective=objective, num_leaves=leaves, n_estimators=500, learning_rate=0.05, verbose=-1)
        m.fit(learn[FEATURES], learn.rpm)
        score(f"LightGBM {objective} leaves={leaves}", m.predict(test[FEATURES]) * test.distance)

for leaf in [2, 10]:
    f = RandomForestRegressor(n_estimators=100, min_samples_leaf=leaf, n_jobs=-1, random_state=1)
    f.fit(forest_data(learn), learn.rpm)
    score(f"Random forest min_samples_leaf={leaf}", f.predict(forest_data(test)) * test.distance)