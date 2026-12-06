import pandas as pd

FEATURES = [
    "pickup", "delivery", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight",
    "market_index", "day_market",
    "quote_signal", "day_quote",
    "day_of_week",
]


def add_features(df):
    df = df.copy()

    # Day of week (Monday = 0)
    df["day_of_week"] = df.date.dt.dayofweek

    # The day's average market_index and quote_signal
    df["day_market"] = df.groupby("date").market_index.transform("mean")
    df["day_quote"] = df.groupby("date").quote_signal.transform("mean")

    # Text columns become categories so LightGBM can use them
    for col in ["pickup", "delivery", "equipment"]:
        df[col] = df[col].astype("category")

    return df


if __name__ == "__main__":
    from clean import clean

    train = pd.read_csv("data/train-test.csv", parse_dates=["date"])
    val = pd.read_csv("data/validation.csv", parse_dates=["date"])
    train = add_features(clean(train))
    val = add_features(clean(val))
    print("train features:", train[FEATURES].shape)
    print("val features:", val[FEATURES].shape)
    print("blank day_market:", train.day_market.isna().sum(), val.day_market.isna().sum())