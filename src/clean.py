import pandas as pd


def clean(df):
    df = df.copy()

    # Negative weights are sign typos (the max is +47,500, the min is -47,500)
    df["weight"] = df["weight"].abs()

    # Fix distances far from their route's usual distance
    df["lane"] = df.pickup + "-" + df.delivery
    lane_median = df.groupby("lane").distance.transform("median")
    off = (df.distance / lane_median - 1).abs() > 0.25
    df.loc[off, "distance"] = lane_median[off]

    # Fill blank market_index with that day's average
    day_avg = df.groupby("date").market_index.transform("mean")
    df["market_index"] = df.market_index.fillna(day_avg)

    return df


if __name__ == "__main__":
    train = pd.read_csv("data/train-test.csv", parse_dates=["date"])
    val = pd.read_csv("data/validation.csv", parse_dates=["date"])
    train, val = clean(train), clean(val)
    print("negative weights:", (train.weight < 0).sum(), (val.weight < 0).sum())
    print("blank market_index:", train.market_index.isna().sum(), val.market_index.isna().sum())
    print("blank weight (kept):", train.weight.isna().sum(), val.weight.isna().sum())