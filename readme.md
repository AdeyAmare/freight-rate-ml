# Freight Rate Prediction

Predicts the posted rate of truck loads. The final model is a random forest that predicts rate per mile, then multiplies by distance.

## Setup

The assessment data is not included in this repo. Put these files in a `data/` folder:

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

Then create an environment and install the libraries (Windows):

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

Run everything from the project folder:

```bash
python -m src.validate
python -m src.predict
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv
```

- `src.validate` compares the models on a time-based split.
- `src.predict` trains the final model and writes `outputs/validation_predictions.csv` and `outputs/december_predictions.csv`.
- `score.py` (provided) checks both files and creates `scorer_results/candidate_december.png`.

## Project structure

```
src/
  clean.py        fixes data problems
  features.py     builds the model inputs
  validate.py     time-based split and model comparison
  predict.py      final model and predictions
01_eda.ipynb          data exploration and data-quality issues
02_validation.ipynb   split, model comparison, validation charts
03_final_results.ipynb  final predictions and the December chart
outputs/          prediction files
scorer_results/   December chart from score.py
score.py          provided scorer
```

## Approach

**Data cleaning** (`src/clean.py`)
- Negative weights (292 in train, 145 in validation) were sign typos, so I used the absolute value.
- A few distances were far from their route's usual distance, so I replaced them with the route's median.
- Blank `market_index` values were filled with that day's average. Blank weights are left for the model to handle.

**Split and validation**
- The validation loads (Nov-Dec) come after the training loads (Jan-Oct), so I split by time: learn on Jan-Aug, test on Sep-Oct.
- Impossible prices (under $1.2 or over $5 per mile, about 1.4% of rows) are removed from the learning data only. The test rows keep them, so the score is honest.
- The final model is retrained on all the training loads.

**Features** (`src/features.py`)
- Distance, equipment, pickup and delivery city and coordinates, weight, `market_index`, `quote_signal`, the day's average of both signals, and day of week.
- No month column, because the model never sees Nov or Dec in training. The market signals carry the time information.

**December chart**
- The December file has no market data, so each day's average `market_index` and `quote_signal` from `validation.csv` is used. These are inputs, not prices.

## Results (Sep-Oct test)

| Model | Average error |
|---|---|
| Baseline (average rate per mile by equipment) | 10.8% |
| Linear regression | 7.1% |
| LightGBM | 4.5% |
| Random forest (final) | 4.0% |

The random forest gave 4.0% across the settings I tried. LightGBM's best setting reached 4.3%.