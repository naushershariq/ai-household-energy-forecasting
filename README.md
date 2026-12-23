# AI-Powered Household Energy Consumption Forecasting System

An educational Python project for exploring household electricity use and, in later stages, forecasting daily consumption for seven days. Forecasts will be estimates and cannot guarantee future electricity usage.

## Current stage

Stages 1–7 provide data preparation, exploratory data analysis (EDA), feature engineering, chronological model evaluation, recursive seven-day forecasting, high-consumption detection and an interactive Streamlit dashboard.

## Dataset and attribution

The source is [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), by Georges Hebrail and Alice Berard, UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C58K54). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains minute-level measurements from one household in Sceaux, France, from December 2006 to November 2010. The raw file is downloaded locally and excluded from Git.

## Setup

Use Python 3.10 or newer. From the project directory, create and activate a virtual environment, then install dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Prepare data

```bash
python scripts/download_data.py
```

The script downloads the UCI archive if the raw text file is absent, then writes `data/processed/daily_energy.csv` and `data/processed/quality_report.json`. Both outputs and the raw data are ignored by Git. Delete the local raw file if you need to download it again.

## How daily energy is calculated

`Global_active_power` is the average power in kW for one minute. Each reading contributes `kW × (1/60 hour)` kWh. Daily observed energy is the sum of those contributions. For example, 2 kW for 1,440 minutes gives 48 kWh.

Missing markers and nonnumeric or infinite measurements become missing values. Negative active power is treated as invalid for this consumption target. Timestamps are parsed as day/month/year, sorted, and checked for duplicates and whole-minute alignment. The source has no timezone information, so the pipeline treats each recorded calendar day as 1,440 minutes. It does not infer daylight-saving adjustments.

`energy_kwh` is available only when all 1,440 active-power readings are valid. Incomplete days retain their partial `observed_energy_kwh` and `valid_minutes` for inspection, with a blank `energy_kwh`. Days with no valid readings have blank observed energy too. `coverage_fraction` is valid minutes divided by 1,440. No missing readings are imputed.

## Project layout

```text
app.py                         # Streamlit dashboard entry point
src/dashboard.py               # dashboard views and report loading
tests/test_dashboard.py        # Streamlit view and error-handling tests
src/__init__.py                # marks the source package
src/data_loader.py             # download and read source data
src/preprocessing.py           # clean and aggregate readings
scripts/download_data.py       # preparation entry point
tests/test_preprocessing.py    # small synthetic preprocessing tests
src/eda.py                    # summaries and chart generation
scripts/run_eda.py            # generate charts from prepared data
tests/test_eda.py             # EDA validation and chart tests
src/feature_engineering.py     # calendar, lag and rolling features
scripts/build_features.py      # save the supervised feature table
tests/test_features.py         # feature alignment and leakage tests
src/train.py                   # model fitting, selection and artifact saving
src/evaluate.py                # regression metrics
scripts/train_models.py        # training entry point
tests/test_training.py          # training and evaluation tests
src/forecast.py                 # recursive forecasts and backtesting
scripts/forecast_week.py        # generate forecasts and reports
tests/test_forecasting.py       # recursive forecasting tests
src/anomaly_detection.py       # high-consumption detection and chart
scripts/detect_anomalies.py     # generate anomaly reports
tests/test_anomaly_detection.py # anomaly detection tests
data/processed/                # generated daily data and quality report
reports/eda/                  # generated charts and summary
reports/model_evaluation/      # generated metrics and predictions
models/                       # selected model and metadata
reports/forecast/             # generated forecast and backtest outputs
reports/anomalies/            # generated flags, chart and summary
```

## Stage 1 verification

The UCI download was processed successfully. The raw table had 2,075,259 rows and 9 columns. The daily table had 1,442 dates and 4 columns, including 1,358 complete days and 84 incomplete days. The cleaned series contained 25,979 missing or invalid active-power minutes. All five preprocessing tests passed. These are data preparation results, with no model evaluation yet.

## Tests

```bash
python -m pytest
```

## Exploratory data analysis

After preparing the data, run

```bash
python scripts/run_eda.py
```

Open the PNG files in `reports/eda/` in your editor. The folder also contains `summary.json` with the values used in the analysis. These generated files are excluded from Git and can be recreated locally.

- `01_daily.png` shows daily energy, with gaps for incomplete days.
- `02_monthly.png` sums complete days in each month. The lower panel shows the fraction of calendar days with complete data, including partial boundary months.
- `03_weekday.png` compares mean daily energy by weekday.
- `04_distribution.png` shows how often daily totals fall within each range.
- `05_high_days.png` lists the ten largest daily totals. These are descriptive peaks, not confirmed faults.
- `06_trend.png` smooths daily energy using a trailing 30-calendar-day mean when at least 24 days are complete.

The analysis uses only complete daily targets. Monthly totals can therefore be lower than actual consumption when coverage is incomplete. Weekday averages can also be affected by missing days.

### Stage 2 verification

The real dataset produced six charts from 1,358 complete days. Mean daily energy was 25.98 kWh. The highest complete day was 2006-12-23 at 79.56 kWh. Saturday averaged 29.69 kWh and Thursday averaged 23.23 kWh. These are descriptive results for this household and period. All 10 tests passed in the project environment.

## Feature engineering

After preparing the daily data, run

```bash
python scripts/build_features.py
```

This writes `data/processed/features.csv` and `feature_report.json`. Each row contains the target `energy_kwh` and ten inputs. Calendar features describe the date, with Monday represented by 0 and Sunday by 6. A lag of 7 is the consumption exactly seven calendar days earlier. Rolling means use the preceding 7 or 30 calendar days, excluding the target day. A 7-day mean requires at least 5 observed days and a 30-day mean requires at least 20.

Missing dates remain in the calendar while features are calculated. Missing targets or required inputs cause a row to be excluded from the supervised table. No missing consumption values are filled. The rolling means use only observed values within their windows, which may make them less representative when data is missing.

`features_for_next_day()` creates one input row from history ending the day before the prediction. It rejects unavailable required inputs. Future multi-day forecasting will need to append each prediction to the history before building the next row. The supervised table represents one-day-ahead inputs using observed history. Later evaluation must account for that distinction when testing recursive forecasts.

### Stage 3 verification

The 1,442 calendar days yielded 1,039 usable rows with 10 features and one target. The other 403 dates lacked a target or at least one required input. The feature tests check calendar alignment, missing dates, rolling thresholds, next-day inputs and target leakage. All 18 project tests passed.

## Model training and evaluation

After building features, run

```bash
python scripts/train_models.py
```

The seasonal naive baseline predicts the value from seven days earlier. Random Forest combines predictions from many decision trees. Histogram Gradient Boosting builds trees in sequence to reduce prediction errors. Both tree models use a fixed seed of 42. Settings are fixed for this initial comparison.

Usable rows are sorted by date and split into the earliest 70% for training, the next 15% for validation and the final 15% for testing. Because some dates lack features, periods contain gaps. The model with the lowest validation MAE is selected before test scores are calculated. Each candidate is then refitted on training and validation rows for the final test comparison. The saved selected model has seen training and validation rows only.

This is a one-day-ahead evaluation. Each test row uses observations available before its date, including earlier test days when available. Seven-day recursive forecasts can accumulate errors and require their own evaluation.

- MAE is the average absolute prediction error in kWh. Lower is better.
- RMSE is in kWh and gives larger errors more weight. Lower is better.
- R² compares squared error with predicting the period mean. Higher is better and values can be negative. It is left blank for constant targets.
- MAPE is the mean absolute percentage error. It is left blank when any actual value is zero and can be unstable for values near zero.

The script writes `models/selected_model.joblib`, `models/metadata.json`, and metrics and prediction CSVs under `reports/model_evaluation/`. These generated artifacts are excluded from Git. Load only trusted Joblib files and use a compatible scikit-learn version. Retrain locally when needed.

### Stage 4 results

On the prepared UCI data, training used 727 rows from 2007-01-16 to 2009-09-01, validation used 156 rows from 2009-09-02 to 2010-04-10, and testing used 156 rows from 2010-04-13 to 2010-11-25. Random Forest was selected by validation MAE.

| Model | Validation MAE | Test MAE | Test RMSE | Test R² | Test MAPE |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 6.01 | 5.16 | 6.70 | 0.193 | 24.20% |
| Random Forest | 4.45 | 3.74 | 5.14 | 0.524 | 17.17% |
| HistGradientBoosting | 5.12 | 4.12 | 5.54 | 0.448 | 18.88% |

MAE and RMSE are in kWh. All 23 tests passed, and the saved model reproduced the recorded Random Forest test predictions. Results apply to this historical household and evaluation period.

## Seven-day forecasting

After training, run

```bash
python scripts/forecast_week.py
```

The model predicts one day at a time. Each prediction is appended to the history and becomes available to later lags and rolling averages. Negative predictions are clipped to zero. Required missing inputs cause an error rather than being silently filled.

If the dataset ends with incomplete days, the script estimates those trailing days recursively before forecasting the seven days after the dataset end. These estimates are recorded separately as a bridge. Earlier missing days remain missing. The model and metadata must be generated locally with a compatible scikit-learn version.

Outputs in `reports/forecast/` include `forecast.csv`, `forecast.png`, `forecast_report.json` and `backtest_predictions.csv`. They are excluded from Git. The chart distinguishes complete observations, estimated bridge days and forecasts.

The backtest starts weekly within the held-out test period and forecasts seven days without using actual values inside each forecast window. Origins with missing targets or required inputs are skipped. The report includes overall and per-day-ahead metrics. The small set of eligible origins may be unrepresentative.

### Stage 5 verification

All 31 tests passed. The dataset ends on 2010-11-26, with the last complete day on 2010-11-25. The script estimated the incomplete final day and forecast 2010-11-27 through 2010-12-03. The seven-day forecast averaged 29.92 kWh per day, compared with 28.39 kWh across 29 complete days in the last 30 calendar days.

The held-out recursive backtest used 7 weekly origins and skipped 25. Across 49 predictions, MAE was 4.24 kWh and RMSE was 5.57 kWh. These historical estimates do not guarantee future consumption.

## High-consumption detection

Run

```bash
python scripts/detect_anomalies.py
```

For each day, the detector uses the previous 28 calendar days and requires at least 20 complete observations. The reference is the median. The high-use threshold is the median plus `3 × 1.4826 × MAD`, where MAD is the median absolute deviation from the window median. When MAD is zero, the threshold uses three times the population standard deviation instead. A day is flagged when its actual energy exceeds the threshold.

Missing days and days with insufficient history receive separate statuses. The current day's reading and future readings never enter its threshold. The method can flag ordinary seasonal changes and can miss other unusual patterns. A flag is a prompt for review and does not confirm an equipment fault.

The generated `reports/anomalies/` folder contains all daily statuses in `anomalies.csv`, flagged days in `high_days.csv`, a chart in `anomalies.png` and counts in `summary.json`. These files are excluded from Git.

### Stage 6 verification

The UCI data produced 52 high flags, 1,286 normal days, 84 missing days and 20 days with insufficient history. All 37 tests passed.

## Streamlit dashboard

Streamlit runs the Python dashboard in your browser. From the project directory, launch it with

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Use the sidebar to switch between the overview, historical analysis, seven-day forecast, anomaly detection and model performance. Historical analysis includes a date filter. Model performance lets you switch evaluation periods and prediction models.

The dashboard reads the locally generated files. For a fresh setup, install the requirements and run these commands in order from the project directory after creating the virtual environment

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/build_features.py
.\.venv\Scripts\python.exe scripts/train_models.py
.\.venv\Scripts\python.exe scripts/forecast_week.py
.\.venv\Scripts\python.exe scripts/detect_anomalies.py
```

The app shows a setup message when a required report is missing. It does not train models automatically. Forecast dates follow the historical dataset end and are educational estimates. Press `Ctrl+C` in the terminal to stop the server.

### Stage 7 verification

All five views were rendered against the generated UCI reports using Streamlit AppTest. The automated suite also checks isolated views, model selection and missing-data guidance. All 44 tests passed.

## Limitations and next stages

The data represents one household and is historical. Complete-day filtering may exclude long gaps and bias later analysis. The source timestamps have no explicit timezone. The dashboard displays historical model results and estimates without guarantees of future consumption.

## Screenshots

Overview screenshot placeholder. Historical analysis and forecast screenshots can be added here after capturing the dashboard locally.
