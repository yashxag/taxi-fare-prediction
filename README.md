# Taxi Fare Prediction

A machine learning and deep learning project for predicting taxi trip costs from journey duration, distance, passenger count, tips, additional fees and surge pricing. Built for the MachineHack Data Science Student Championship 2023, the project combines data cleaning, regression model evaluation and ensemble learning to generate total-fare predictions.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Neural%20Network-FF6F00?logo=tensorflow&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-blue)

[View notebook](Untitled-Copy4%20%28.16256%29-Copy2.ipynb) · [MachineHack competition](https://machinehack.com/hackathons/data_science_student_championship_2023/) · [License](LICENSE)

## Project overview

The notebook trains models to estimate the **base fare** and reconstructs the final competition target:

`total_fare = predicted_base_fare + tip + miscellaneous_fees`

It compares four conventional regressors and a dense neural network, then averages the predictions of random forest, XGBRF and the neural network.

## Dataset

The CSV files are included under [data/](data/).

| Dataset | Records |
| --- | ---: |
| Original training data | 209,673 |
| Training data after filtering | 205,167 |
| Competition test data | 89,861 |

| Column | Description |
| --- | --- |
| trip_duration | Journey time in seconds |
| distance_traveled | Distance in kilometers |
| num_of_passengers | Passenger count |
| fare | Base fare, the model's training target |
| tip | Driver tip |
| miscellaneous_fees | Additional trip charges |
| total_fare | Final competition prediction target |
| surge_applied | Binary surge indicator |

Monetary values are described as INR in the notebook. The dataset's terms of use should be checked before redistribution.

## Machine learning pipeline

```mermaid
flowchart TD
    A[Trip CSV data] --> B[EDA and outlier analysis]
    B --> C[Train filtering and test anomaly replacement]
    C --> D[Distance and speed features for KNN imputation]
    D --> E[Six model features and standardization]
    E --> F[Random forest]
    E --> G[XGBRF]
    E --> H[Dense neural network]
    F --> I[Equal-weight average: base fare]
    G --> I
    H --> I
    I --> J[Add tips and miscellaneous fees]
    J --> K[submission.csv: total fare]
```

- **Exploratory analysis:** Box plots, histograms, scatter plots, correlations and feature importance.
- **Cleaning:** Remove selected extreme training records using distribution-based thresholds, trip-duration and speed rules. Replace selected test anomalies with missing values.
- **Imputation:** Use a training-fitted KNNImputer with 10 neighbors to fill missing test features. Derived distance in meters and speed assist imputation and cleaning, but are excluded from the final predictors.
- **Model inputs:** Duration, distance, passenger count, tip, miscellaneous fees and the existing binary surge indicator. No one-hot encoding is applied.
- **Training:** An 80/20 split with random state 1, StandardScaler fitted on the training partition and GridSearchCV for conventional models.
- **Final prediction:** Equal-weight averaging of three models followed by fee addition and CSV export.

## Exploratory data analysis

### Fare versus distance and duration

![Fare versus distance](images/farevsdistance.png)

![Fare versus duration](images/farevsduration.png)

### Feature importance

| Random forest | XGBRF |
| --- | --- |
| ![Random forest feature importance](images/rf_feature_importance.png) | ![XGBRF feature importance](images/xgbrf_feature_importance.png) |

## Model evaluation

Saved notebook outputs, rounded to four decimal places. All holdout metrics below refer to **base fare**, not the reconstructed total fare.

| Model | Best mean CV R² | Holdout R² | Holdout RMSLE |
| --- | ---: | ---: | ---: |
| Linear regression | 0.8689 | 0.8878 | 0.1303 |
| Decision tree | 0.8927 | 0.9099 | 0.0954 |
| Random forest | 0.9070 | 0.9226 | 0.0867 |
| XGBRF (XGBoost random forest) | **0.9091** | 0.9257 | 0.0865 |
| Dense neural network | — | 0.9230 | 0.0973 |
| **Three-model averaging ensemble** | — | **0.9304** | **0.0841** |

R² is a regression score, not classification accuracy. Lower RMSLE is better. The ensemble achieved the strongest recorded holdout results. XGBRF is the random forest variant of XGBoost, not the standard boosted-tree XGBRegressor.

The previous README reported a competition score of **0.16256**; it has not been independently verified and should not be confused with the local base-fare RMSLE.

![Original model comparison plot](images/modelcomparison.png)

The plot is a historical notebook artifact; the table above is the authoritative description of the saved metrics. In particular, the ANN has no separate cross-validation score.

## Neural network architecture

| Layer | Units | Activation |
| --- | ---: | --- |
| Input features | 6 | — |
| Dense 1 | 100 | ReLU |
| Dense 2 | 80 | ReLU |
| Dense 3 | 50 | ReLU |
| Dense 4 | 40 | ReLU |
| Dense 5 | 20 | ReLU |
| Dense 6 | 10 | ReLU |
| Output | 1 | Linear |

Training uses Adam, mean squared error loss, batch size 64, up to 100 epochs and early stopping with patience 5 and restored best weights. The ANN uses the holdout partition for early stopping, so its reported holdout score is not an independent final test.

## Technology stack

| Area | Tools |
| --- | --- |
| Language and environment | Python (original notebook: 3.10.9), Jupyter |
| Data analysis | pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | TensorFlow, Keras |

## Getting started

```bash
git clone https://github.com/yashxag/taxi_fare_prediction.git
cd taxi_fare_prediction
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows), then install the imported dependencies:

```bash
python -m pip install notebook pandas numpy matplotlib seaborn plotly scikit-learn xgboost tensorflow
jupyter notebook
```

Open `Untitled-Copy4 (.16256)-Copy2.ipynb`. The original notebook expects CSV files in its working directory; either copy the three CSV files from `data/` to a separate working directory alongside the notebook, or adjust the three read paths to use `data/train.csv`, `data/test.csv` and `data/submission.csv`.

Run cells in order. The final cell writes `submission.csv` with 89,861 predicted total fares when using the included dataset. Use a separate output location to avoid overwriting existing data. Dependency installation is a guide rather than a tested, pinned environment; full training and KNN imputation can be computationally expensive.

## Repository structure

```text
taxi_fare_prediction/
├── Untitled-Copy4 (.16256)-Copy2.ipynb
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── submission.csv
├── images/
│   ├── farevsdistance.png
│   ├── farevsduration.png
│   ├── modelcomparison.png
│   ├── rf_feature_importance.png
│   └── xgbrf_feature_importance.png
├── LICENSE
└── README.md
```

## Limitations and improvements

- Evaluate reconstructed total fare with the competition metric, not only base fare on a filtered holdout. Assess performance on unusual trips as well as typical journeys.
- Outlier thresholds and filtering are established before the holdout split, including target-fare filtering. Fit preprocessing on training folds and evaluate on a representative untouched test partition.
- The ANN reuses the holdout set for early stopping; reserve a separate final evaluation split.
- Tips and fees are known in the competition dataset but may not be available when estimating a ride before it happens. This is not a pre-trip production fare estimator.
- Scaling occurs before cross-validation; move it inside a pipeline. The random forest and XGBRF grids each contain only one parameter combination, so they are not broad hyperparameter searches.
- Use nonnegative prediction constraints consistently, pin dependency versions, set random seeds and add tests. Some zero-fare and zero-passenger rows remain after training filtering.
- KNN imputation on a large dataset can be expensive and distance calculations are sensitive to feature scales. Benchmark alternatives.
- Separate reusable preprocessing, training and inference scripts and export the trained models for deployment.

The notebook source and saved outputs were reviewed for documentation. Models were not retrained and no application code or datasets were modified.

## License

The project software is licensed under the [MIT License](LICENSE). Third-party competition data may be subject to separate terms.
