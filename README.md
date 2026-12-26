# Survival Time Prediction ML

This project uses machine learning to predict survival time from data that is incomplete in three ways:

- **Censored data:** for some records, we only know that the person survived *at least* until a certain time.
- **Missing values:** some features are empty.
- **Unlabeled data:** some records have no survival time at all.

## Tasks

| Task | Goal | Models compared |
|------|------|-----------------|
| 1 | Build a simple baseline | Linear Regression |
| 2 | Try nonlinear models | Linear, Polynomial (degree 1 to 4), k-Nearest Neighbours |
| 3 | Handle missing values | Imputation (mean, median, kNN, iterative) with Linear, Polynomial and kNN models; HistGradientBoosting; CatBoost; CatBoost AFT |
| 4 | Use the unlabeled data too | Semi-supervised models with iterative imputation, Isomap and PCA; linear model trained directly on cMSE |

**Data used in each task**
- **Tasks 1 and 2:** only uncensored records, and only features with no missing values.
- **Task 3:** all records with a survival time, including censored ones.
- **Task 4:** the same records as Task 3, plus the unlabeled records to fit the imputation and feature steps.

Tasks 2, 3 and 4 automatically pick the model with the lowest error. In Task 4, only the semi-supervised models can be picked.

## Error metric

Models are compared with the **censored Mean Squared Error (cMSE)**, using 5-fold cross-validation:

- **Uncensored records:** normal squared error.
- **Censored records:** an error is counted only if the prediction is lower than the known time.

Lower is better.

## Data

To run the code, arrange the CSV files like this:

```
project-folder/
├── main.py
├── README.md
└── data/
    ├── task1/
    │   ├── train.csv
    │   ├── test.csv
    │   └── sample.csv
    ├── task2/
    ├── task3/
    └── task4/
```

Every task folder needs the same three files. File names only need to start with `train`, `test` and `sample`, so `sample_submission.csv` also works.

**Main columns in the training file**
- `id`: record number
- `SurvivalTime`: the value to predict (empty for unlabeled records)
- `Censored`: 1 = censored, 0 = not censored
- all other columns are used as features

## How to run

1. Install the libraries (scikit-learn 1.3 or newer is needed):

```
pip install numpy pandas scikit-learn catboost matplotlib seaborn missingno
```

CatBoost is optional. If it is not installed, Task 3 skips the CatBoost models. The last three libraries are only needed for plots.

2. Open a terminal in the project folder and choose a task from 1 to 4:

```
python main.py --task 1
```

3. To also show plots, add `--eda`:

```
python main.py --task 1 --eda
```

## Output

Each run prints a table of model errors and saves the predictions as `task1.csv`, `task2.csv`, `task3.csv` or `task4.csv`.
Negative predictions are changed to 0, because survival time cannot be negative.

The random seed is fixed at 2026 so that results can be reproduced.
