import argparse
import glob
import random
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.manifold import Isomap
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
TARGET, CENSOR = "SurvivalTime", "Censored"
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
pd.set_option("display.width", 120)

def load_data(task):
    find = lambda name: sorted(glob.glob(f"data/task{task}/{name}*.csv"))[0]
    return [pd.read_csv(find(name)) for name in ("train", "test", "sample")]

def error_metric(y, y_hat, c):
    err = y - y_hat
    err = (1 - c) * err ** 2 + c * np.maximum(0, err) ** 2
    return np.sum(err) / err.shape[0]

def write_submission(sample, predictions, task):
    # non-negative times
    sample[sample.columns[1]] = np.clip(predictions, 0, None)  
    sample.to_csv(f"task{task}.csv", index=False)
    print(f"Saved task{task}.csv with {len(sample)} rows")

def linear(*steps):
    return make_pipeline(*steps, StandardScaler(), LinearRegression())

def labeled(train):
    data = train[train[TARGET].notna()]
    feats = [f for f in train.columns if f not in ("id", TARGET, CENSOR)]
    return data[feats], data[TARGET], data[CENSOR], feats

def uncensored(train):
    # Complete uncensored data
    X, y, c, feats = labeled(train)
    X, y, c = X[c == 0], y[c == 0], c[c == 0]
    feats = [f for f in feats if X[f].notna().all()]
    return X[feats], y, c, feats

def compare(models, X, y, c, show_plots):
    # CV cMSE table
    preds, rows, y, c = {}, [], np.asarray(y), np.asarray(c)
    for name, model in models.items():
        preds[name] = y_hat = cross_val_predict(model, X, y, cv=CV)
        folds = [error_metric(y[i], y_hat[i], c[i]) for _, i in CV.split(X)]
        rows.append({"model": name, "cMSE": error_metric(y, y_hat, c),
                     "fold_mean": np.mean(folds), "fold_std": np.std(folds),
                     "fold_min": np.min(folds), "fold_max": np.max(folds)})
    print(table := pd.DataFrame(rows).set_index("model").round(3))
    if show_plots:  
        import matplotlib.pyplot as plt
        plt.figure(figsize=(4 * len(preds), 4))
        for k, (name, y_hat) in enumerate(preds.items()):
            plt.subplot(1, len(preds), k + 1, title=name, xlabel="y", ylabel="y hat")
            plt.scatter(y, y_hat, s=10)
            plt.plot([0, 15], [0, 15], "r--")
        plt.show()
    return table["cMSE"].idxmin(), table

# Task 1
def task1(show_plots=False):
    train, test, sample = load_data(1)
    print("Labeled / unlabeled:", train[TARGET].notna().sum(), "/",
          train[TARGET].isna().sum(), "| Uncensored / censored:", (train[CENSOR] == 0)
          .sum(), "/", (train[CENSOR] == 1).sum(), "| Complete uncensored:",
          (train.dropna()[CENSOR] == 0).sum())
    X, y, c, feats = uncensored(train)
    print("Records kept:", len(X), "| Features kept:", feats)
    if show_plots:
        import matplotlib.pyplot as plt
        import missingno as msno
        import seaborn as sns
        for plot in (msno.bar, msno.matrix, msno.heatmap, msno.dendrogram):
            plot(train.drop(columns="id"))
        sns.pairplot(pd.concat([X, y], axis=1))
        plt.show()
    model = linear()
    compare({"Linear baseline": model}, X, y, c, show_plots)
    write_submission(sample, model.fit(X, y).predict(test[feats]), 1)

# Task 2
def task2(show_plots=False):
    train, test, sample = load_data(2)
    X, y, c, feats = uncensored(train)
    grid = lambda pipe, params: GridSearchCV( 
        pipe, params, cv=CV, scoring="neg_mean_squared_error")
    models = {
        "Linear baseline": linear(),
        "Polynomial": grid(linear(PolynomialFeatures()),
                           {"polynomialfeatures__degree": [1, 2, 3, 4]}),
        "kNN": grid(make_pipeline(StandardScaler(), KNeighborsRegressor()),
                    {"kneighborsregressor__n_neighbors": range(5, 41, 5)})}
    best, _ = compare(models, X, y, c, show_plots)
    model = models[best].fit(X, y)
    print("Selected:", best, getattr(model, "best_params_", ""))
    write_submission(sample, model.predict(test[feats]), 2)

# Task 3
class CatBoost(RegressorMixin, BaseEstimator):
    # CatBoost wrapper
    def __init__(self, aft=False, censored=None):
        self.aft, self.censored = aft, censored
    def fit(self, X, y):
        from catboost import CatBoostRegressor
        y, aft = np.asarray(y), self.aft
        loss = {"loss_function": "SurvivalAft:dist=Normal"} if aft else {}
        if aft:
            c = self.censored.loc[X.index].to_numpy()
            y = np.column_stack([y, np.where(c == 1, -1, y)])  # censored bounds
        self.model_ = CatBoostRegressor(random_seed=SEED, verbose=0, **loss)
        self.model_.fit(X, y)
        return self
    def predict(self, X):
        kind = "Exponent" if self.aft else "RawFormulaVal"
        return self.model_.predict(X, prediction_type=kind)

def task3(show_plots=False):
    train, test, sample = load_data(3)
    X, y, c, feats = labeled(train)
    compare({"Task 1 baseline": linear()}, X[uncensored(train)[3]], y, c, False)
    # 3.1 Imputers
    imputers = {"mean": SimpleImputer(), "median": SimpleImputer(strategy="median"),
                "kNN": KNNImputer(), "iterative": IterativeImputer(random_state=SEED)}
    models = {f"Linear + {k}": linear(imp) for k, imp in imputers.items()}
    best_imp = compare(models, X, y, c, show_plots)[0].split(" + ")[1]
    imp = imputers[best_imp]
    models[f"Poly(2) + {best_imp}"] = linear(clone(imp), PolynomialFeatures(2))
    models[f"kNN(20) + {best_imp}"] = make_pipeline(
        clone(imp), StandardScaler(), KNeighborsRegressor(20))
    # 3.2 NaN-native models
    trees = {"HistGB": HistGradientBoostingRegressor(
        max_depth=2, learning_rate=0.05, max_iter=100, random_state=SEED)}
    try:
        import catboost  # noqa: F401
        trees["CatBoost"] = CatBoost()
        trees["CatBoost AFT"] = CatBoost(aft=True, censored=c)
    except ImportError:
        print("catboost is not installed: CatBoost models skipped")
    best_tree, _ = compare(trees, X, y, c, show_plots)
    # 3.3 Combined
    models.update(trees)
    models[f"{best_tree} + {best_imp}"] = make_pipeline(
        clone(imp).set_output(transform="pandas"), clone(trees[best_tree]))
    print("Selected:", best := compare(models, X, y, c, show_plots)[0])
    write_submission(sample, models[best].fit(X, y).predict(test[feats]), 3)

# Task 4
class FrozenTransformer(BaseEstimator):
    def __init__(self, fitted_transformer):
        self.fitted_transformer = fitted_transformer
    def __getattr__(self, name):
        return getattr(self.fitted_transformer, name)
    def __sklearn_clone__(self):
        return self
    def fit(self, X, y=None):
        return self
    def transform(self, X, y=None):
        return self.fitted_transformer.transform(X)
    def fit_transform(self, X, y=None):
        return self.fitted_transformer.transform(X)

class MissingDataPCA(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=2, output="completed", completion_shrinkage=0.1,
                 score_ridge=0.01, max_iter=5000, tol=1e-5):
        self.n_components, self.output, self.tol = n_components, output, tol
        self.completion_shrinkage, self.score_ridge = completion_shrinkage, score_ridge
        self.max_iter = max_iter
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_, self.scale_ = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Z = (X - self.mean_) / self.scale_
        missing, k = np.isnan(Z), self.n_components
        filled = np.where(missing, 0.0, Z)
        for _ in range(self.max_iter if missing.any() else 0):
            center = filled.mean(axis=0)
            U, s, Vt = np.linalg.svd(filled - center, full_matrices=False)
            s = np.maximum(s[:k] - self.completion_shrinkage * np.sqrt(len(X)), 0)
            previous = filled[missing].copy()
            filled[missing] = ((U[:, :k] * s) @ Vt[:k] + center)[missing]
            change = np.linalg.norm(filled[missing] - previous)
            if change <= self.tol * max(np.linalg.norm(previous), 1):
                break
        self.pca_ = PCA(n_components=k, svd_solver="full",
                        random_state=SEED).fit(filled)
        return self
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        k, Z = self.n_components, (X - self.mean_) / self.scale_
        scores = np.zeros((len(X), k))
        # observed features
        for i, row in enumerate(Z):  
            obs = ~np.isnan(row)
            if obs.any():
                A = self.pca_.components_[:, obs].T
                b = row[obs] - self.pca_.mean_[obs]
                M = A.T @ A + self.score_ridge * np.eye(k)
                scores[i] = np.linalg.solve(M, A.T @ b)
        if self.output == "scores":
            return scores
        rec = self.pca_.inverse_transform(scores) * self.scale_ + self.mean_
        return np.where(np.isnan(X), rec, X)  

class SemiSupervised(RegressorMixin, BaseEstimator):
    # Unlabeled-fitted transforms
    def __init__(self, X_unlabeled=None, steps=(), regressor=None, censored=None):
        self.X_unlabeled, self.steps = X_unlabeled, steps
        self.regressor, self.censored = regressor, censored
    def fit(self, X, y):
        X_semi, frozen = np.vstack([np.asarray(X, float), self.X_unlabeled]), []
        for step in self.steps:
            fitted = clone(step).fit(X_semi)
            X_semi = fitted.transform(X_semi)
            frozen.append(FrozenTransformer(fitted))
        self.pipe_ = make_pipeline(*frozen, clone(self.regressor))
        extra = {} if self.censored is None else {  # censoring flags
            self.pipe_.steps[-1][0] + "__c": self.censored.loc[X.index].to_numpy()}
        self.pipe_.fit(np.asarray(X, float), y, **extra)
        return self
    def predict(self, X):
        return self.pipe_.predict(np.asarray(X, float))

class CMSELinear(RegressorMixin, BaseEstimator):
    # Gradient descent cMSE
    def __init__(self, lr=0.05, n_iter=5000):
        self.lr, self.n_iter = lr, n_iter
    def fit(self, X, y, c):
        y = np.asarray(y)
        self.w_, self.b_ = np.zeros(X.shape[1]), y.mean()
        for _ in range(self.n_iter):
            r = y - (X @ self.w_ + self.b_)  # residuals
            g = -2 * r * ((1 - c) + c * (r > 0)) / len(y)  
            self.w_ -= self.lr * (X.T @ g)
            self.b_ -= self.lr * g.sum()
        return self
    def predict(self, X):
        return X @ self.w_ + self.b_

def task4(show_plots=False):
    train, test, sample = load_data(4)
    X, y, c, feats = labeled(train)
    X_unl = train.loc[train[TARGET].isna(), feats].to_numpy(float)
    imp = lambda: IterativeImputer(random_state=SEED)
    semi = lambda steps, reg=LinearRegression(), cens=None: SemiSupervised(
        X_unl, steps, reg, cens)
    scorer = lambda est, Xv, yv: -error_metric(  # cMSE scorer
        np.asarray(yv), est.predict(Xv), c.loc[Xv.index].to_numpy())
    tune = lambda make, ks: GridSearchCV(semi(make(ks[0])), {"steps": [
        make(k) for k in ks]}, cv=CV, scoring=scorer)
    models = {
        "Ref: Task 3.1 iterative + LR": linear(imp()),
        "Semi: iterative + LR": semi((imp(), StandardScaler())),
        "Semi: Isomap + LR": tune(lambda k: (
            imp(), StandardScaler(), Isomap(n_components=k)), [1, 2, 3, 5]),
        "Semi: PCA completed + LR": tune(lambda k: (
            MissingDataPCA(k), StandardScaler()), [1, 2, 3, 4, 5]),
        "Semi: PCA scores + LR": tune(lambda k: (
            MissingDataPCA(k, "scores"), StandardScaler()), [1, 2, 3, 4, 5]),
        "Semi: iterative + GD on cMSE": semi(
            (imp(), StandardScaler()), CMSELinear(), c)}
    compare({"Ref: Task 1 baseline": linear()}, X[uncensored(train)[3]], y, c, False)
    _, table = compare(models, X, y, c, show_plots)
    best = table.loc[table.index.str.startswith("Semi"), "cMSE"].idxmin()
    print("Selected:", best)
    write_submission(sample, models[best].fit(X, y).predict(test[feats]), 4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--eda", action="store_true", help="show plots")
    args = parser.parse_args()
    {1: task1, 2: task2, 3: task3, 4: task4}[args.task](show_plots=args.eda)

if __name__ == "__main__":
    main()