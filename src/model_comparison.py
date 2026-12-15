from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import polars as pl
import torch
from matplotlib.colors import LogNorm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn

MODEL_FAMILIES = ("Logistic regression", "Random forest", "Dense network")
MODEL_DIR = Path(__file__).resolve().parent / "models"
FOLD_SCORES_DIR = Path(__file__).resolve().parents[1] / "data" / "fold_scores"


@dataclass
class _FractionalLogisticRegressor:
    estimator: LogisticRegression
    scaler: StandardScaler
    scale: float

    def predict(self, features):
        return self.scale * self.estimator.predict_proba(self.scaler.transform(features))[:, 1]


@dataclass
class _DenseRegressor:
    network: nn.Sequential
    scaler: StandardScaler
    center: float
    spread: float
    target_max: float | None

    def predict(self, features):
        estimates = _predict_dense(self.network, self.scaler.transform(features))
        return np.clip(estimates[:, 0] * self.spread + self.center, 0, self.target_max)


@dataclass
class DenseClassifier:
    network: nn.Sequential
    classes_: np.ndarray

    def predict_proba(self, features):
        return _predict_dense(self.network, features, probabilities=True)

    def predict(self, features):
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


def save_model(model, path: Path | str, *, metadata: dict | None = None) -> Path:
    """Save a fitted model locally, including its preprocessing and target scaling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, (_DenseRegressor, DenseClassifier)):
        model = replace(model, network=deepcopy(model.network).cpu())
    artifact = {"model": model, "metadata": metadata} if metadata is not None else model
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        joblib.dump(artifact, temporary_path, compress=3)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_model(path: Path | str, *, device=None, with_metadata=False):
    """Load a trusted model file, optionally returning its metadata."""
    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        model, metadata = artifact["model"], artifact["metadata"]
    else:
        model, metadata = artifact, {}
    if isinstance(model, (_DenseRegressor, DenseClassifier)):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.network.to(device).eval()
    return (model, metadata) if with_metadata else model


def predict_model(model, features, *, probabilities=False) -> np.ndarray:
    """Predict with a fitted model, optionally returning class probabilities."""
    predict = model.predict_proba if probabilities else model.predict
    return predict(features)


def fold_scores(observed, predictions, test_masks, score) -> np.ndarray:
    """Return one held-out score per prediction and test fold."""
    return np.array([
        [score(observed[test], estimate[test]) for test in test_masks]
        for estimate in predictions
    ])


def fold_score_std(observed, predictions, test_masks, score) -> np.ndarray:
    """Return the sample standard deviation of the held-out scores for each prediction."""
    return fold_scores(observed, predictions, test_masks, score).std(axis=1, ddof=1)


def save_regression_fold_scores(study, observed, predictions, winners, test_masks) -> Path:
    """Save the held-out errors of the references and selected models."""
    metrics = {"MAE": mean_absolute_error, "RMSE": root_mean_squared_error}
    rows = []
    estimates = list(predictions.values())
    for metric, score in metrics.items():
        errors = fold_scores(observed, estimates, test_masks, score)
        for name, values in zip(predictions, errors):
            family = winners.get(name, "Reference")
            rows.extend(
                (name, family, metric, fold, error)
                for fold, error in enumerate(values, start=1)
            )
    path = FOLD_SCORES_DIR / f"{study}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["input", "model", "metric", "fold", "error"], orient="row").write_csv(path)
    return path


def plot_fold_boxplots(ax, scores, labels, colors, *, width=None):
    """Draw horizontal box plots with the individual fold scores."""
    edge = "#263643"
    artists = ax.boxplot(
        scores.T,
        orientation="horizontal",
        widths=width,
        whis=(0, 100),
        patch_artist=True,
        manage_ticks=False,
        medianprops={"color": edge, "linewidth": 1.5},
    )
    for box, color in zip(artists["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.7)
    for position, values in enumerate(scores, start=1):
        ax.scatter(
            values,
            np.full(len(values), position),
            s=16,
            facecolors="white",
            edgecolors=edge,
            linewidths=0.7,
            zorder=3,
        )
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set_ylim(0.5, len(labels) + 0.5)


def plot_observed_vs_predicted(fig, axes, observed, predictions, winners, target, *, limit_step=1):
    """Draw prediction hexagons with a shared log count scale for the figure."""
    panels = np.asarray(axes).ravel()
    maximum = max(observed.max(), *(estimate.max() for estimate in predictions.values()))
    limit = limit_step * np.ceil(maximum / limit_step)
    hexagons = []
    for ax, (name, estimate) in zip(panels, predictions.items()):
        hexagons.append(
            ax.hexbin(
                observed, estimate, gridsize=24, extent=(0, limit, 0, limit),
                mincnt=1, cmap="Blues",
            )
        )
        ax.plot([0, limit], [0, limit], "--", color="#576779", linewidth=1)
        ax.set(
            title=f"{name}\n{winners[name]}",
            xlim=(0, limit), ylim=(0, limit), aspect="equal",
        )
        ax.text(
            0.05, 0.94, f"$R^2$ = {r2_score(observed, estimate):.2f}",
            transform=ax.transAxes, va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    for ax in panels[len(hexagons):]:
        ax.set_visible(False)

    max_count = max(collection.get_array().max() for collection in hexagons)
    norm = LogNorm(vmin=1, vmax=max(2, max_count))
    for collection in hexagons:
        collection.set_norm(norm)
    fig.colorbar(hexagons[0], ax=list(panels), label="Observations per hexagon")
    fig.supxlabel(f"Observed {target}")
    fig.supylabel(f"Predicted {target}")


def _fit_dense(x_train, targets, output_size, *, seed, class_weights=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    train = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    target = torch.as_tensor(targets, device=device)
    if class_weights is None:
        loss = nn.HuberLoss()
    else:
        weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        loss = nn.CrossEntropyLoss(weight=weights)

    model = nn.Sequential(
        nn.Linear(train.shape[1], 32),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(32, output_size),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)

    for _ in range(65):
        order = torch.randperm(len(train), device=device)
        for batch in order.split(128):
            optimizer.zero_grad()
            loss(model(train[batch]), target[batch]).backward()
            optimizer.step()

    return model.eval()


def _predict_dense(model, features, *, probabilities=False):
    device = next(model.parameters()).device
    test = torch.as_tensor(features, dtype=torch.float32, device=device)
    with torch.inference_mode():
        output = model(test)
        if probabilities:
            output = output.softmax(dim=1)
        return output.cpu().numpy()


def fit_regressor(
    family: str, x_train, y_train, forest_parameters, *, seed, target_max=None
):
    """Fit a single model family using the settings of the comparison notebooks."""
    logistic_name, forest_name, dense_name = MODEL_FAMILIES
    if family == forest_name:
        return RandomForestRegressor(**forest_parameters).fit(x_train, y_train)
    if family not in (logistic_name, dense_name):
        raise ValueError(f"Unknown model family: {family}")

    scaler = StandardScaler().fit(x_train)
    train_scaled = scaler.transform(x_train)
    if family == logistic_name:
        scale = target_max if target_max is not None else max(float(y_train.max()), 1.0)
        fractions = y_train / scale
        estimator = LogisticRegression(max_iter=2000, random_state=seed).fit(
            np.concatenate((train_scaled, train_scaled)),
            np.repeat([0, 1], len(y_train)),
            sample_weight=np.concatenate((1 - fractions, fractions)),
        )
        return _FractionalLogisticRegressor(estimator, scaler, scale)

    center, spread = y_train.mean(), y_train.std()
    spread = float(spread) if spread > 0 else 1.0
    network = _fit_dense(
        train_scaled,
        ((y_train - center) / spread).astype(np.float32)[:, None],
        1,
        seed=seed,
    )
    return _DenseRegressor(network, scaler, center, spread, target_max)


def predict_regressors(
    x_train, y_train, x_test, forest_parameters, *, seed, target_max=None
):
    """Fit three models and return predictions on the original target scale."""
    return {
        family: predict_model(
            fit_regressor(family, x_train, y_train, forest_parameters, seed=seed, target_max=target_max),
            x_test,
        )
        for family in MODEL_FAMILIES
    }


def predict_classifiers(x_train, y_train, x_test, forest_parameters, *, seed):
    """Fit class-balanced models and return class labels."""
    scaler = StandardScaler().fit(x_train)
    train_scaled = scaler.transform(x_train)
    test_scaled = scaler.transform(x_test)
    classes, target, counts = np.unique(
        y_train, return_inverse=True, return_counts=True
    )

    logistic = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    ).fit(train_scaled, y_train)
    forest = RandomForestClassifier(
        class_weight="balanced",
        **forest_parameters,
    ).fit(x_train, y_train)
    network = _fit_dense(
        train_scaled,
        target,
        len(classes),
        seed=seed,
        class_weights=len(y_train) / (len(classes) * counts),
    )
    logistic_name, forest_name, dense_name = MODEL_FAMILIES
    return {
        logistic_name: logistic.predict(test_scaled),
        forest_name: forest.predict(x_test),
        dense_name: classes[_predict_dense(network, test_scaled).argmax(axis=1)],
    }
