from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

MODEL_FAMILIES = ("Logistic regression", "Random forest", "Dense network")
MODEL_DIR = Path(__file__).resolve().parent / "models"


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
