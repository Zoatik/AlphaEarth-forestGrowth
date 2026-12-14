import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

MODEL_FAMILIES = ("Logistic regression", "Random forest", "Dense network")


def _predict_dense(x_train, targets, x_test, output_size, *, seed, class_weights=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    train = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    test = torch.as_tensor(x_test, dtype=torch.float32, device=device)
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

    model.eval()
    with torch.inference_mode():
        return model(test).cpu().numpy()


def predict_regressors(
    x_train, y_train, x_test, forest_parameters, *, seed, target_max=None
):
    """Fit three models and return predictions on the original target scale."""
    scaler = StandardScaler().fit(x_train)
    train_scaled = scaler.transform(x_train)
    test_scaled = scaler.transform(x_test)

    scale = target_max if target_max is not None else max(float(y_train.max()), 1.0)
    fractions = y_train / scale
    logistic = LogisticRegression(max_iter=2000, random_state=seed)
    logistic.fit(
        np.concatenate((train_scaled, train_scaled)),
        np.repeat([0, 1], len(y_train)),
        sample_weight=np.concatenate((1 - fractions, fractions)),
    )
    forest = RandomForestRegressor(**forest_parameters).fit(x_train, y_train)

    center, spread = y_train.mean(), y_train.std()
    spread = float(spread) if spread > 0 else 1.0
    dense = _predict_dense(
        train_scaled,
        ((y_train - center) / spread).astype(np.float32)[:, None],
        test_scaled,
        1,
        seed=seed,
    )
    logistic_name, forest_name, dense_name = MODEL_FAMILIES
    return {
        logistic_name: scale * logistic.predict_proba(test_scaled)[:, 1],
        forest_name: forest.predict(x_test),
        dense_name: np.clip(dense[:, 0] * spread + center, 0, target_max),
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
    dense = _predict_dense(
        train_scaled,
        target,
        test_scaled,
        len(classes),
        seed=seed,
        class_weights=len(y_train) / (len(classes) * counts),
    )
    logistic_name, forest_name, dense_name = MODEL_FAMILIES
    return {
        logistic_name: logistic.predict(test_scaled),
        forest_name: forest.predict(x_test),
        dense_name: classes[dense.argmax(axis=1)],
    }
