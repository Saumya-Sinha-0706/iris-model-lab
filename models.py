"""Train and compare three Iris classifiers on the same splits."""

from sklearn.datasets import load_iris
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier


DESCRIPTIONS = {
    "Decision tree": "One tree learns a series of yes-or-no rules about the flower measurements.",
    "Bagging": "Twenty trees learn from different random samples and average their predictions.",
    "Gradient boosting": "Thirty rounds of small trees improve the predictions made by earlier rounds.",
}


def train_models():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    models = {
        "Decision tree": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=20,
            random_state=42,
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=30, max_depth=2, random_state=42
        ),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {
        name: cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")
        for name, model in models.items()
    }
    # Dictionary order breaks exact ties in favor of the simpler model.
    best = max(scores, key=lambda name: round(scores[name].mean(), 12))
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append({
            "name": name,
            "description": DESCRIPTIONS[name],
            "validation": scores[name].mean(),
            "holdout": model.score(X_test, y_test),
        })
    return iris, best, models[best], results, {
        "Training": (X_train, y_train),
        "Held-out": (X_test, y_test),
    }


if __name__ == "__main__":
    _, best, _, results, _ = train_models()
    for result in results:
        print(f"{result['name']:20} CV {result['validation']:.2%} | Holdout {result['holdout']:.2%}")
    print(f"Selected by cross-validation: {best}")
