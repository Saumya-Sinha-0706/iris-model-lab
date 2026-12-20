"""Serve the comparison and run the fitted classifier on dataset rows."""

from pathlib import Path

from flask import Flask, abort, render_template, request, send_from_directory

from models import train_models


app = Flask(__name__)
iris, best, model, results, splits = train_models()
winner = next(result for result in results if result["name"] == best)


@app.get("/")
def home():
    return render_template("site.html", page="home", winner=winner, results=results)


@app.get("/why")
def why():
    return render_template("site.html", page="why", winner=winner, results=results)


def predict(split, row):
    if split not in splits:
        abort(400, description="Choose Training or Held-out.")
    data, labels = splits[split]
    if row is None or not 1 <= row <= len(data):
        abort(400, description=f"Choose a row from 1 to {len(data)}.")
    measurements = data[row - 1]
    predicted = int(model.predict([measurements])[0])
    actual = int(labels[row - 1])
    return {
        "predicted": iris.target_names[predicted],
        "actual": iris.target_names[actual],
        "correct": predicted == actual,
        "measurements": dict(zip(iris.feature_names, measurements.tolist())),
    }


@app.route("/run", methods=["GET", "POST"])
def run():
    split = request.form.get("split", "Training")
    row = request.form.get("row", type=int) if request.method == "POST" else 1
    prediction = predict(split, row) if request.method == "POST" else None
    return render_template(
        "site.html", page="run", winner=winner, split=split, row=row,
        sizes={name: len(data) for name, (data, _) in splits.items()},
        prediction=prediction,
    )


@app.get("/api/predict")
def api_predict():
    return predict(request.args.get("split", "Training"), request.args.get("row", type=int))


@app.get("/report.pdf")
def report():
    folder = Path(app.root_path) / "output" / "pdf"
    return send_from_directory(folder, "iris-model-comparison.pdf")


if __name__ == "__main__":
    app.run()
