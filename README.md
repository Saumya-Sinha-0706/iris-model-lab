# Iris Model Lab

A small classification project using the 150 flowers in scikit-learn's Iris dataset.

[Open the live website](https://iris-model-lab.vercel.app/)

## 1. Compare the models

Use Python 3.12 or 3.13. From this folder, run:

```powershell
python -m pip install -r requirements.txt
python models.py
```

`models.py` splits the dataset, compares a decision tree, bagging, and gradient boosting using five-fold validation on the training data, then evaluates all three on the held-out data. The model with the highest mean validation accuracy is selected. In a tie, the simpler model wins.

## 2. Run the site

```powershell
python app.py
```

Open [Iris Model Lab locally](http://127.0.0.1:5000/). **Compare** shows the scores, **Why this model?** explains the choice and its limits, and **Run model** lets you choose any training or held-out row. Flask runs the prediction and sends back the result. There is also a JSON endpoint at `/api/predict?split=Held-out&row=1`.

The backend is in `app.py`. HTML lives in `templates/site.html` and CSS lives in `static/style.css`.

## 3. Read or rebuild the report

The [PDF report](output/pdf/iris-model-comparison.pdf) is also linked from the site's footer. To regenerate it after changing the experiment, run:

```powershell
python -m pip install reportlab
python make_report.py
```

## 4. Deploy

Vercel detects the Flask application from `app.py` and `requirements.txt`. With Node.js installed, deploy from this folder:

```powershell
npx vercel@latest deploy --prod
```

For a signed-out trial, use `npx vercel@latest deploy --temporary`. A temporary deployment expires unless claimed. See the [Vercel Flask guide](https://vercel.com/docs/frameworks/backend/flask).
