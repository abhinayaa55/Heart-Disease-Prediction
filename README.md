# Week 4 – Heart Disease Prediction

A beginner-friendly machine learning capstone project based on the **UCI Heart Disease (Cleveland) dataset**.

## Project objectives
- Clean missing values and prepare the data.
- Apply feature scaling.
- Train Logistic Regression and Decision Tree classifiers.
- Compare models using accuracy, precision, and recall.
- Use cross-validation and GridSearchCV to tune an SVM classifier.
- Visualize the confusion matrix and ROC curve.
- Save the best model with Joblib, reload it, and predict on a sample row.

## Dataset
The script downloads the processed Cleveland dataset from the UCI Machine Learning Repository on its first run and saves it as `data/heart.csv`. The dataset has 303 patient records and 13 input attributes. The original target (`num`) is converted to a binary label: `0` = no heart disease; `1` = heart disease present (`num` greater than 0).

Source: https://archive.ics.uci.edu/dataset/45/heart+disease

## Folder structure
```text
Week4-Heart-Disease-Prediction/
├── src/
│   ├── heart_disease_prediction.py
│   └── README.md
├── data/
│   └── README.md
├── models/
│   └── README.md
├── outputs/
│   └── README.md
├── README.md
├── requirements.txt
└── .gitignore
```

After running the program, `data/heart.csv`, the trained model, and result charts will be created automatically.

## Setup (Windows / VS Code)
Open this project folder in VS Code. In the terminal, run:

```powershell
python -m pip install -r requirements.txt
python src/heart_disease_prediction.py
```

The first run needs an internet connection to download the dataset. Later runs use the saved local CSV.

## Generated outputs
- `outputs/model_comparison.png` – model accuracy comparison.
- `outputs/confusion_matrix.png` – confusion matrix for the selected model.
- `outputs/roc_curve.png` – ROC curve.
- `models/best_heart_disease_model.joblib` – saved preprocessing + model pipeline.

## Important note
This is an educational machine learning project, **not a medical device**. Its predictions must not be used for diagnosis or treatment decisions.
