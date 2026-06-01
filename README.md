# Project 2 - Data Classification Using AI

A professional beginner-friendly machine learning classification project built with Python and Scikit-learn for internship portfolio presentation.

## Project Overview

This project demonstrates a complete AI classification workflow using the Iris dataset:

- Data loading from local CSV
- Data preprocessing and validation
- Exploratory data analysis with visualizations
- Train/test split
- Training multiple classification models
- Model evaluation with standard classification metrics
- Predicting unseen sample rows

The code is modular and scalable so new datasets or models can be added easily.

## Technologies Used

- Python 3.x
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Folder Structure

```text
Project 2 - Data Classification Using AI/
├── dataset/
│   └── iris.csv
├── models/
│   └── best_model.joblib                 # generated after run
├── outputs/
│   ├── charts_dashboard.html             # generated after run
│   ├── class_distribution.png            # generated after run
│   ├── feature_scatter.png               # generated after run
│   ├── confusion_matrix_<model>.png      # generated after run
│   └── reports/
│       └── classification_report.txt     # generated after run
├── main.py
├── preprocessing.py
├── model_training.py
├── visualization.py
├── requirements.txt
└── README.md
```

## How to Run the Project

1. Open terminal in the project folder.
2. (Optional but recommended) Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the project:

```bash
python3 main.py
```

The program may automatically open a browser dashboard showing the generated charts after the run finishes.

## What the Program Outputs

- Accuracy score and accuracy percentage for each trained model
- Best model details
- Confusion matrix and classification report
- Sample prediction results in tabular format
- Saved chart images in `outputs/`
- Saved best-model classification report in `outputs/reports/classification_report.txt`
- Saved trained model artifact in `models/best_model.joblib` (includes model + metadata)

## Models Implemented

The project trains and compares:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The model with highest test accuracy is selected as the best model.

## Module Responsibilities

- `preprocessing.py`
  - Load dataset
  - Validate data
  - Clean missing values
  - Encode target labels (when needed)
  - Split train/test data

- `model_training.py`
  - Define candidate models
  - Train models
  - Evaluate with accuracy, confusion matrix, classification report
  - Select best model
  - Predict sample inputs

- `visualization.py`
  - Generate class distribution chart
  - Generate feature scatter chart
  - Generate confusion matrix heatmap

- `main.py`
  - Orchestrate end-to-end workflow
  - Print clean professional output
  - Handle exceptions gracefully

## Professional Practices Included

- Readable variable names
- Modular architecture
- Reusable functions
- Structured exception handling
- Clear comments and docstrings
- Reproducible train/test split with random seed

## Future Improvements

- Add cross-validation for robust model comparison
- Add hyperparameter tuning with `GridSearchCV`
- Add support for custom datasets via command-line arguments
- Build a simple web UI (Flask/Streamlit) for interactive predictions

## Portfolio Value

This project reflects real internship-level AI engineering fundamentals:

- End-to-end ML pipeline understanding
- Practical use of core Python data science libraries
- Clean and maintainable code organization
- Clear communication of model performance
