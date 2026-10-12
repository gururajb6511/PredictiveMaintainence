# Predictive Maintenance for Industrial Machines

## Project Overview

This project uses machine learning to predict potential industrial
machine failures from operating conditions and sensor measurements.

The objective is to demonstrate how predictive maintenance can help
identify potentially problematic operating conditions and support
maintenance planning.

## Problem Statement

Unexpected industrial machine failures can cause downtime, repair
costs, and production interruptions.

This project develops a supervised machine learning model that
classifies machine operating records as failure or no failure.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset
from the UCI Machine Learning Repository.

Dataset size: 10,000 records.

Target variable: Machine failure.

Selected input features:
- Machine type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Approach

A Random Forest Classifier is trained using an 80/20 stratified
train-test split.

The pipeline includes:
1. Categorical feature encoding.
2. Numerical feature processing.
3. Random Forest classification.
4. Model evaluation.
5. Model serialization.

## Results

Evaluation on 2,000 held-out test records:

- Accuracy: 97.95%
- Failure precision: approximately 71%
- Failure recall: approximately 66.18%
- Failure F1-score: approximately 0.69

The dataset is imbalanced, with significantly fewer failure records
than non-failure records. Therefore, accuracy should not be used
as the only performance metric.

The model missed 23 of the 68 actual failures in the test set.
Further tuning and evaluation are needed before considering
real-world deployment.

## Dashboard Features

- Manual machine operating-condition inputs
- Machine failure predictions
- Estimated failure probability
- Sensor measurement overview
- Model evaluation visualizations

## Project Structure

PredictiveMaintenance/
├── data/
├── models/
├── results/
├── app.py
├── evaluate_model.py
├── inspect_data.py
├── train_model.py
└── README.md

## How to Run

Activate the project's virtual environment:

    source venv/bin/activate

Launch the Streamlit dashboard:

    streamlit run app.py

Open the local URL printed by Streamlit.

## Limitations

- The dashboard uses manually entered values rather than live
  industrial sensor readings.
- Predictions depend on the dataset and the trained model.
- The estimated failure probability is not guaranteed to be
  calibrated to real-world failure risk.
- This project is a demonstration and should not replace
  established industrial safety or maintenance procedures.

## Future Improvements

- Improve failure recall and evaluate precision-recall trade-offs.
- Compare Random Forest with other classification algorithms.
- Add model monitoring and additional evaluation metrics.
- Integrate a backend API using FastAPI.
- Explore deployment and real-time sensor integration.

