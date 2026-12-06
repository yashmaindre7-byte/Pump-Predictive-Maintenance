
# Centrifugal Pump Predictive Maintenance

## Project Title

Predictive Maintenance of a Centrifugal Pump:
Sensor-Based Condition Monitoring and Machine Learning.

## Objective

To analyze centrifugal pump vibration signals and
develop a machine-learning system for condition
classification.

## Reference Dataset

The project uses a public centrifugal pump vibration
dataset for software development and preliminary
fault classification.

The reference dataset is from a 1 HP pump.

The hardware prototype planned for this project is a
0.5 HP centrifugal pump.

The difference in pump rating must be considered
during hardware validation.

## Software

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

## Project Workflow

1. Inspect the TXT dataset.
2. Read three-axis vibration signals.
3. Divide signals into windows.
4. Calculate vibration features.
5. Train a Random Forest classifier.
6. Evaluate the classifier.
7. Save the trained model.
8. Predict the condition of new vibration data.

## Installation

Install the required libraries:

    python -m pip install -r requirements.txt

## Run the Project

Inspect the dataset:

    python src/01_inspect_dataset.py

Train the model:

    python src/02_train_classifier.py

Predict a new vibration file:

    python src/03_predict_file.py

## Important Limitations

The reference dataset is not measured from the
project's own 0.5 HP pump.

The model is used for preliminary software testing
and reference-dataset fault classification.

Real sensor readings from the 0.5 HP prototype
will be collected separately for hardware validation
and healthy-baseline anomaly detection.
