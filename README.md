# Student Performance Prediction System

A machine learning-based web application that predicts students' final academic grades using historical student data.

## Project Overview

The Student Performance Prediction System uses machine learning regression algorithms to estimate a student's final grade based on demographic, social and academic-related information.

The application provides an interactive dashboard developed using Streamlit, where users can enter student information, view predicted grades and explore model performance.

## Objectives

- Predict students' final academic grades.
- Compare machine learning regression algorithms.
- Evaluate model performance.
- Visualize important prediction features.
- Provide an interactive web interface.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Dataset

The project uses the Student Performance Mathematics dataset from the UCI Machine Learning Repository.

- Records: 395
- Original columns: 33
- Input features: 30
- Target variable: G3 (final grade)

The G1 and G2 columns are excluded to avoid target leakage.

**Dataset limitation:** The dataset represents students from Portuguese schools and may not generalize to other education systems.

## Machine Learning Algorithms

1. Linear Regression
2. Random Forest Regressor

Random Forest was selected based on its lower average MAE in five-fold cross-validation.

## Model Performance

### Five-Fold Cross-Validation

| Model | Mean MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|
| Linear Regression | 3.523 | 4.607 | -0.092 |
| Random Forest | 2.949 | 3.953 | 0.200 |

### Final Test Results

| Metric | Result |
|---|---:|
| MAE | 3.002 |
| RMSE | 3.770 |
| R² Score | 0.307 |

These results represent the model's performance on the test dataset. Predictions are estimates, not guaranteed academic outcomes.

## Project Structure

```text
Student-Performance-Prediction-System/
│
├── dataset/
│   └── student-mat.csv
│
├── models/
│   └── student_performance_model.pkl
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── prediction.py
│   └── evaluation.py
│
├── assets/
├── screenshots/
├── tests/
│   └── test_prediction.py
│
├── documentation/
│   └── project_report.md
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/swatisingh5170-cloud/Student-Performance-Prediction-System.git
```

### 2. Navigate to the Project Folder

```bash
cd Student-Performance-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

To train the machine learning models:

```bash
python train_model.py
```

To launch the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Testing

Run the automated tests using:

```bash
python -m pytest -v
```

The project includes tests for model loading and prediction output validation.

## Dashboard Features

- Project overview
- Model performance metrics
- Feature importance visualization
- Model comparison
- Five-fold cross-validation results
- Student information form
- Final grade prediction
- CSV prediction download

## Future Scope

- Use larger and more diverse datasets.
- Explore additional machine learning algorithms.
- Improve model performance.
- Add secure user registration and login.
- Extend dashboard functionality.

## Author

**Swati Singh**

B.Tech – Information Technology

Shri Ramswaroop Memorial College of Engineering and Management

GitHub: [swatisingh5170-cloud](https://github.com/swatisingh5170-cloud)

## Disclaimer

This project is developed for educational purposes. Predictions are estimates and should not be used as the sole basis for academic decisions.