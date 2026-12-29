# Student Performance Prediction System

## 1. Introduction

The Student Performance Prediction System is a machine learning-based application developed to estimate students' final academic grades using selected demographic, social and academic-related information.

The system uses historical student data and machine learning algorithms to predict the expected final grade. It also provides model evaluation, performance comparison and data visualizations through an interactive web dashboard.

## 2. Objectives

- Predict students' final academic grades using machine learning.
- Compare different regression algorithms.
- Evaluate model performance using standard evaluation metrics.
- Display important features influencing model predictions.
- Develop an interactive and user-friendly dashboard using Streamlit.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data handling and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualization |
| Streamlit | Web dashboard development |
| Joblib | Saving and loading trained models |
| VS Code | Development environment |

## 4. Dataset Description

The project uses the Student Performance dataset obtained from the UCI Machine Learning Repository.

- Dataset file: `student-mat.csv`
- Total records: 395
- Total original columns: 33
- Target variable: G3 (final grade)
- Input features used: 30

The dataset contains information related to students' demographics, family background, study habits, school support and lifestyle.

The G1 and G2 columns are excluded from the input features to avoid using earlier grades when predicting the final grade.

## 5. System Architecture

The system follows these main steps:

1. Dataset Loading
2. Data Preprocessing
3. Feature Encoding and Scaling
4. Dataset Splitting
5. Model Training
6. Model Evaluation
7. Model Saving
8. Student Information Input
9. Grade Prediction
10. Dashboard Visualization

## 6. Data Preprocessing

The following preprocessing techniques are used:

- Separating input features and target variable.
- Identifying numerical and categorical columns.
- Handling missing numerical values using median imputation.
- Handling missing categorical values using most-frequent imputation.
- Applying StandardScaler to numerical features.
- Applying OneHotEncoder to categorical features.
- Splitting the dataset into training and testing sets.

The dataset is divided into 80% training data and 20% testing data.

## 7. Machine Learning Algorithms

Two regression algorithms are implemented:

### 7.1 Linear Regression

Linear Regression is used as a baseline algorithm to estimate the relationship between input features and students' final grades.

### 7.2 Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate predictions.

The model was selected because it achieved better average cross-validation MAE than Linear Regression in this project.

## 8. Model Evaluation

The models are evaluated using three performance metrics:

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted grades. Lower values indicate smaller prediction errors.

### Root Mean Squared Error (RMSE)

Measures prediction error while giving greater weight to larger errors. Lower values are better.

### R² Score

Measures how well the model explains the variation in the target variable. A higher value generally indicates better performance.

## 9. Model Training Results

Five-fold cross-validation results on the training dataset:

| Model | Mean MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|
| Linear Regression | 3.523 | 4.607 | -0.092 |
| Random Forest | 2.949 | 3.953 | 0.200 |

Random Forest achieved the lower average MAE and was selected for the final model.

### Final Test Results

| Metric | Random Forest |
|---|---:|
| MAE | 3.002 |
| RMSE | 3.770 |
| R² Score | 0.307 |

These results indicate that the model provides an estimate, but its predictive performance is limited. Predictions should not be treated as guaranteed academic outcomes.

## 10. System Modules

The project contains the following main modules:

- `data_preprocessing.py` – Loads and preprocesses the dataset.
- `model_training.py` – Trains and evaluates machine learning models.
- `prediction.py` – Loads the saved model and generates predictions.
- `evaluation.py` – Performs model evaluation and comparison.
- `train_model.py` – Runs the model training process.
- `app.py` – Runs the Streamlit dashboard.

## 11. Dashboard Features

The Streamlit dashboard provides:

- Project overview and dataset information.
- Model performance metrics.
- Top 10 feature importance visualization.
- Comparison of Linear Regression and Random Forest.
- Five-fold cross-validation results.
- Student information input form.
- Predicted final grade.
- Prediction result visualization.
- CSV download of prediction results.

## 12. Testing

Automated testing was performed using Pytest.

The following tests were executed:

1. Test whether the saved machine learning model loads successfully.
2. Test whether the predicted grade remains within the valid range of 0 to 20.

**Testing Result:** 2 tests passed successfully.

## 13. Limitations

- The dataset contains information from Portuguese schools and may not represent students in other education systems.
- The dataset contains only 395 records.
- The prediction is an estimate and may differ from the actual final grade.
- The model's performance is limited by the available dataset and selected features.
- Feature importance indicates model relationships, not proof of causation.

## 14. Future Scope

The project can be improved through:

- Using larger and more diverse student datasets.
- Collecting representative data from different education systems.
- Exploring additional machine learning algorithms.
- Improving prediction performance through feature engineering and model tuning.
- Adding secure user registration and login.
- Developing additional dashboard and reporting features.

## 15. Conclusion

The Student Performance Prediction System demonstrates how machine learning can be applied to estimate students' final academic grades using historical student information.

The project implements data preprocessing, model training, evaluation, prediction and visualization using Python and Streamlit.

Random Forest performed better than Linear Regression based on the average cross-validation MAE and was selected as the final model.

The application provides an interactive demonstration of machine learning-based student performance estimation.