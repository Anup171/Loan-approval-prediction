# Loan Approval & Customer Risk Prediction

A machine learning project for predicting loan approval decisions using customer financial and demographic data. This project implements multiple classification algorithms and compares their performance to identify the best model for loan approval prediction.

##  Project Overview

This project predicts whether a loan application will be **APPROVED** or **DENIED** based on various customer attributes including income, credit score, assets, and demographic information. The model helps financial institutions make data-driven lending decisions.

##  Key Results

The **Gradient Boosting Classifier** achieved the best performance:
- **Accuracy**: 98.36%
- **Precision**: 98.50%
- **Recall**: 98.87%
- **F1-Score**: 98.68%
- **ROC-AUC**: 99.77%

##  Dataset

The dataset contains **4,269 loan applications** with the following features:

### Features
- `loan_id`: Unique identifier for each loan application
- `no_of_dependents`: Number of dependents
- `education`: Education level (Graduate/Not Graduate)
- `self_employed`: Employment status (Yes/No)
- `income_annum`: Annual income
- `loan_amount`: Requested loan amount
- `loan_term`: Loan duration in months
- `cibil_score`: Credit score (most important feature - 80.23% importance)
- `residential_assets_value`: Value of residential properties
- `commercial_assets_value`: Value of commercial properties
- `luxury_assets_value`: Value of luxury assets
- `bank_asset_value`: Bank account balance

### Target Variable
- `loan_status`: 0 (DENIED) or 1 (APPROVED)

### Data Split
- Training Set: 80% (3,415 samples)
- Test Set: 20% (854 samples)

##  Technologies Used

- **Python 3.x**
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Matplotlib/Seaborn**: Data visualization
- **Joblib**: Model serialization

##  Models Implemented

The project evaluates multiple machine learning algorithms:

1. **Logistic Regression** (Chapter 4)
2. **Support Vector Machines (SVM)** (Chapter 5)
3. **Decision Trees** (Chapter 6)
4. **Random Forest** (Chapter 7)
5. **Gradient Boosting** (Chapter 8) - **Best Model**

Each model includes:
- Training and evaluation
- Cross-validation (5-fold)
- Confusion matrix visualization
- Classification reports
- Performance metrics comparison

##  Project Structure

```
Loan Approval & Customer Risk Prediction/
│
├── README.md                                    # Project documentation
├── loan-approval-full-code.md                   # Complete implementation code
├── notebook.ipynb                               # Jupyter notebook
├── loan_approval_dataset.csv                    # Dataset
├── loan_approval_model_20251227_101027.joblib   # Trained model
└── loan_approval_model_metadata_20251227_101027.json  # Model metadata
```

##  Getting Started

### Prerequisites

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

### Running the Project

1. **Load the dataset**:
   - Ensure `loan_approval_dataset.csv` is in the project directory

2. **Train models**:
   - Run the notebook or execute the code from `loan-approval-full-code.md`
   - The script will train all models and compare their performance

3. **Use the trained model**:
   ```python
   import joblib
   
   # Load the model
   model = joblib.load('loan_approval_model_20251227_101027.joblib')
   
   # Make predictions
   predictions = model.predict(new_data)
   ```

##  Model Pipeline

The complete preprocessing and modeling pipeline includes:

1. **Data Preprocessing**:
   - Missing value imputation (median for numeric, constant for categorical)
   - Feature scaling (StandardScaler for numeric features)
   - One-hot encoding for categorical features

2. **Feature Engineering**:
   - Automatic identification of numeric and categorical features
   - ColumnTransformer for unified preprocessing

3. **Model Training**:
   - Train-test split with stratification
   - Hyperparameter tuning (for Gradient Boosting)
   - Cross-validation for robust evaluation

4. **Model Evaluation**:
   - Accuracy, Precision, Recall, F1-Score
   - ROC-AUC score
   - Confusion matrices
   - Classification reports

##  Feature Importance

Top 5 most important features (from Gradient Boosting model):

1. **CIBIL Score**: 80.23%
2. **Loan Term**: 8.61%
3. **Loan Amount**: 4.29%
4. **Income Annum**: 3.10%
5. **Luxury Assets Value**: 1.03%

##  Model Performance Comparison

The Gradient Boosting model significantly outperformed other algorithms, with near-perfect classification accuracy and minimal false positives/negatives.

##  Model Persistence

The trained model and its metadata are saved for production use:
- **Model file**: `loan_approval_model_20251227_101027.joblib`
- **Metadata**: Complete information about features, performance, and hyperparameters

##  Learning Objectives

This project demonstrates:
- End-to-end machine learning workflow
- Multiple classification algorithms
- Model comparison and selection
- Feature importance analysis
- Production-ready model deployment
- Best practices in data preprocessing

##  Notes

- The model uses stratified sampling to handle class imbalance
- Cross-validation ensures model generalization
- The pipeline handles missing values and unknown categories automatically
- The model achieves excellent performance with minimal false negatives (important for loan approval)

##  Future Improvements

- Implement ensemble methods combining multiple models
- Add feature selection techniques
- Explore deep learning approaches
- Build a web API for real-time predictions
- Add explainability tools (SHAP, LIME)
- Implement A/B testing framework

##  Contact

For questions or suggestions about this project, please reach out through the project repository.

---

**Last Updated**: December 27, 2025  
**Model Version**: v1.0  
**Training Date**: 2025-12-27 10:10:27
