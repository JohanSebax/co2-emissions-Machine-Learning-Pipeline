# CO2 Emissions Prediction by Vehicles using a Machine Learning Model Pipeline

## Machine Learning Model Pipeline Using RandomForestRegressor and RandomizedSearchCV for Hyperparameter Tunning

This project demonstrates machine learning pipelines using scikit-learn to predict CO2 emissions from vehicles based on their specifications. It includes two complete workflows:

1. **Basic Pipeline Model** (`sklearn_pipelines_model.ipynb`) - A straightforward implementation using default RandomForestRegressor parameters
2. **Hyperparameter Tuned Pipeline** (`hyperparameter_tuning_pipeline.ipynb` & `main.py`) - An optimized model using RandomizedSearchCV for hyperparameter tuning

The project showcases best practices in ML pipeline construction, including proper data preprocessing, feature engineering, model training, evaluation, and serialization.

## Dataset Description

**Source**: [CO2 Emissions by Vehicles (Kaggle)](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles)

**Dataset**: CO2 Emissions_Canada.csv

The dataset contains vehicle specifications and their corresponding CO2 emissions, including:

- **Numerical Features**:
  - Engine Size (L)
  - Cylinders
  - Fuel Consumption metrics (City, Highway, Combined)
  
- **Categorical Features**:
  - Make (manufacturer)
  - Model
  - Vehicle Class
  - Transmission type
  - Fuel Type

- **Target Variable**: CO2 Emissions (g/km)

## Project Structure

```
ML-Pipeline-project/
├── sklearn_pipelines_model.ipynb           # Basic pipeline notebook
├── hyperparameter_tuning_pipeline.ipynb    # Hyperparameter tuning notebook
├── main.py                                  # Production-ready script with ML_Pipeline class
├── pyproject.toml                           # Project dependencies
├── README.md                                # Project documentation
├── vehicle_emission_pipeline.joblib         # Saved basic pipeline model
├── RandomSearchCV_optimized_model.joblib    # Saved optimized model
└── RandomSearchCV_Tuned_Model.joblib        # Saved tuned model from main.py
```

## Pipeline Workflow

### 1. Data Loading and Preparation

```python
# Download dataset from Kaggle
path = kagglehub.dataset_download("debajyotipodder/co2-emission-by-vehicles")
data = pd.read_csv(os.path.join(path, "CO2 Emissions_Canada.csv"))

# Separate features and target
X = data.drop(columns=["CO2 Emissions(g/km)"], axis=1)
y = data["CO2 Emissions(g/km)"]
```

### 2. Feature Engineering

The pipeline automatically identifies and processes two types of features:

- **Numerical columns**: Identified using `select_dtypes(include=["int64", "float64"])`
- **Categorical columns**: Identified using `select_dtypes(include=["object"])`

### 3. Preprocessing Pipelines

#### Numerical Pipeline
```python
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),  # Handle missing values
    ("scaler", StandardScaler())                   # Standardize features
])
```

**Steps**:
1. **Imputation**: Fills missing values with the mean of each column
2. **Scaling**: Standardizes features to have mean=0 and std=1

#### Categorical Pipeline
```python
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),  # Handle missing values
    ("encoder", OneHotEncoder(handle_unknown="ignore"))    # Encode categories
])
```

**Steps**:
1. **Imputation**: Fills missing values with the most frequent value
2. **One-Hot Encoding**: Converts categorical variables into binary columns

### 4. Combined Preprocessing

```python
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
], n_jobs=-1)
```

The `ColumnTransformer` applies the appropriate pipeline to each feature type in parallel.

### 5. Complete ML Pipeline

```python
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor())
])
```

This creates an end-to-end pipeline that:
1. Preprocesses the data
2. Trains the RandomForest model
3. Can be used for predictions with a single `.fit()` and `.predict()` call

### 6. Model Training and Evaluation

```python
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train pipeline
pipeline.fit(X_train, y_train)

# Predict
predictions = pipeline.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
```

**Evaluation Metrics**:
- **R² Score**: Measures how well the model explains variance (1.0 = perfect)
- **Mean Squared Error (MSE)**: Average squared difference between predictions and actual values
- **Root Mean Squared Error (RMSE)**: Square root of MSE, in same units as target
- **Mean Absolute Error (MAE)**: Average absolute difference between predictions and actual values

## Hyperparameter Tuning Pipeline

### Overview

The hyperparameter tuning workflow uses `RandomizedSearchCV` to optimize the RandomForestRegressor parameters, testing different combinations to find the best performing model.

### Parameter Search Space

```python
param_distributions = {
    "n_estimators": [100, 200, 300],
    "criterion": ["squared_error", "absolute_error", "friedman_mse", "poisson"],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10]
}
```

**Parameters Explained**:
- **n_estimators**: Number of trees in the forest
- **criterion**: Function to measure split quality
- **max_depth**: Maximum depth of trees (None = unlimited)
- **min_samples_split**: Minimum samples required to split an internal node

### RandomizedSearchCV Configuration

```python
random_search = RandomizedSearchCV(
    estimator=pipeline.named_steps["model"],
    param_distributions=param_distributions,
    n_iter=20,                          # Number of parameter combinations to try
    scoring="neg_mean_squared_error",   # Optimization metric
    cv=5,                               # 5-fold cross-validation
    n_jobs=-1,                          # Use all CPU cores
    verbose=1,                          # Print progress
    random_state=42                     # For reproducibility
)
```

### Tuning Process

1. **Preprocess training data**: Transform features using the fitted preprocessor
2. **Search**: RandomizedSearchCV tests 20 random parameter combinations
3. **Cross-validation**: Each combination is evaluated using 5-fold CV
4. **Selection**: The best parameters are chosen based on lowest MSE
5. **Results**: Best parameters, score, and full CV results are stored

### ML_Pipeline Class (main.py)

The `main.py` script encapsulates the entire workflow in an `ML_Pipeline` class:

```python
class ML_Pipeline:
    def __init__(self, num_data, cat_data):
        self.num_data = num_data
        self.cat_data = cat_data
        self.best_params = None
        self.best_score = None
        self.cv_results = None
    
    def build_pipeline(self):
        # Constructs the complete preprocessing and model pipeline
    
    def tuning_model(self, X_train, y_train, n_iter=100):
        # Performs hyperparameter tuning using RandomizedSearchCV
    
    def make_plots(self, model):
        # Visualizes top 15 feature importances
```

**Advantages of this approach**:
- Reusable and modular code
- Easy to adjust parameters and configurations
- Maintains state of best parameters and results
- Includes visualization capabilities

## Setup and Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://github.com/astral-sh/uv) package manager

### Create Virtual Environment
To create a virtual environment run the following command in your terminal:
```powershell
uv venv
```
### Environment Setup

1. **Activate virtual environment**:
```powershell
.\.venv\Scripts\Activate.ps1
```

2. **Sync dependencies** (install all packages from pyproject.toml):
```powershell
uv sync
```

3. **Run the main script**:
```powershell
uv run .\main.py
```

### Alternative: Running with Python directly

If you prefer using the activated virtual environment directly:

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Run script
python main.py
```

## Usage

### Running the Notebooks

1. Open either notebook in Jupyter or VS Code
2. Run cells sequentially to:
   - Load and explore data
   - Build preprocessing pipelines
   - Train models
   - Evaluate performance
   - Visualize results

### Running the Production Script

```powershell
uv run .\main.py
```

This will:
1. Download the dataset from Kaggle
2. Build and tune the ML pipeline
3. Train the optimized model
4. Save the model to `RandomSearchCV_Tuned_Model.joblib`
5. Print evaluation metrics
6. Display feature importance plot

### Loading Saved Models

```python
import joblib

# Load basic pipeline
pipeline = joblib.load("vehicle_emission_pipeline.joblib")

# Load optimized model
optimized_model = joblib.load("RandomSearchCV_optimized_model.joblib")

# Make predictions
predictions = pipeline.predict(new_data)
```

## Model Performance

The models achieve strong predictive performance on CO2 emissions:

- **R² Score**: Typically > 0.95 (explains >95% of variance)
- **RMSE**: Low error relative to emission range
- **MAE**: Provides interpretable average prediction error

The hyperparameter-tuned model generally shows improved performance over the baseline, with cross-validation ensuring robust results.

## Key Features

✅ **Complete ML Pipeline**: End-to-end workflow from raw data to predictions  
✅ **Automated Preprocessing**: Handles both numerical and categorical features  
✅ **Hyperparameter Optimization**: Uses RandomizedSearchCV for model tuning  
✅ **Model Persistence**: Saves trained models for deployment  
✅ **Visualization**: Feature importance and performance plots  
✅ **Production Ready**: Object-oriented design with reusable components  

## Dependencies

Key libraries used (see `pyproject.toml` for complete list):

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms and pipelines
- **matplotlib & seaborn**: Data visualization
- **kagglehub**: Dataset downloading from Kaggle
- **joblib**: Model serialization

