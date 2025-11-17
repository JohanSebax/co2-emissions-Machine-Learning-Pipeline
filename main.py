# All necessary imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import kagglehub  # Kaggle dataset management library
import joblib  # Saving and loading pipelines/models
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline  # Pipeline for building ML workflows
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer  # For handling missing values
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load Dataset from Kaggle

# Download latest version
path = kagglehub.dataset_download("debajyotipodder/co2-emission-by-vehicles")

# Load data into DataFrame
data = pd.read_csv(os.path.join(path, "CO2 Emissions_Canada.csv"))

# Display first few rows of the dataset
print(data.head())

# Create Features and Target Variable
X = data.drop(columns=["CO2 Emissions(g/km)"], axis=1)
y = data["CO2 Emissions(g/km)"]

# Define Categorical and Numerical Features
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]).columns.tolist()  # List of numerical columns
categorical_cols = X.select_dtypes(
    include=["object"]).columns.tolist()  # List of categorical columns

# Build Preprocessing Pipelines


class ML_Pipeline:
    def __init__(self, num_data, cat_data):
        self.num_data = num_data
        self.cat_data = cat_data
        self.best_params = None
        self.best_score = None
        self.cv_results = None

    def build_pipeline(self):
        # Numerical Pipeline
        numerical_pipeline = Pipeline(steps=[
            # Impute missing values with mean
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())  # Standardize numerical features
        ])

        # Categorical Pipeline
        categorical_pipeline = Pipeline([
            # Impute missing values with mode
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # One-hot encode categorical features
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        # Combine Numerical and Categorical Pipelines
        preprocessor = ColumnTransformer([
            ("num", numerical_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols)
        ])

        # Final Pipeline with RandomForestRegressor
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor())
        ])

        return pipeline

    def tuning_model(self, X_train, y_train, n_iter=100):

        param_distributions = {
            "n_estimators": [100, 200, 300],
            "criterion": ["squared_error", "absolute_error", "friedman_mse", "poisson"],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10]
        }

        pipeline = self.build_pipeline()

        random_search = RandomizedSearchCV(
            estimator=pipeline.named_steps["model"],
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="neg_mean_squared_error",
            cv=5,
            verbose=1,
            n_jobs=-1,
            random_state=42
        )

        print("Starting hyperparameter tuning...")

        # Preprocess testing and training data
        X_train = pipeline.named_steps["preprocessor"].fit_transform(X_train)

        random_search.fit(X_train, y_train)

        # Saved best results
        self.best_params = random_search.best_params_
        self.best_score = random_search.best_score_
        self.cv_results = random_search.cv_results_

        return random_search.best_estimator_

    def make_plots(self, model):

        feature_names = numerical_cols + model.named_transformers_[
            "cat"]["encoder"].get_feature_names_out(categorical_cols).tolist()

        importance = model.named_steps["model"].feature_importances_

        # Create a DataFrame for feature importance
        feature_importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance
        }).sort_values(by="importance", ascending=False)

        plt.figure(figsize=(12, 8))
        sns.barplot(x="importance", y="feature",
                    data=feature_importance_df.head(15))
        plt.title("Top 15 Feature Importances")
        plt.tight_layout()
        plt.show()


def main():

    testing = ML_Pipeline(numerical_cols, categorical_cols)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    best_model = testing.tuning_model(X_train, y_train, n_iter=20)

    # Save the optimized model
    joblib.dump(best_model, "RandomSearchCV_Tuned_Model.joblib")

    # Preprocess testing data
    X_test = testing.named_steps["preprocessor"].transform(X_test)

    # Make Predictions
    predictions = best_model.predict(X_test)

    # Evaluate Model Performance
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    print(f"Mean Squared Error: {mse}")
    print(f"Root Mean Squared Error: {rmse}")  # Lower is better
    print(f"R-squared: {r2}")  # Higher is better, 1 means perfect prediction
    print(f"Mean Absolute Error: {mae}")  # Lower is better

    # Plot Feature Importance
    testing.make_plots(best_model)


if __name__ == "__main__":
    main()
