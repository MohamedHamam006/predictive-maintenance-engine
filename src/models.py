from dataclasses import dataclass  # Import dataclass to group training parameters
import numpy as np  # Import numpy for numerical operations and array conversions
import pandas as pd  # Import pandas to handle DataFrames and Series
from sklearn.ensemble import IsolationForest, RandomForestClassifier  # Import the two scikit-learn models
from sklearn.metrics import confusion_matrix, precision_score, recall_score  # Import evaluation metrics
from sklearn.model_selection import train_test_split  # Import function to split train and test sets

@dataclass  # Automatically generates the __init__ constructor for model configuration
class TrainingConfig:  # Reproducible parameters for training and evaluation
    test_size: float = 0.2  # Share of the dataset reserved for the test set (20% = 2000 rows)
    random_state: int = 42  # Fixed random seed to always get the exact same split
    contamination: float = 0.0339  # Initial anomaly estimate (consistent with 339/10000 failures)
    n_estimators: int = 200  # Number of trees in the Random Forest

class MaintenanceEngine:  # Class that trains and evaluates Isolation Forest and Random Forest
    def __init__(self, config: TrainingConfig) -> None:  # Instance constructor
        self.config = config  # Save configuration
        self.iso_forest = IsolationForest(  # Initialize Isolation Forest
            contamination=self.config.contamination,  # Expected anomaly threshold
            random_state=self.config.random_state,  # Reproducibility
        )  # End of Isolation Forest initialization
        self.rf_classifier = RandomForestClassifier(  # Initialize supervised Random Forest
            n_estimators=self.config.n_estimators,  # Number of decision trees
            class_weight="balanced",  # Compensate for imbalance between failures (339) and ok (9661)
            random_state=self.config.random_state,  # Reproducibility
            n_jobs=-1,  # Use all available CPU cores
        )  # End of Random Forest initialization

    def fit_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:  # Train both models and compute metrics
        X_train, X_test, y_train, y_test = train_test_split(  # Split data into train (80%) and test (20%)
            X,  # Feature matrix
            y,  # Binary target
            test_size=self.config.test_size,  # Test percentage
            stratify=y,  # Keep the same proportion of failures in train and test
            random_state=self.config.random_state,  # Reproducibility
        )  # End of stratified split

        self.iso_forest.fit(X_train)  # Train Isolation Forest only on X_train (without using y_train)
        iso_raw_pred = self.iso_forest.predict(X_test)  # Returns 1 for normal and -1 for anomaly
        iso_pred = np.where(iso_raw_pred == -1, 1, 0)  # Convert -1 -> 1 (anomaly) and 1 -> 0 (normal)

        self.rf_classifier.fit(X_train, y_train)  # Train Random Forest on X_train and y_train
        rf_pred = self.rf_classifier.predict(X_test)  # Predict 0 or 1 on the test set

        return {  # Return a dictionary with metrics and confusion matrices
            "iso_precision": precision_score(y_test, iso_pred, zero_division=0),  # Isolation Forest precision
            "iso_recall": recall_score(y_test, iso_pred, zero_division=0),  # Isolation Forest recall
            "iso_cm": confusion_matrix(y_test, iso_pred),  # Isolation Forest confusion matrix
            "rf_precision": precision_score(y_test, rf_pred, zero_division=0),  # Random Forest precision
            "rf_recall": recall_score(y_test, rf_pred, zero_division=0),  # Random Forest recall
            "rf_cm": confusion_matrix(y_test, rf_pred),  # Random Forest confusion matrix
        }  # End of results dictionary
