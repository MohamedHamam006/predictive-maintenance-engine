from dataclasses import dataclass  # Import dataclass to create clean configuration structures
from pathlib import Path  # Import Path to handle file paths portably
import pandas as pd  # Import pandas to load and transform data tables

TARGET_COL = "Machine failure"  # Name of the target column to predict (0 = ok, 1 = failure)
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # Failure detail columns to exclude from features
ID_COLS = ["UDI", "Product ID"]  # Identifier columns that have no general predictive value
FEATURE_COLS = [  # Explicit list of input columns verified in Phase 2 output
    "Type",  # Product quality category (L, M, H)
    "Air temperature [K]",  # Air temperature in Kelvin
    "Process temperature [K]",  # Process temperature in Kelvin
    "Rotational speed [rpm]",  # Rotational speed in revolutions per minute
    "Torque [Nm]",  # Mechanical torque in Newton-meters
    "Tool wear [min]",  # Tool wear time in minutes
]  # End of input features list

@dataclass  # Automatically generates the __init__ constructor for configuration
class DatasetConfig:  # Class that holds the dataset parameters
    csv_path: Path  # Path to the input CSV file
    drop_duplicates: bool = True  # Indicates whether to remove any duplicate rows

class MaintenanceDataPreparer:  # Main class handling loading, validation, and X/y split
    def __init__(self, config: DatasetConfig) -> None:  # Constructor method run when creating an instance
        self.config = config  # Save the configuration inside the current instance

    def load_raw(self) -> pd.DataFrame:  # Method that reads the raw CSV from disk
        if not self.config.csv_path.exists():  # Check that the file exists before reading it
            raise FileNotFoundError(f"File not found: {self.config.csv_path}")  # Raise clear error if missing
        df = pd.read_csv(self.config.csv_path)  # Load the CSV into a pandas DataFrame
        expected_cols = set(ID_COLS + FEATURE_COLS + [TARGET_COL] + LEAKAGE_COLS)  # Set of expected columns
        missing = expected_cols - set(df.columns)  # Calculate any missing columns compared to Phase 2
        if missing:  # If at least one expected column is missing
            raise ValueError(f"Missing columns in dataset: {sorted(missing)}")  # Stop with explicit message
        return df  # Return the loaded DataFrame

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:  # Method to clean the DataFrame without altering the original
        cleaned = df.copy()  # Create a copy to avoid side effects on the original DataFrame
        if self.config.drop_duplicates:  # Check if deduplication is enabled
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)  # Remove duplicates and reset index
        return cleaned  # Return the cleaned DataFrame

    def build_features_and_target(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:  # Split X and y
        features = pd.get_dummies(  # Convert categorical columns (like Type) into 0/1 numeric columns
            df[FEATURE_COLS].copy(),  # Select only verified features excluding IDs and leakage
            columns=["Type"],  # Specify that Type should be one-hot encoded
            dtype=int,  # Use 0/1 integers instead of booleans for uniform compatibility
        )  # End of one-hot transformation
        target = df[TARGET_COL].astype(int)  # Extract target column as 0/1 integers
        return features, target  # Return feature matrix (X) and target vector (y)
