from pathlib import Path  # Import Path to build file paths portably
import pandas as pd  # Import pandas to create a small dummy test DataFrame
import pytest  # Import pytest to verify expected exceptions
from src.data_preparer import (  # Import classes and constants from Phase 3
    DatasetConfig,  # Dataset configuration
    LEAKAGE_COLS,  # Failure detail columns to exclude from features
    MaintenanceDataPreparer,  # Data preparation class
    TARGET_COL,  # Target column name
)  # End of imports from src.data_preparer

def test_clean_removes_duplicates_and_preserves_rows() -> None:  # Verify deduplication and index reset
    df = pd.DataFrame({  # Create a mini example dataset with 3 rows, 2 of which are identical
        "UDI": list((1, 2, 2)),  # Numeric identifiers
        "Product ID": ["L1", "L2", "L2"],  # Product codes
        "Type": ["L", "M", "M"],  # Categories
        "Air temperature [K]": [300.0, 301.0, 301.0],  # Air temperature
        "Process temperature [K]": [310.0, 311.0, 311.0],  # Process temperature
        "Rotational speed [rpm]": list((1500, 1600, 1600)),  # Rotational speed
        "Torque [Nm]": [40.0, 42.0, 42.0],  # Torque
        "Tool wear [min]": list((10, 20, 20)),  # Tool wear
        "Machine failure": list((0, 1, 1)),  # Target
        "TWF": list((0, 0, 0)),  # TWF failure
        "HDF": list((0, 1, 1)),  # HDF failure
        "PWF": list((0, 0, 0)),  # PWF failure
        "OSF": list((0, 0, 0)),  # OSF failure
        "RNF": list((0, 0, 0)),  # RNF failure
    })  # End of test DataFrame
    preparer = MaintenanceDataPreparer(DatasetConfig(csv_path=Path("unused.csv"), drop_duplicates=True))  # Instance
    cleaned = preparer.clean(df)  # Run cleaning
    assert len(cleaned) == 2  # Verify that the duplicate was removed (3 -> 2)
    assert list(cleaned.index) == list((0, 1))  # Verify that the index was reset

def test_build_features_excludes_leakage_and_target() -> None:  # Verify absence of data leakage in X
    df = pd.DataFrame({  # Create a valid mini dataset
        "UDI": list((1, 2)),  # ID
        "Product ID": ["L1", "H2"],  # Product code
        "Type": ["L", "H"],  # Type
        "Air temperature [K]": [300.0, 302.0],  # Air temperature
        "Process temperature [K]": [310.0, 312.0],  # Process temperature
        "Rotational speed [rpm]": list((1500, 1400)),  # Speed
        "Torque [Nm]": [40.0, 45.0],  # Torque
        "Tool wear [min]": list((5, 15)),  # Wear
        "Machine failure": list((0, 1)),  # Target
        "TWF": list((0, 0)),  # Leakage
        "HDF": list((0, 1)),  # Leakage
        "PWF": list((0, 0)),  # Leakage
        "OSF": list((0, 0)),  # Leakage
        "RNF": list((0, 0)),  # Leakage
    })  # End of DataFrame
    preparer = MaintenanceDataPreparer(DatasetConfig(csv_path=Path("unused.csv")))  # Instance
    X, y = preparer.build_features_and_target(df)  # Generate X and y
    forbidden = set(LEAKAGE_COLS + [TARGET_COL, "UDI", "Product ID", "Type"])  # Forbidden columns in X
    assert forbidden.isdisjoint(set(X.columns))  # Verify that no forbidden column ended up in X
    assert list(y) == list((0, 1))  # Verify that y matches the expected target

def test_load_raw_missing_file_raises() -> None:  # Verify clear error if the CSV does not exist
    preparer = MaintenanceDataPreparer(DatasetConfig(csv_path=Path("data/non_esiste.csv")))  # Non-existent path
    with pytest.raises(FileNotFoundError):  # Expect FileNotFoundError
        preparer.load_raw()  # Attempt loading
