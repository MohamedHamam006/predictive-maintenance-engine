from pathlib import Path  # Import Path for the CSV file path
from src.data_preparer import DatasetConfig, MaintenanceDataPreparer  # Import the data preparer from Phase 3
from src.models import MaintenanceEngine, TrainingConfig  # Import the ML engine from Phase 4

def main() -> None:  # Main function to start training
    prep = MaintenanceDataPreparer(DatasetConfig(csv_path=Path("data/ai4i2020.csv")))  # Instantiate the preparer
    raw_df = prep.load_raw()  # Load the raw CSV
    clean_df = prep.clean(raw_df)  # Remove any duplicates
    X, y = prep.build_features_and_target(clean_df)  # Build features X and target y

    engine = MaintenanceEngine(TrainingConfig())  # Instantiate the engine with default configuration
    results = engine.fit_and_evaluate(X, y)  # Run train/test split, training, and evaluation

    print("=== ISOLATION FOREST (ANOMALIE) ===")  # Header for Isolation Forest results
    print(f"Precision: {results['iso_precision']:.4f}")  # Print precision to 4 decimal places
    print(f"Recall:    {results['iso_recall']:.4f}")  # Print recall to 4 decimal places
    print("Matrice di Confusione:\n", results["iso_cm"])  # Print 2x2 matrix

    print("\n=== RANDOM FOREST (GUASTI) ===")  # Header for Random Forest results
    print(f"Precision: {results['rf_precision']:.4f}")  # Print precision to 4 decimal places
    print(f"Recall:    {results['rf_recall']:.4f}")  # Print recall to 4 decimal places
    print("Matrice di Confusione:\n", results["rf_cm"])  # Print 2x2 matrix

if __name__ == "__main__":  # Run main() only if the file is executed directly
    main()  # Start the training pipeline
