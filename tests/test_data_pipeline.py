"""Basic smoke test for data generation and split integrity."""

from src.data.dataset import generate_synthetic_ehr, split_data


def test_data_pipeline_shapes():
    df = generate_synthetic_ehr(n_samples=500, seed=42)
    features = [
        "age",
        "systolic_bp",
        "diastolic_bp",
        "heart_rate",
        "glucose",
        "creatinine",
        "wbc",
        "spo2",
        "respiratory_rate",
        "temperature",
    ]
    splits = split_data(df, features, "target", test_size=0.2, val_size=0.2, seed=42)

    assert len(splits.X_train) > 0
    assert len(splits.X_val) > 0
    assert len(splits.X_test) > 0
    assert set(splits.X_train.columns) == set(features)
