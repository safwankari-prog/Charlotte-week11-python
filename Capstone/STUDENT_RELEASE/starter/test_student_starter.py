
from pathlib import Path

import numpy as np
import pandas as pd

from feature_pipeline import run_general, run_industrial


ROOT = Path(__file__).resolve().parent.parent

GENERAL_CSV = ROOT / "data/general_measurements_PUBLIC_DERIVED.csv"
METADATA_JSON = ROOT / "data/site_metadata_SYNTHETIC.json"

LAS_FILE = ROOT / "data/well_log_SYNTHETIC.las"
SCADA_CSV = ROOT / "data/scada_SYNTHETIC.csv"


def test_general_outputs_exist(tmp_path):
    """Check that all four general dataset outputs are created."""

    run_general(GENERAL_CSV, METADATA_JSON, tmp_path)

    required_files = [
        "general_train_features.csv",
        "general_test_features.csv",
        "general_quality_report.csv",
        "general_feature_schema.json"
    ]

    for filename in required_files:
        assert (tmp_path / filename).exists()


def test_general_train_test_columns_and_missing_values(tmp_path):
    """Check that train and test have identical columns and no missing values."""

    run_general(GENERAL_CSV, METADATA_JSON, tmp_path)

    train = pd.read_csv(tmp_path / "general_train_features.csv")
    test = pd.read_csv(tmp_path / "general_test_features.csv")

    assert list(train.columns) == list(test.columns)

    assert not train.isna().any().any()
    assert not test.isna().any().any()

    assert len(train) == 143
    assert len(test) == 36


def test_invalid_mean_area_is_excluded_and_audited(tmp_path):
    """Check that the invalid mean_area record is excluded but audited."""

    run_general(GENERAL_CSV, METADATA_JSON, tmp_path)

    train = pd.read_csv(tmp_path / "general_train_features.csv")
    test = pd.read_csv(tmp_path / "general_test_features.csv")
    quality = pd.read_csv(tmp_path / "general_quality_report.csv")

    all_sample_ids = pd.concat([
        train["sample_id"],
        test["sample_id"]
    ])

    invalid_record = quality[
        quality["sample_id"] == "SMP-0008"
    ]

    assert len(invalid_record) == 1
    assert bool(invalid_record.iloc[0]["invalid_mean_area"])
    assert bool(invalid_record.iloc[0]["excluded_from_model"])

    assert "SMP-0008" not in all_sample_ids.values


def test_industrial_outputs_exist(tmp_path):
    """Check that both industrial output files are created."""

    run_industrial(LAS_FILE, SCADA_CSV, tmp_path)

    assert (tmp_path / "industrial_features.csv").exists()
    assert (tmp_path / "industrial_quality_report.csv").exists()


def test_industrial_unmatched_depth_is_reported(tmp_path):
    """Check that unmatched SCADA depth is reported in the quality report."""

    run_industrial(LAS_FILE, SCADA_CSV, tmp_path)

    quality = pd.read_csv(
        tmp_path / "industrial_quality_report.csv"
    )

    unmatched = quality[quality["unmatched_depth"]]

    assert len(unmatched) == 1
    assert unmatched.iloc[0]["depth_m"] == 1499


def test_industrial_engineered_features(tmp_path):
    """Check pressure conversion, temperature difference and flow calculations."""

    run_industrial(LAS_FILE, SCADA_CSV, tmp_path)

    features = pd.read_csv(
        tmp_path / "industrial_features.csv"
    )

    assert "pressure_kpa" in features.columns
    assert "temperature_c" in features.columns
    assert "rolling_pressure_variance_kpa2" in features.columns
    assert "cumulative_sampled_flow_bpd" in features.columns
    assert "temperature_difference_c" in features.columns

    first_row = features.iloc[0]

    expected_pressure = first_row["pressure_psi"] * 6.894757293

    assert np.isclose(
        first_row["pressure_kpa"],
        expected_pressure
    )

    assert np.isclose(
        first_row["temperature_difference_c"],
        first_row["temperature_c"] - first_row["TEMP"]
    )

    assert np.isclose(
        first_row["cumulative_sampled_flow_bpd"],
        first_row["flow_bpd"]
    )

    assert (
        features["rolling_pressure_variance_kpa2"].dropna() >= 0
    ).all()
