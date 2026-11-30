"""Week 11 Class 5 independent capstone — Data Wrangling and Feature Engineering."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import lasio

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def run_general(input_csv: Path, metadata_json: Path, out_dir: Path):
    """Validate, engineer, split and preprocess the general dataset."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate the general dataset
    df = pd.read_csv(input_csv)

    required_columns = [
        "sample_id",
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area",
        "lab_site",
        "instrument"
    ]

    for column in required_columns:
        assert column in df.columns, f"Missing required column: {column}"

    df = df[required_columns].copy()

    numeric_columns = [
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # 2. Load site metadata and join using lab_site
    with open(metadata_json, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    sites = pd.DataFrame(metadata["sites"])

    assert "lab_site" in sites.columns
    assert "region" in sites.columns
    assert sites["lab_site"].is_unique, "Metadata lab_site keys must be unique"

    merged = df.merge(
        sites[["lab_site", "region"]],
        on="lab_site",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    merged["unmatched_metadata"] = merged["_merge"] == "left_only"

    # 3. Create quality report
    quality = merged[
        ["sample_id", "lab_site", "unmatched_metadata"]
    ].copy()

    for column in required_columns:
        quality[f"missing_{column}"] = merged[column].isna()

    quality["invalid_mean_area"] = (
        merged["mean_area"].notna() & (merged["mean_area"] <= 0)
    )

    # Identify outlier candidates using the IQR method
    for column in numeric_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        quality[f"{column}_outlier_candidate"] = (
            (merged[column] < lower_limit)
            | (merged[column] > upper_limit)
        )

    # Invalid area values are excluded from modelling.
    # Missing area values are retained for imputation.
    quality["excluded_from_model"] = quality["invalid_mean_area"]

    quality["exclusion_reason"] = np.where(
        quality["invalid_mean_area"],
        "mean_area is zero or negative",
        ""
    )

    quality.to_csv(
        out_dir / "general_quality_report.csv",
        index=False
    )

    # 4. Keep valid observations
    valid = merged[
        merged["mean_area"].isna() | (merged["mean_area"] > 0)
    ].copy()

    # 5. Engineer numerical features
    valid["area_per_radius_sq"] = np.nan
    valid["texture_perimeter_ratio"] = np.nan

    valid_radius = valid["mean_radius"] > 0
    valid_perimeter = valid["mean_perimeter"] > 0

    valid.loc[valid_radius, "area_per_radius_sq"] = (
        valid.loc[valid_radius, "mean_area"]
        / (valid.loc[valid_radius, "mean_radius"] ** 2)
    )

    valid.loc[valid_perimeter, "texture_perimeter_ratio"] = (
        valid.loc[valid_perimeter, "mean_texture"]
        / valid.loc[valid_perimeter, "mean_perimeter"]
    )

    # 6. Select numerical and categorical features
    numerical_features = [
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area",
        "area_per_radius_sq",
        "texture_perimeter_ratio"
    ]

    categorical_features = [
        "lab_site",
        "instrument",
        "region"
    ]

    X = valid[numerical_features + categorical_features].copy()
    sample_ids = valid["sample_id"].copy()

    # 7. Split data before fitting preprocessing.
    # This prevents data leakage from the test set.
    X_train, X_test, ids_train, ids_test = train_test_split(
        X,
        sample_ids,
        test_size=0.20,
        random_state=42
    )

    # 8. Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )),
        ("scaler", StandardScaler())
    ])

    # 9. Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="most_frequent",
            keep_empty_features=True
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # 10. Combine preprocessing steps
    preprocessor = ColumnTransformer(transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Fit ONLY on training data
    train_array = preprocessor.fit_transform(X_train)

    # Apply the same fitted transformations to test data
    test_array = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    train_features = pd.DataFrame(
        train_array,
        columns=feature_names,
        index=X_train.index
    )

    test_features = pd.DataFrame(
        test_array,
        columns=feature_names,
        index=X_test.index
    )

    train_features.insert(0, "sample_id", ids_train)
    test_features.insert(0, "sample_id", ids_test)

    # 11. Automated checks
    assert list(train_features.columns) == list(test_features.columns)

    assert not train_features.isna().any().any()
    assert not test_features.isna().any().any()

    assert np.isfinite(
        train_features.drop(columns=["sample_id"]).to_numpy()
    ).all()

    assert np.isfinite(
        test_features.drop(columns=["sample_id"]).to_numpy()
    ).all()

    assert (valid["mean_area"].dropna() > 0).all()

    assert len(train_features) + len(test_features) == len(valid)

    # 12. Export general dataset outputs
    train_features.to_csv(
        out_dir / "general_train_features.csv",
        index=False
    )

    test_features.to_csv(
        out_dir / "general_test_features.csv",
        index=False
    )

    schema = {
        "dataset": "General measurements dataset",
        "source": str(input_csv),
        "metadata_source": str(metadata_json),
        "metadata_join_key": "lab_site",
        "metadata_join_method": "Left join; unmatched metadata retained and flagged",
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "engineered_features": {
            "area_per_radius_sq": "mean_area / (mean_radius ** 2)",
            "texture_perimeter_ratio": "mean_texture / mean_perimeter"
        },
        "cleaning_decisions": {
            "invalid_mean_area": "Zero or negative values excluded from modelling",
            "missing_values": "Numerical median and categorical most-frequent imputation",
            "outliers": "IQR candidates flagged; not automatically removed",
            "invalid_denominators": "Engineered feature set to missing when denominator is not positive"
        },
        "preprocessing": {
            "numerical": "Median imputation and StandardScaler",
            "categorical": "Most-frequent imputation and OneHotEncoder",
            "data_leakage_prevention": "Preprocessor fitted on training data only"
        },
        "split": {
            "test_size": 0.20,
            "random_state": 42,
            "training_records": len(train_features),
            "testing_records": len(test_features),
            "valid_records": len(valid)
        },
        "output_columns": list(train_features.columns),
        "limitation": "Derived features are for educational analysis and do not establish clinical validity."
    }

    with open(
        out_dir / "general_feature_schema.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(schema, file, indent=4)

    print("General pipeline completed successfully.")
    print("Training records:", len(train_features))
    print("Testing records:", len(test_features))
    print("Excluded records:", int(quality["excluded_from_model"].sum()))


def run_industrial(las_path: Path, scada_csv: Path, out_dir: Path):
    """Read LAS and SCADA data, engineer features and produce a QA report."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read LAS well-log data
    las = lasio.read(str(las_path))

    las_df = las.df().reset_index()

    # Standardise LAS curve names
    las_df.columns = [
        str(column).upper().split(".")[0]
        for column in las_df.columns
    ]

    assert "DEPT" in las_df.columns, "LAS file must contain DEPT"
    assert "TEMP" in las_df.columns, "LAS file must contain TEMP"

    las_df = las_df.replace(-999.25, np.nan)

    las_df["DEPT"] = pd.to_numeric(
        las_df["DEPT"], errors="coerce"
    )

    las_df["TEMP"] = pd.to_numeric(
        las_df["TEMP"], errors="coerce"
    )

    # Get well ID from LAS header
    las_well_id = str(las.well.WELL.value).strip()

    assert las_well_id, "LAS well ID is missing"

    las_df["well_id"] = las_well_id

    assert not las_df.duplicated(
        subset=["well_id", "DEPT"]
    ).any(), "Duplicate LAS depth keys found"

    # 2. Read SCADA data
    scada = pd.read_csv(scada_csv)

    required_columns = [
        "timestamp",
        "well_id",
        "depth_m",
        "pressure_psi",
        "temperature_f",
        "flow_bpd"
    ]

    for column in required_columns:
        assert column in scada.columns, (
            f"Missing SCADA column: {column}"
        )

    scada["timestamp"] = pd.to_datetime(
        scada["timestamp"], errors="coerce"
    )

    for column in [
        "depth_m",
        "pressure_psi",
        "temperature_f",
        "flow_bpd"
    ]:
        scada[column] = pd.to_numeric(
            scada[column], errors="coerce"
        )

    # 3. Sort by timestamp before calculating time-series features
    scada = scada.sort_values(
        ["well_id", "timestamp"]
    ).reset_index(drop=True)

    # 4. Convert pressure from psi to kPa
    scada["pressure_kpa"] = (
        scada["pressure_psi"] * 6.894757293
    )

    # 5. Convert temperature from Fahrenheit to Celsius
    scada["temperature_c"] = (
        (scada["temperature_f"] - 32) * 5 / 9
    )

    # 6. Calculate rolling pressure variance.
    # Window = 3 records; minimum observations = 2.
    scada["rolling_pressure_variance_kpa2"] = (
        scada.groupby("well_id")["pressure_kpa"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=2
            ).var()
        )
    )

    # 7. Calculate cumulative sampled flow indicator
    scada["cumulative_sampled_flow_bpd"] = (
        scada.groupby("well_id")["flow_bpd"].cumsum()
    )

    # 8. Match SCADA readings with LAS using well ID and depth
    combined = scada.merge(
        las_df[["well_id", "DEPT", "TEMP"]],
        left_on=["well_id", "depth_m"],
        right_on=["well_id", "DEPT"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    combined["depth_match"] = (
        combined["_merge"] == "both"
    )

    # 9. Calculate temperature difference
    combined["temperature_difference_c"] = (
        combined["temperature_c"] - combined["TEMP"]
    )

    # 10. Create industrial quality report
    quality = combined[
        [
            "timestamp",
            "well_id",
            "depth_m",
            "pressure_psi",
            "temperature_f",
            "flow_bpd",
            "depth_match"
        ]
    ].copy()

    quality["missing_pressure"] = (
        combined["pressure_psi"].isna()
    )

    quality["missing_temperature"] = (
        combined["temperature_f"].isna()
    )

    quality["missing_flow"] = (
        combined["flow_bpd"].isna()
    )

    quality["unmatched_depth"] = (
        ~combined["depth_match"]
    )

    quality["missing_las_temperature"] = (
        combined["TEMP"].isna() & combined["depth_match"]
    )

    quality.to_csv(
        out_dir / "industrial_quality_report.csv",
        index=False
    )

    # 11. Keep matched rows for industrial feature output
    industrial_features = combined[
        combined["depth_match"]
    ].copy()

    industrial_features = industrial_features.drop(
        columns=["_merge"]
    )

    industrial_features.to_csv(
        out_dir / "industrial_features.csv",
        index=False
    )

    # 12. Automated checks
    assert len(combined) == len(scada)

    assert (
        int(combined["depth_match"].sum())
        + int((~combined["depth_match"]).sum())
        == len(scada)
    )

    assert industrial_features["DEPT"].notna().all()

    assert (
        combined["rolling_pressure_variance_kpa2"].dropna() >= 0
    ).all()

    expected_pressure = (
        scada["pressure_psi"] * 6.894757293
    )

    assert np.allclose(
        scada["pressure_kpa"],
        expected_pressure,
        equal_nan=True
    )

    print("Industrial pipeline completed successfully.")
    print("SCADA records:", len(scada))
    print("Matched depth records:", int(combined["depth_match"].sum()))
    print("Unmatched depth records:", int((~combined["depth_match"]).sum()))


if __name__ == "__main__":

    root = Path(__file__).resolve().parent.parent

    run_general(
        root / "data/general_measurements_PUBLIC_DERIVED.csv",
        root / "data/site_metadata_SYNTHETIC.json",
        root / "outputs"
    )

    run_industrial(
        root / "data/well_log_SYNTHETIC.las",
        root / "data/scada_SYNTHETIC.csv",
        root / "outputs"
    )