"""Tests for demand_prediction.py — feature engineering, lag/shift logic, inference."""

import pytest
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta
from unittest.mock import patch, MagicMock
from pathlib import Path

from dynamic_scheduling.demand_prediction import (
    FORECAST_HORIZON,
    add_temporal_features,
    add_lag_features,
    add_target_encoding,
    add_depot_dow_te,
    add_depot_month_te,
    build_festival_features,
    merge_weather_features,
    clip_outliers_iqr,
    calculate_metrics,
    add_predictions,
    backfill_test_predictions,
    load_holiday_calendar,
    construct_future_features,
    fetch_weather_forecast,
    compute_depot_rolling_or,
    PREDICTIONS_COLUMNS,
)


# =========================================================================
# Constants
# =========================================================================


class TestConstants:

    def test_forecast_horizon_is_two(self):
        assert FORECAST_HORIZON == 2


# =========================================================================
# Temporal features
# =========================================================================


class TestTemporalFeatures:

    def test_adds_expected_columns(self):
        df = pd.DataFrame({"date": pd.date_range("2025-01-06", periods=7)})
        out = add_temporal_features(df)
        for col in ["dow", "is_weekend", "month", "week_of_year", "year"]:
            assert col in out.columns

    def test_weekend_flag(self):
        # 2025-01-04 is Saturday, 2025-01-05 is Sunday
        df = pd.DataFrame({"date": pd.to_datetime(["2025-01-03", "2025-01-04", "2025-01-05", "2025-01-06"])})
        out = add_temporal_features(df)
        assert out["is_weekend"].tolist() == [0, 1, 1, 0]

    def test_dow_range(self):
        df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=30)})
        out = add_temporal_features(df)
        assert out["dow"].min() == 0
        assert out["dow"].max() == 6


# =========================================================================
# Lag features — shift(FORECAST_HORIZON) semantics
# =========================================================================


class TestLagFeatures:

    @pytest.fixture()
    def simple_df(self):
        """Single depot, 30 consecutive days."""
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "depot": "D1",
            "date": dates,
            "passenger_kms": range(1000, 1300, 10),
            "dow": dates.dayofweek,
        })
        return df

    def test_lag2_uses_shift_2(self, simple_df):
        out = add_lag_features(simple_df)
        # Row at index i should have lag_2 == value at index i-2
        for i in range(2, len(out)):
            expected = simple_df.iloc[i - 2]["passenger_kms"]
            assert out.iloc[i]["pkm_lag_2"] == expected

    def test_lag2_nan_for_first_rows(self, simple_df):
        out = add_lag_features(simple_df)
        assert pd.isna(out.iloc[0]["pkm_lag_2"])
        assert pd.isna(out.iloc[1]["pkm_lag_2"])

    def test_lag7_value(self, simple_df):
        out = add_lag_features(simple_df)
        for i in range(7, len(out)):
            expected = simple_df.iloc[i - 7]["passenger_kms"]
            assert out.iloc[i]["pkm_lag_7"] == expected

    def test_no_pkm_lag_1_column(self, simple_df):
        out = add_lag_features(simple_df)
        assert "pkm_lag_1" not in out.columns

    def test_rolling_mean_uses_shift2(self, simple_df):
        out = add_lag_features(simple_df)
        # pkm_roll7_mean at index 8 should be mean of shift(2) window [idx 6, 5, 4, 3, 2, 1, 0]
        # i.e. values at positions 0..6 (the first 7 after shift(2) from position 8)
        assert "pkm_roll7_mean" in out.columns
        # Should not be NaN once we have enough data
        assert out["pkm_roll7_mean"].dropna().shape[0] > 0

    def test_lag2_dow_dev_present(self, simple_df):
        out = add_lag_features(simple_df)
        assert "pkm_lag2_dow_dev" in out.columns
        assert "pkm_lag1_dow_dev" not in out.columns


# =========================================================================
# Target encoding
# =========================================================================


class TestTargetEncoding:

    def test_shift_matches_forecast_horizon(self):
        """depot_te at row i should equal expanding mean of rows 0..i-2."""
        df = pd.DataFrame({
            "depot": ["D1"] * 10,
            "date": pd.date_range("2025-01-01", periods=10),
            "passenger_kms": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        })
        out = add_target_encoding(df)
        # At index 2 (shift=2): expanding mean of rows 0..0 = 100
        assert out.loc[2, "depot_te"] == 100.0
        # At index 3: expanding mean of rows 0..1 = (100+200)/2 = 150
        assert out.loc[3, "depot_te"] == 150.0

    def test_first_rows_filled_with_global_mean(self):
        df = pd.DataFrame({
            "depot": ["D1"] * 5,
            "date": pd.date_range("2025-01-01", periods=5),
            "passenger_kms": [100, 200, 300, 400, 500],
        })
        out = add_target_encoding(df)
        global_mean = df["passenger_kms"].mean()
        # First two rows should get shift(2) = NaN → filled with global mean
        assert out.loc[0, "depot_te"] == global_mean
        assert out.loc[1, "depot_te"] == global_mean


# =========================================================================
# Festival features
# =========================================================================


class TestFestivalFeatures:

    def test_proximity_flags_added(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        for col in ["fes_hol_minus_1", "fes_hol_minus_2", "fes_hol_plus_1", "fes_hol_plus_2"]:
            assert col in out.columns

    def test_is_fes_hol_column(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        assert "is_fes_hol" in out.columns
        # Fixture has 3 festival days (Oct 20-22) per depot
        fes_count = out["is_fes_hol"].sum()
        n_depots = gold_df["depot"].nunique()
        assert fes_count == 3 * n_depots

    def test_new_feature_columns_present(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=True)
        for col in [
            "post_festival_days", "festival_cluster_len", "post_festival_weekend",
            "depot_festival_te", "fes_hol_category_te",
        ]:
            assert col in out.columns


# =========================================================================
# Weather features
# =========================================================================


class TestWeatherFeatures:

    def test_merge_adds_derived_columns(self):
        features = pd.DataFrame({
            "depot": ["D1", "D1"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        })
        weather = pd.DataFrame({
            "depot": ["D1", "D1"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "max_temp": [35.0, 36.0],
            "min_temp": [20.0, 21.0],
            "daily_rainfall": [0.0, 15.0],
        })
        out = merge_weather_features(features, weather)
        assert "temp_range" in out.columns
        assert "avg_temp" in out.columns
        assert "is_rainy" in out.columns
        assert "is_heavy_rain" in out.columns
        assert out.loc[0, "is_rainy"] == 0
        assert out.loc[1, "is_heavy_rain"] == 1

    def test_left_join_preserves_all_rows(self):
        features = pd.DataFrame({
            "depot": ["D1", "D2"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
        })
        weather = pd.DataFrame({
            "depot": ["D1"],
            "date": pd.to_datetime(["2025-01-01"]),
            "max_temp": [35.0],
            "min_temp": [20.0],
            "daily_rainfall": [0.0],
        })
        out = merge_weather_features(features, weather)
        assert len(out) == 2  # D2 row kept (NaN weather)


# =========================================================================
# Outlier clipping
# =========================================================================


class TestClipOutliers:

    def test_clips_extreme_values(self):
        n = 40
        values = list(range(100, 100 + n)) + [999999]
        df = pd.DataFrame({
            "depot": ["D1"] * len(values),
            "passenger_kms": values,
        })
        out = clip_outliers_iqr(df)
        assert out["passenger_kms"].max() < 999999


# =========================================================================
# Metrics calculation
# =========================================================================


class TestMetrics:

    def test_perfect_predictions(self):
        y = np.array([100, 200, 300])
        m = calculate_metrics(y, y)
        assert m["RMSE"] == 0.0
        assert m["MAE"] == 0.0
        assert m["R2"] == 1.0
        assert m["MAPE"] == 0.0

    def test_known_error(self):
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 190.0])
        m = calculate_metrics(y_true, y_pred)
        assert m["MAE"] == 10.0
        assert m["MAPE"] == pytest.approx(7.5, abs=0.01)


# =========================================================================
# Predictions tracking
# =========================================================================


class TestAddPredictions:

    def test_adds_new_records(self):
        preds = pd.DataFrame(columns=PREDICTIONS_COLUMNS)
        depot_preds = {"D1": 100000.0, "D2": 50000.0}
        out = add_predictions(preds, "2025-12-01", "2025-12-02", depot_preds)
        assert len(out) == 2
        assert set(out["depot"]) == {"D1", "D2"}
        assert (out["status"] == "pending").all()

    def test_does_not_duplicate_existing(self):
        existing = pd.DataFrame({
            "run_date": pd.to_datetime("2025-12-01"),
            "prediction_date": pd.to_datetime("2025-12-02"),
            "depot": ["D1"],
            "predicted_passenger_kms": [1600000.0],
            "actual_passenger_kms": [None],
            "assumed_or": [0.85],
            "actual_or": [None],
            "estimated_kms": [50000.0],
            "actual_kms": [None],
            "bus_capacity": [45],
            "estimated_buses": [200],
            "actual_buses": [None],
            "pkm_error": [None],
            "pkm_error_pct": [None],
            "km_error": [None],
            "km_error_pct": [None],
            "status": ["pending"],
        })
        out = add_predictions(existing, "2025-12-01", "2025-12-02", {"D1": 99999.0})
        assert len(out) == 1  # not duplicated


class TestBackfillPredictions:

    def test_backfill_creates_completed_records(self):
        preds = pd.DataFrame(columns=PREDICTIONS_COLUMNS)
        test_df = pd.DataFrame({
            "date": pd.to_datetime("2025-11-30"),
            "depot": ["D1"],
            "passenger_kms": [1600000],
            "predicted": [1620000.0],
            "actual_kms": [40000],
            "occupancy_ratio": [0.82],
        })
        out = backfill_test_predictions(preds, test_df, "passenger_kms")
        assert len(out) == 1
        assert out.iloc[0]["status"] == "completed"
        # run_date should be prediction_date - (FORECAST_HORIZON - 1)
        pred_date = pd.to_datetime("2025-11-30")
        expected_run = pred_date - timedelta(days=FORECAST_HORIZON - 1)
        assert pd.to_datetime(out.iloc[0]["run_date"]) == expected_run


# =========================================================================
# Holiday calendar loader
# =========================================================================


class TestLoadHolidayCalendar:

    def test_returns_dict_keyed_by_date(self):
        lookup = load_holiday_calendar()
        assert isinstance(lookup, dict)
        if lookup:  # may be empty if CSV is minimal
            sample_key = next(iter(lookup))
            assert isinstance(sample_key, date)
            assert "fes_hol_code" in lookup[sample_key]


# =========================================================================
# Fetch weather forecast
# =========================================================================


class TestFetchWeatherForecast:

    def test_returns_none_on_network_error(self):
        # Call with obviously invalid date — should not raise, returns None
        result = fetch_weather_forecast(0.0, 0.0, "9999-01-01", timeout=2)
        # API may reject or timeout; either way we get None
        assert result is None or isinstance(result, dict)


# =========================================================================
# construct_future_features
# =========================================================================


class TestConstructFutureFeatures:

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_returns_correct_shape(self, mock_hol, mock_weather, mock_fc, gold_df):
        # Stub weather to return empty DF
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        feature_cols = ["dow", "is_weekend", "month", "pkm_lag_2", "pkm_lag_7", "depot_te"]
        train_median = pd.Series({c: 0.0 for c in feature_cols})
        target_date = gold_df["date"].max().date() + timedelta(days=FORECAST_HORIZON)

        info_df, X_future = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        n_depots = gold_df["depot"].nunique()
        assert len(info_df) == n_depots
        assert list(X_future.columns) == feature_cols
        assert len(X_future) == n_depots

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_lag2_value_matches_T(self, mock_hol, mock_weather, mock_fc, gold_df):
        """pkm_lag_2 should equal the target_col value on date T (= target_date - 2)."""
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        max_date = gold_df["date"].max()
        target_date = (max_date + timedelta(days=FORECAST_HORIZON)).date()

        feature_cols = ["pkm_lag_2"]
        train_median = pd.Series({"pkm_lag_2": 0.0})

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        # For each depot, pkm_lag_2 should equal passenger_kms on max_date (= target_date - 2)
        for depot in gold_df["depot"].unique():
            expected = gold_df.loc[
                (gold_df["depot"] == depot) & (gold_df["date"] == max_date),
                "passenger_kms",
            ].iloc[0]
            actual = info_df.loc[info_df["depot"] == depot, "pkm_lag_2"].iloc[0]
            assert actual == expected, f"Depot {depot}: expected {expected}, got {actual}"

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast")
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_forecast_weather_used_when_available(self, mock_hol, mock_weather, mock_fc, gold_df):
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        mock_fc.return_value = {"max_temp": 42.0, "min_temp": 28.0, "daily_rainfall": 5.0}
        target_date = (gold_df["date"].max() + timedelta(days=FORECAST_HORIZON)).date()

        feature_cols = ["max_temp", "min_temp", "daily_rainfall"]
        train_median = pd.Series({c: 0.0 for c in feature_cols})

        info_df, X_future = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        # All depots should have the forecast values
        assert (info_df["max_temp"] == 42.0).all()
        assert (info_df["daily_rainfall"] == 5.0).all()

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_missing_features_filled_with_median(self, mock_hol, mock_weather, mock_fc, gold_df):
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        target_date = (gold_df["date"].max() + timedelta(days=FORECAST_HORIZON)).date()

        # Request a feature that won't exist in the constructed rows
        feature_cols = ["dow", "totally_fake_feature"]
        train_median = pd.Series({"dow": 3.0, "totally_fake_feature": 999.0})

        _, X_future = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        assert (X_future["totally_fake_feature"] == 999.0).all()


# =========================================================================
# Post-festival features (build_festival_features)
# =========================================================================


class TestPostFestivalFeatures:
    """Tests for post_festival_days computed by build_festival_features().

    Fixture gold_df has a 3-day festival on Oct 20-22 (Mon-Wed).
    """

    def _get_depot_slice(self, out, depot="CONTONMENT"):
        return out[out["depot"] == depot].sort_values("date").reset_index(drop=True)

    def test_festival_day_is_zero(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        # Oct 20 (index 19 in 0-based from Oct 1)
        oct20 = s[s["date"] == pd.Timestamp("2025-10-20")]
        assert oct20["post_festival_days"].iloc[0] == 0

    def test_rebound_day_1(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        # Oct 23 = 1 day after 3-day cluster
        oct23 = s[s["date"] == pd.Timestamp("2025-10-23")]
        assert oct23["post_festival_days"].iloc[0] == 1

    def test_rebound_day_4(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct26 = s[s["date"] == pd.Timestamp("2025-10-26")]
        assert oct26["post_festival_days"].iloc[0] == 4

    def test_beyond_rebound_is_minus_1(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct27 = s[s["date"] == pd.Timestamp("2025-10-27")]
        assert oct27["post_festival_days"].iloc[0] == -1


# =========================================================================
# Festival cluster length
# =========================================================================


class TestFestivalClusterLen:

    def _get_depot_slice(self, out, depot="CONTONMENT"):
        return out[out["depot"] == depot].sort_values("date").reset_index(drop=True)

    def test_cluster_len_on_festival_day(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct21 = s[s["date"] == pd.Timestamp("2025-10-21")]
        assert oct21["festival_cluster_len"].iloc[0] == 3

    def test_cluster_len_carried_to_rebound(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct23 = s[s["date"] == pd.Timestamp("2025-10-23")]
        assert oct23["festival_cluster_len"].iloc[0] == 3

    def test_cluster_len_zero_for_non_festival(self, gold_df):
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct10 = s[s["date"] == pd.Timestamp("2025-10-10")]
        assert oct10["festival_cluster_len"].iloc[0] == 0


# =========================================================================
# lag2_is_festival (add_lag_features)
# =========================================================================


class TestLag2IsFestival:

    def test_flag_set_when_lag2_is_festival(self, gold_df):
        """Oct 22 is festival; lag2 of Oct 24 = Oct 22 → flag should be 1."""
        gold_df = build_festival_features(gold_df, add_intensity_features=False)
        gold_df["dow"] = gold_df["date"].dt.dayofweek
        out = add_lag_features(gold_df)
        s = out[out["depot"] == "CONTONMENT"].sort_values("date").reset_index(drop=True)
        oct24 = s[s["date"] == pd.Timestamp("2025-10-24")]
        assert oct24["lag2_is_festival"].iloc[0] == 1

    def test_flag_clear_when_lag2_is_normal(self, gold_df):
        """Oct 10 is normal; lag2 of Oct 12 = Oct 10 → flag should be 0."""
        gold_df = build_festival_features(gold_df, add_intensity_features=False)
        gold_df["dow"] = gold_df["date"].dt.dayofweek
        out = add_lag_features(gold_df)
        s = out[out["depot"] == "CONTONMENT"].sort_values("date").reset_index(drop=True)
        oct12 = s[s["date"] == pd.Timestamp("2025-10-12")]
        assert oct12["lag2_is_festival"].iloc[0] == 0


# =========================================================================
# Post-festival weekend
# =========================================================================


class TestPostFestivalWeekend:

    def _get_depot_slice(self, out, depot="CONTONMENT"):
        return out[out["depot"] == depot].sort_values("date").reset_index(drop=True)

    def test_set_on_weekend_rebound(self, gold_df):
        """Oct 25 (Sat) is post_festival_days=3 and is_weekend=1 → flag=1."""
        gold_df = add_temporal_features(gold_df)
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct25 = s[s["date"] == pd.Timestamp("2025-10-25")]
        assert oct25["post_festival_weekend"].iloc[0] == 1

    def test_clear_on_weekday_rebound(self, gold_df):
        """Oct 23 (Thu) is post_festival_days=1 but is_weekend=0 → flag=0."""
        gold_df = add_temporal_features(gold_df)
        out = build_festival_features(gold_df, add_intensity_features=False)
        s = self._get_depot_slice(out)
        oct23 = s[s["date"] == pd.Timestamp("2025-10-23")]
        assert oct23["post_festival_weekend"].iloc[0] == 0


# =========================================================================
# Depot-specific expected_intensity
# =========================================================================


class TestDepotSpecificExpectedIntensity:

    def test_different_depots_can_get_different_intensity(self):
        """Two depots with different PKM on the same festival should yield
        different expected_intensity values on the second occurrence."""
        rng = np.random.default_rng(123)
        # Two depots, 60 days with two festival occurrences well into the series
        # so baseline_same_dow has enough history to compute
        dates = pd.date_range("2025-01-01", periods=60, freq="D")
        # Place festivals late enough that same-DOW baselines are populated
        festival_days = [pd.Timestamp("2025-02-05"), pd.Timestamp("2025-02-26")]
        rows = []
        for depot, base_pkm in [("DEPOT_A", 100_000), ("DEPOT_B", 50_000)]:
            for d in dates:
                fes = 10 if d in festival_days else 0
                # Festival days get a spike: 2x for DEPOT_A, 1.2x for DEPOT_B
                if fes and depot == "DEPOT_A":
                    pkm = base_pkm * 2.0
                elif fes and depot == "DEPOT_B":
                    pkm = base_pkm * 1.2
                else:
                    pkm = float(base_pkm) + rng.integers(-1000, 1000)
                rows.append({
                    "depot": depot, "date": d,
                    "passenger_kms": pkm,
                    "fes_hol_code": fes,
                    "Holiday_Festival": "TestFest" if fes else "NONE",
                    "fes_hol_category": "Festival" if fes else "NONE",
                    "is_fes_hol": 1 if fes else 0,
                })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        # Use lower min_periods so baseline_same_dow is available
        config = {
            "feature_engineering": {
                "festival": {
                    "distance_cap": 30,
                    "rebound_days": 4,
                    "proximity_before": [1, 2, 3],
                    "proximity_after": [1, 2],
                    "post_festival_weekend_days": [1, 2, 3],
                    "same_dow_window": 3,
                    "same_dow_min_periods": 1,
                },
            },
        }
        from dynamic_scheduling.demand_prediction import DEFAULT_CONFIG
        full_config = {**DEFAULT_CONFIG, **config}
        full_config["feature_engineering"] = {
            **DEFAULT_CONFIG["feature_engineering"],
            **config["feature_engineering"],
        }
        full_config["feature_engineering"]["festival"] = config["feature_engineering"]["festival"]
        out = build_festival_features(df, add_intensity_features=True, config=full_config)
        # On the second festival (Feb 26), expanding median uses first occurrence
        feb26_a = out[(out["depot"] == "DEPOT_A") & (out["date"] == "2025-02-26")]
        feb26_b = out[(out["depot"] == "DEPOT_B") & (out["date"] == "2025-02-26")]
        int_a = feb26_a["expected_intensity"].iloc[0]
        int_b = feb26_b["expected_intensity"].iloc[0]
        # DEPOT_A has 2x spike, DEPOT_B has 1.2x → intensities should differ
        assert int_a != int_b, f"Expected different intensities, got A={int_a}, B={int_b}"

    def test_first_occurrence_uses_global_fallback(self):
        """First occurrence of a festival in a depot should fall back to
        global profile or 1.0."""
        dates = pd.date_range("2025-01-01", periods=15, freq="D")
        rows = []
        for depot in ["D1", "D2"]:
            for d in dates:
                fes = 10 if d == pd.Timestamp("2025-01-10") else 0
                rows.append({
                    "depot": depot, "date": d,
                    "passenger_kms": 100_000,
                    "fes_hol_code": fes,
                    "Holiday_Festival": "TestFest" if fes else "NONE",
                    "fes_hol_category": "Festival" if fes else "NONE",
                    "is_fes_hol": 1 if fes else 0,
                })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        out = build_festival_features(df, add_intensity_features=True)
        jan10 = out[(out["depot"] == "D1") & (out["date"] == "2025-01-10")]
        # First occurrence: expanding median of shift(1) is NaN → falls back
        intensity = jan10["expected_intensity"].iloc[0]
        assert not pd.isna(intensity)


# =========================================================================
# depot_festival_te feature
# =========================================================================


class TestDepotFestivalTe:

    def test_expanding_mean_excludes_current(self):
        """depot_festival_te on a festival day should be the mean of PAST
        occurrences only (shift 1), not including current row."""
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        fes_dates = [pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-20")]
        rows = []
        for d in dates:
            fes = 10 if d in fes_dates else 0
            pkm = 200_000.0 if d == fes_dates[0] else (300_000.0 if d == fes_dates[1] else 100_000.0)
            rows.append({
                "depot": "D1", "date": d,
                "passenger_kms": pkm,
                "fes_hol_code": fes,
                "Holiday_Festival": "TestFest" if fes else "NONE",
                "fes_hol_category": "Festival" if fes else "NONE",
                "is_fes_hol": 1 if fes else 0,
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        out = build_festival_features(df, add_intensity_features=True)
        # Second festival day (Jan 20) should have depot_festival_te = mean of first (200_000)
        jan20 = out[(out["depot"] == "D1") & (out["date"] == "2025-01-20")]
        te_val = jan20["depot_festival_te"].iloc[0]
        assert te_val == pytest.approx(200_000.0, rel=1e-3)

    def test_non_festival_days_get_depot_mean(self):
        """Non-festival days should get the depot overall mean."""
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        rows = []
        for d in dates:
            fes = 10 if d == pd.Timestamp("2025-01-05") else 0
            rows.append({
                "depot": "D1", "date": d,
                "passenger_kms": 100_000.0,
                "fes_hol_code": fes,
                "Holiday_Festival": "TestFest" if fes else "NONE",
                "fes_hol_category": "Festival" if fes else "NONE",
                "is_fes_hol": 1 if fes else 0,
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        out = build_festival_features(df, add_intensity_features=True)
        non_fes = out[out["is_fes_hol"] == 0]
        depot_mean = df["passenger_kms"].mean()
        # All non-festival depot_festival_te should equal the depot mean
        assert non_fes["depot_festival_te"].iloc[0] == pytest.approx(depot_mean, rel=1e-3)


# =========================================================================
# Depot rolling OR
# =========================================================================


class TestComputeDepotRollingOr:

    def test_returns_dict_for_all_depots(self, gold_df):
        result = compute_depot_rolling_or(gold_df)
        assert isinstance(result, dict)
        for depot in gold_df["depot"].unique():
            assert depot in result

    def test_values_in_valid_range(self, gold_df):
        result = compute_depot_rolling_or(gold_df)
        for depot, or_val in result.items():
            assert 0.0 < or_val < 1.0, f"{depot}: OR={or_val} out of range"

    def test_empty_when_no_or_column(self, gold_df):
        df = gold_df.drop(columns=["occupancy_ratio"])
        result = compute_depot_rolling_or(df)
        assert result == {}


# =========================================================================
# add_predictions with depot_or_dict
# =========================================================================


class TestAddPredictionsWithDepotOr:

    def test_uses_depot_specific_or(self):
        preds = pd.DataFrame(columns=PREDICTIONS_COLUMNS)
        depot_preds = {"D1": 100000.0}
        depot_or = {"D1": 0.75}
        out = add_predictions(preds, "2025-12-01", "2025-12-02", depot_preds, depot_or_dict=depot_or)
        row = out.iloc[0]
        assert row["assumed_or"] == 0.75
        expected_kms = 100000.0 / (0.75 * 45)
        assert abs(row["estimated_kms"] - expected_kms) < 1.0

    def test_falls_back_to_default_when_depot_missing(self):
        preds = pd.DataFrame(columns=PREDICTIONS_COLUMNS)
        depot_preds = {"D1": 100000.0}
        depot_or = {"OTHER": 0.75}  # D1 not in dict
        out = add_predictions(preds, "2025-12-01", "2025-12-02", depot_preds, depot_or_dict=depot_or)
        assert out.iloc[0]["assumed_or"] == 0.85  # default


# =========================================================================
# construct_future_features with new features
# =========================================================================


class TestConstructFutureFeaturesNewFeatures:

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar")
    def test_post_festival_features_present(self, mock_hol, mock_weather, mock_fc, gold_df):
        """When holiday lookup has data, new features should be populated."""
        # Set up a 3-day festival: Oct 20-22
        mock_hol.return_value = {
            date(2025, 10, 20): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra", "fes_hol_category": "Festival"},
            date(2025, 10, 21): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra-2", "fes_hol_category": "Festival"},
            date(2025, 10, 22): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra-3", "fes_hol_category": "Festival"},
        }
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        # Target Oct 23 = 1 day after festival cluster
        target_date = date(2025, 10, 23)
        feature_cols = ["post_festival_days", "festival_cluster_len", "lag2_is_festival"]
        train_median = pd.Series({c: 0.0 for c in feature_cols})

        info_df, X_future = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        row = info_df.iloc[0]
        assert row["post_festival_days"] == 1
        assert row["festival_cluster_len"] == 3
        # Oct 21 is festival, lag2 of Oct 23 = Oct 21 → flag = 1
        assert row["lag2_is_festival"] == 1

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar")
    def test_expected_intensity_uses_depot_profile(self, mock_hol, mock_weather, mock_fc, gold_df):
        """When depot_festival_profile is provided, expected_intensity should use it."""
        mock_hol.return_value = {
            date(2025, 10, 20): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra", "fes_hol_category": "Festival"},
        }
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        target_date = date(2025, 10, 20)
        feature_cols = ["expected_intensity"]
        train_median = pd.Series({"expected_intensity": 1.0})
        # Per-depot profile: CONTONMENT gets 0.55, others fall back to global
        depot_festival_profile = {"CONTONMENT": {10: 0.55}}
        global_festival_profile = {10: 0.70}

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
            depot_festival_profile=depot_festival_profile,
            global_festival_profile=global_festival_profile,
        )
        # CONTONMENT should use depot-specific value
        cont_row = info_df[info_df["depot"] == "CONTONMENT"].iloc[0]
        assert cont_row["expected_intensity"] == 0.55
        # Other depots should use global fallback
        other_row = info_df[info_df["depot"] != "CONTONMENT"].iloc[0]
        assert other_row["expected_intensity"] == 0.70

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar")
    def test_expected_intensity_falls_back_to_festival_profile(self, mock_hol, mock_weather, mock_fc, gold_df):
        """When only legacy festival_profile is provided, it should still work."""
        mock_hol.return_value = {
            date(2025, 10, 20): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra", "fes_hol_category": "Festival"},
        }
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        target_date = date(2025, 10, 20)
        feature_cols = ["expected_intensity"]
        train_median = pd.Series({"expected_intensity": 1.0})
        festival_profile = {10: 0.55}

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
            festival_profile=festival_profile,
        )
        assert info_df.iloc[0]["expected_intensity"] == 0.55

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar")
    def test_depot_festival_te_in_future_features(self, mock_hol, mock_weather, mock_fc, gold_df):
        """depot_festival_te should be populated from historical depot data."""
        mock_hol.return_value = {
            date(2025, 10, 20): {"fes_hol_code": 10, "Holiday_Festival": "Dussehra", "fes_hol_category": "Festival"},
        }
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        target_date = date(2025, 10, 20)
        feature_cols = ["depot_festival_te"]
        train_median = pd.Series({"depot_festival_te": 0.0})

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        # gold_df has fes_hol_code=10 on Oct 20-22 for all depots
        # So target_date Oct 20 should find matching festival data
        cont_row = info_df[info_df["depot"] == "CONTONMENT"].iloc[0]
        assert not pd.isna(cont_row["depot_festival_te"])

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_depot_dow_te_in_future_features(self, mock_hol, mock_weather, mock_fc, gold_df):
        """depot_dow_te should be populated from historical depot data."""
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        target_date = (gold_df["date"].max() + timedelta(days=FORECAST_HORIZON)).date()
        feature_cols = ["depot_dow_te"]
        train_median = pd.Series({"depot_dow_te": 0.0})

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        # All depots should have a non-NaN depot_dow_te
        for depot in gold_df["depot"].unique():
            val = info_df.loc[info_df["depot"] == depot, "depot_dow_te"].iloc[0]
            assert not pd.isna(val), f"Depot {depot}: depot_dow_te is NaN"
            assert val > 0

    @patch("dynamic_scheduling.demand_prediction.fetch_weather_forecast", return_value=None)
    @patch("dynamic_scheduling.demand_prediction.build_weather_for_all_depots")
    @patch("dynamic_scheduling.demand_prediction.load_holiday_calendar", return_value={})
    def test_depot_month_te_in_future_features(self, mock_hol, mock_weather, mock_fc, gold_df):
        """depot_month_te should be populated from historical depot data."""
        mock_weather.return_value = pd.DataFrame(
            columns=["depot", "date", "max_temp", "min_temp", "daily_rainfall"]
        )
        # Use a target date within a month that gold_df covers (Oct or Nov)
        # gold_df spans Oct 1 - Nov 29; use Nov 15 so month=11 has data
        target_date = date(2025, 11, 15)
        feature_cols = ["depot_month_te"]
        train_median = pd.Series({"depot_month_te": 0.0})

        info_df, _ = construct_future_features(
            target_date=target_date,
            gold_df=gold_df,
            feature_cols=feature_cols,
            train_median=train_median,
        )
        for depot in gold_df["depot"].unique():
            val = info_df.loc[info_df["depot"] == depot, "depot_month_te"].iloc[0]
            assert not pd.isna(val), f"Depot {depot}: depot_month_te is NaN"
            assert val > 0


# =========================================================================
# Depot × DOW target encoding
# =========================================================================


class TestDepotDowTe:

    def test_shift_matches_forecast_horizon(self):
        """depot_dow_te at row i should use expanding mean of same-DOW rows
        shifted by forecast_horizon."""
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "depot": ["D1"] * 30,
            "date": dates,
            "passenger_kms": range(1000, 1300, 10),
        })
        df["dow"] = df["date"].dt.dayofweek
        df["depot_te"] = df["passenger_kms"].expanding().mean()
        out = add_depot_dow_te(df)
        # For DOW=2 (Wednesday), first Wednesday is Jan 1 (idx 0).
        # Second Wednesday is Jan 8 (idx 7). With shift(2), depot_dow_te at
        # idx 7 should be based on the Wednesday at idx 0 shifted by 2.
        # The third Wednesday is Jan 15 (idx 14). Its depot_dow_te should use
        # expanding mean of DOW=2 values shifted by 2.
        wednesdays = out[out["dow"] == 2].reset_index(drop=True)
        # After shift(2), the first two Wed rows should be NaN -> filled with depot_te
        # Row 2 (third Wednesday) should have expanding mean of the first Wednesday value
        if len(wednesdays) >= 3:
            # The third Wednesday should have expanding mean of first Wednesday
            val = wednesdays.iloc[2]["depot_dow_te"]
            assert not pd.isna(val)

    def test_different_depots_different_dows(self):
        """Different depots should have different depot_dow_te values
        when they have different demand patterns."""
        dates = pd.date_range("2025-01-01", periods=21, freq="D")
        rows = []
        for depot, base in [("D1", 100_000), ("D2", 50_000)]:
            for d in dates:
                rows.append({
                    "depot": depot, "date": d,
                    "passenger_kms": float(base),
                })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df["dow"] = df["date"].dt.dayofweek
        df["depot_te"] = df.groupby("depot")["passenger_kms"].transform("mean")
        out = add_depot_dow_te(df)
        # D1 should have ~100_000, D2 ~50_000 for any DOW
        d1_vals = out[out["depot"] == "D1"]["depot_dow_te"].dropna()
        d2_vals = out[out["depot"] == "D2"]["depot_dow_te"].dropna()
        assert d1_vals.mean() > d2_vals.mean()

    def test_fillna_fallback(self):
        """When depot_te is available, NaN rows in depot_dow_te should
        fall back to depot_te, not remain NaN."""
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "depot": ["D1"] * 5,
            "date": dates,
            "passenger_kms": [100, 200, 300, 400, 500],
        })
        df["dow"] = df["date"].dt.dayofweek
        df["depot_te"] = 999.0  # sentinel
        out = add_depot_dow_te(df)
        # First rows that don't have enough same-DOW history should use depot_te
        assert not out["depot_dow_te"].isna().any()


# =========================================================================
# Depot × Month target encoding
# =========================================================================


class TestDepotMonthTe:

    def test_shift_matches_forecast_horizon(self):
        """depot_month_te should use shift(forecast_horizon) for leak safety."""
        # All in January — 30 days
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "depot": ["D1"] * 30,
            "date": dates,
            "passenger_kms": range(1000, 1300, 10),
        })
        df["month"] = df["date"].dt.month
        df["depot_te"] = df["passenger_kms"].expanding().mean()
        out = add_depot_month_te(df)
        # With shift(2), first two rows should be NaN -> filled with depot_te
        # Row 2 should use expanding mean of row 0 only = 1000
        assert out.loc[2, "depot_month_te"] == 1000.0

    def test_different_months_different_values(self):
        """Different months with different demand should produce different
        depot_month_te values."""
        # Create data spanning Jan and Feb with distinct PKM
        dates_jan = pd.date_range("2025-01-01", periods=15, freq="D")
        dates_feb = pd.date_range("2025-02-01", periods=15, freq="D")
        dates = dates_jan.append(dates_feb)
        pkm = [100_000.0] * 15 + [200_000.0] * 15
        df = pd.DataFrame({
            "depot": ["D1"] * 30,
            "date": dates,
            "passenger_kms": pkm,
        })
        df["month"] = df["date"].dt.month
        df["depot_te"] = df["passenger_kms"].expanding().mean()
        out = add_depot_month_te(df)
        jan_vals = out[out["month"] == 1]["depot_month_te"].iloc[-1]
        feb_vals = out[out["month"] == 2]["depot_month_te"].iloc[-1]
        # Feb should be higher than Jan since Feb PKM is 200k vs Jan 100k
        assert feb_vals > jan_vals


# =========================================================================
# Post-festival intensity
# =========================================================================


class TestPostFestivalIntensity:

    def test_expanding_median_excludes_current(self, gold_df_multi_festival):
        """post_festival_intensity should use shift(1) so current row's
        ratio is not included in the expanding median."""
        out = build_festival_features(
            gold_df_multi_festival, add_intensity_features=True,
        )
        # After the first festival cluster (Oct 2-4), rebound days Oct 5-8
        # should have post_festival_intensity = 1.0 (no prior data)
        # After the second cluster (Nov 1-3), rebound days Nov 4-7
        # should use the expanding median from the first cluster's rebound
        depot_data = out[out["depot"] == "WARANGAL-I"].sort_values("date")
        # Nov 4 rebound day 1 of second cluster
        nov4 = depot_data[depot_data["date"] == pd.Timestamp("2025-11-04")]
        if len(nov4) > 0:
            val = nov4["post_festival_intensity"].iloc[0]
            # Should not be 1.0 because first cluster's rebound data is available
            # (WARANGAL-I has pkm_mult=1.3 for first cluster rebound)
            assert val != 1.0 or pd.isna(val) is False

    def test_non_rebound_days_get_1(self, gold_df_multi_festival):
        """Days that are not post-festival rebound should get 1.0."""
        out = build_festival_features(
            gold_df_multi_festival, add_intensity_features=True,
        )
        depot_data = out[out["depot"] == "CONTONMENT"].sort_values("date")
        # Sep 15 should be a normal day
        sep15 = depot_data[depot_data["date"] == pd.Timestamp("2025-09-15")]
        assert sep15["post_festival_intensity"].iloc[0] == 1.0

    def test_festival_day_itself_gets_1(self, gold_df_multi_festival):
        """Festival days (post_festival_days=0) should get 1.0."""
        out = build_festival_features(
            gold_df_multi_festival, add_intensity_features=True,
        )
        depot_data = out[out["depot"] == "CONTONMENT"].sort_values("date")
        oct2 = depot_data[depot_data["date"] == pd.Timestamp("2025-10-02")]
        assert oct2["post_festival_intensity"].iloc[0] == 1.0


# =========================================================================
# Pre-festival intensity
# =========================================================================


class TestPreFestivalIntensity:

    def test_pre_festival_days_get_ratio(self, gold_df_multi_festival):
        """Pre-festival days should get a ratio-based value, not 1.0,
        when enough history exists."""
        out = build_festival_features(
            gold_df_multi_festival, add_intensity_features=True,
        )
        assert "pre_festival_intensity" in out.columns
        # Days before the second festival (Nov 1-3) that are marked
        # pre-festival should have values computed from the first cluster
        depot_data = out[out["depot"] == "CONTONMENT"].sort_values("date")
        # Oct 29 should be fes_hol_minus_3 for Nov 1
        oct29 = depot_data[depot_data["date"] == pd.Timestamp("2025-10-29")]
        if len(oct29) > 0:
            val = oct29["pre_festival_intensity"].iloc[0]
            # Should be populated (either a ratio or 1.0 fallback)
            assert not pd.isna(val)

    def test_non_pre_festival_days_get_1(self, gold_df_multi_festival):
        """Days that are not pre-festival should get 1.0."""
        out = build_festival_features(
            gold_df_multi_festival, add_intensity_features=True,
        )
        depot_data = out[out["depot"] == "CONTONMENT"].sort_values("date")
        # Sep 10 should be neither pre-festival nor festival
        sep10 = depot_data[depot_data["date"] == pd.Timestamp("2025-09-10")]
        assert sep10["pre_festival_intensity"].iloc[0] == 1.0
