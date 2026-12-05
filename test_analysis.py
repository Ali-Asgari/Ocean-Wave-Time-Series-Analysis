import numpy as np
import pandas as pd
import pytest
import main


@pytest.mark.parametrize("start,end,expected", [
    ("2018-01-01", "2023-01-01", [2, 3]),
    ("2018-01-01", "2022-12-31", [2]),
    ("2023-01-01", "2024-01-01", [4]),
    ("2024-01-01", "2025-01-01", []),
    ("2016-01-01", "2017-12-31", []),
])
def test_filter_dates(start, end, expected):
    dates = pd.to_datetime([
        "2017-12-31",
        "2018-01-01",
        "2022-12-31",
        "2023-01-01"
    ])
    df = pd.DataFrame({"wave": [1, 2, 3, 4]}, index=dates)
    result = main.filter_dates(df, start, end)
    assert result["wave"].tolist() == expected


@pytest.mark.parametrize("date,expected", [
    ("01/01/2018 00:00", "2018-01-01 00:00"),
    ("12/31/2022 23:00", "2022-12-31 23:00"),
])
def test_load_data(tmp_path, date, expected):
    path = tmp_path / "sample.csv"
    path.write_text(
        f"DATE,VCAR,\n{date},2.5,\n"
    )

    result = main.load_data(path)

    assert result.index[0] == pd.Timestamp(expected)
    assert result["VCAR"].iloc[0] == 2.5
    assert result.columns.tolist() == ["VCAR"]


@pytest.mark.parametrize(
    "values,min_count,expected_mean,expected_max,expected_count",
    [
        ([2.0, 4.0, 6.0], 3, 4.0, 6.0, 3),
        ([2.0, 4.0, None], 2, 3.0, 4.0, 2),
        ([2.0, 4.0, None], 3, None, None, 2),
        ([0.0, 0.0, 0.0], 3, 0.0, 0.0, 3),
        ([None, None, None], 1, None, None, 0),
    ],
)
def test_daily_wave_summary(
    values,
    min_count,
    expected_mean,
    expected_max,
    expected_count,
):
    dates = pd.to_datetime([
        "2020-01-01 01:00",
        "2020-01-01 02:00",
        "2020-01-01 03:00",
    ])
    df = pd.DataFrame({"wave": values}, index=dates, dtype=float)
    original = df.copy(deep=True)

    result = main.daily_wave_summary(df, "wave", min_count)

    assert len(result) == 1
    assert result.index[0] == pd.Timestamp("2020-01-01")
    assert result["count"].iloc[0] == expected_count

    if expected_mean is None:
        assert pd.isna(result["mean"].iloc[0])
        assert pd.isna(result["max"].iloc[0])
    else:
        assert result["mean"].iloc[0] == pytest.approx(expected_mean)
        assert result["max"].iloc[0] == pytest.approx(expected_max)

    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("values,days,min_days,expected", [
    ([2., 2., 2.], 3, 2, [np.nan, 2., 2.]),
    ([2., 4., 6.], 2, 2, [np.nan, 3., 5.]),
    ([2., np.nan, 6.], 3, 2, [np.nan, np.nan, 4.]),
    ([2., 4., np.nan], 3, 2, [np.nan, 3., np.nan]),
])
def test_moving_average(values, days, min_days, expected):
    series = pd.Series(values, index=pd.date_range("2018-01-01", periods=3))
    result = main.moving_average(series, days, min_days)
    np.testing.assert_allclose(result, expected, equal_nan=True)


@pytest.mark.parametrize("dates,values,expected", [
    # Both values are inside
    (["2018-01-01", "2018-01-20"], [2., 6.], [np.nan, 4.]),
    # January 1 is excluded
    (["2018-01-01", "2018-01-20", "2018-01-31"],
     [2., 6., 10.], [np.nan, 4., 8.]),
    # After a long gap, two new values allow averaging again
    (["2018-01-01", "2018-03-01", "2018-03-02"],
     [2., 6., 10.], [np.nan, np.nan, 8.]),
])
def test_moving_average_long_gap(dates, values, expected):
    series = pd.Series(values, index=pd.to_datetime(dates))
    result = main.moving_average(series, days=30, min_days=2)
    np.testing.assert_allclose(result, expected, equal_nan=True)


@pytest.mark.parametrize("dates,values,min_days,expected", [
    (["2018-01-01", "2018-01-02", "2018-01-03"],
     [2., 4., np.nan], 1, [3.]),

    (["2018-01-01", "2018-01-02", "2018-01-03"],
     [2., 4., np.nan], 2, [3.]),

    (["2018-01-01", "2018-01-02", "2018-01-03"],
     [2., 4., np.nan], 3, [np.nan]),

    # February has no measurements.
    (["2018-01-01", "2018-03-01"],
     [2., 6.], 1, [2., np.nan, 6.]),
])
def test_monthly_average(dates, values, min_days, expected):
    daily = pd.Series(values, index=pd.to_datetime(dates))
    result = main.monthly_average(daily, min_days)
    np.testing.assert_allclose(result, expected, equal_nan=True)


@pytest.mark.parametrize("values,expected", [
    ([0., 10., 20.], [0., 10., 20.]),
    ([-18.2, -2.7, -2.6], [np.nan, np.nan, -2.6]),
    ([np.nan, -2.5, 15.], [np.nan, -2.5, 15.]),
])
def test_screen_temperature(values, expected):
    series = pd.Series(values)
    original = series.copy()
    result = main.screen_temperature(series)
    np.testing.assert_allclose(result, expected, equal_nan=True)
    pd.testing.assert_series_equal(series, original)


def test_screen_temperature_custom_lower():
    result = main.screen_temperature(pd.Series([-1., 0., 38.2]), lower=0.)
    np.testing.assert_allclose(result, [np.nan, 0., 38.2], equal_nan=True)


def test_pair_temperature_wave():
    df = pd.DataFrame({
        "Q_FLAG": [1, 1, 1, 0, 1],
        "SSTP": [10., -18.2, 38.2, 15., 12.],
        "VCAR": [2., 3., 4., 5., np.nan]
    }, index=pd.date_range("2018-01-01", periods=5))
    original = df.copy(deep=True)
    expected = pd.DataFrame({"temperature": [10., 38.2], "wave": [2., 4.]},
                            index=df.index[[0, 2]])
    pd.testing.assert_frame_equal(main.pair_temperature_wave(df), expected)
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("x,y,expected_slope,expected_intercept", [
    ([0, 1, 2], [1, 3, 5], 2., 1.),
    ([0, 1, 2], [5, 3, 1], -2., 5.),
    ([0, 1, 2], [0, 0.5, 1], 0.5, 0.),
])
def test_linear_regression(x, y, expected_slope, expected_intercept):
    result = main.linear_regression(x, y)
    assert result["slope"] == pytest.approx(expected_slope)
    assert result["intercept"] == pytest.approx(expected_intercept, abs=1e-12)
    assert result["r2"] == pytest.approx(1.)


@pytest.mark.parametrize("min_observations,min_days,expected", [
    (1, 2, [[12., 3.]]),
    (2, 2, [[np.nan, np.nan]]),
    (1, 3, [[np.nan, np.nan]]),
])
def test_paired_monthly_summary(min_observations, min_days, expected):
    paired = pd.DataFrame({
        "temperature": [10., 14.], "wave": [2., 4.]},
        index=pd.to_datetime(["2018-01-01", "2018-01-02"]))
    monthly, coverage = main.paired_monthly_summary(
        paired,
        min_observations,
        min_days
    )
    np.testing.assert_allclose(monthly.to_numpy(), expected, equal_nan=True)
    assert coverage.iloc[0] == (2 if min_observations == 1 else 0)


def test_paired_monthly_missing_month():
    paired = pd.DataFrame({"temperature": [10., 14.], "wave": [2., 4.]},
                          index=pd.to_datetime(["2018-01-01", "2018-03-01"]))
    monthly, coverage = main.paired_monthly_summary(paired, 1, 1)
    np.testing.assert_allclose(
        monthly.to_numpy(),
        [[10., 2.], [np.nan, np.nan], [14., 4.]], equal_nan=True
    )
    assert coverage.tolist() == [1, 0, 1]


@pytest.mark.parametrize("values,expected_slope", [
    ([1., 3., 5.], 2.),
    ([5., 3., 1.], -2.),
    ([4., 4., 4.], 0.),
])
def test_time_regression(values, expected_slope):
    dates = (
        pd.Timestamp("2018-01-01")
        + pd.to_timedelta([0, 365.25, 730.5], unit="D")
    )
    result, fitted = main.time_regression(pd.Series(values, index=dates))
    assert result["slope"] == pytest.approx(expected_slope, abs=1e-12)
    np.testing.assert_allclose(fitted, values)
