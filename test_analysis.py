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
    dates = pd.to_datetime([ "2017-12-31", "2018-01-01", "2022-12-31", "2023-01-01"])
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
def test_daily_wave_summary(values, min_count, expected_mean, expected_max, expected_count):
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