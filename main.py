import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
START = "1990-01-01"
END = "2023-01-01"


def filter_dates(df, start, end):
    if pd.Timestamp(end) <= pd.Timestamp(start):
        raise ValueError('End date must follow start date')
    return df.loc[(df.index >= start) & (df.index < end)].copy()


def load_data(path):
    df = pd.read_csv(path)

    # Remove empty columns created by the CSV header.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    # Convert the DATE column
    df["DATE"] = pd.to_datetime(
        df["DATE"],
        format="%m/%d/%Y %H:%M"
    )

    # Use DATE as the index
    df = df.set_index("DATE").sort_index()

    return df


def daily_wave_summary(df, column, min_count=10):
    if min_count < 1:
        raise ValueError("min_count must be at least 1")

    daily = df[column].resample("D").agg(
        ["mean", "max", "count"]
    )

    daily.loc[
        daily["count"] < min_count,
        ["mean", "max"]
    ] = float("nan")

    return daily


def moving_average(df, days=30, min_days=20):
    if not 1 <= min_days <= days:
        raise ValueError("Require 1 <= min_days <= days")
    df = df.sort_index()
    smooth = df.rolling(f"{days}D", min_periods=min_days).mean()
    return smooth.where(df.notna())


def monthly_average(df, min_days=20):
    if min_days < 1:
        raise ValueError("min_days must be positive")
    summary = df.resample("MS").agg(["mean", "count"])
    return summary["mean"].where(summary["count"] >= min_days)


def screen_temperature(df, lower=-2.6):
    return df.where(df >= lower)


def pair_temperature_wave(df):
    selected = df.loc[df["Q_FLAG"].eq(1)]
    return pd.DataFrame({
        "temperature": screen_temperature(selected["SSTP"]),
        "wave": selected["VCAR"]
    }).dropna()


def linear_regression(x, y):
    x, y = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError('x and y must be equal-length one-dimensional arrays')
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = (x[keep], y[keep])
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError('Need at least three valid pairs and varying x')
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - fitted) ** 2) / total if total > 0 else np.nan
    return {
        'slope': float(slope),
        'intercept': float(intercept),
        'r2': float(r2),
        'n': len(x)
    }


def paired_monthly_summary(paired, min_observations=5, min_days=20):
    daily = pd.DataFrame({
        column: daily_wave_summary(
            paired,
            column,
            min_count=min_observations)["mean"]
        for column in ["temperature", "wave"]
    })
    monthly = pd.DataFrame({
        column: monthly_average(daily[column], min_days=min_days)
        for column in daily.columns
    })
    coverage = daily["wave"].resample("MS").count().rename("paired_days")
    return monthly, coverage


def time_regression(series):
    series = series.sort_index()
    if series.empty:
        raise ValueError('Empty series')
    elapsed_years = (
        (series.index - series.index.min()).total_seconds()
        / (365.25 * 86400)
    )
    result = linear_regression(elapsed_years, series.to_numpy())
    fitted = pd.Series(
        result['intercept'] + result['slope'] * elapsed_years,
        index=series.index
    )
    return (result, fitted)


def plot_time_trend(monthly, column, unit, filename):
    series = monthly[column]
    display = series.resample("MS").asfreq()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(display.index, display, "o-", markersize=2, linewidth=0.6,
            label="Paired monthly means")
    try:
        result, fitted = time_regression(series)
    except ValueError as error:
        result = {"status": str(error)}
        ax.set_title(f"{STATION} {column}: insufficient data")
    else:
        ax.plot(
            fitted.index, fitted,
            "--", color="black",
            label="Descriptive fit"
        )
        ax.set_title(
            f"{STATION} {column}: slope={result['slope']:.4f} {unit}/year; "
            f"R2={result['r2']:.3f}; n={result['n']}")
    ax.set(xlabel="Date", ylabel=f"{column} ({unit})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{filename}.png", dpi=200, bbox_inches="tight")
    fig.savefig(RESULTS_DIR / f"{filename}.pdf", bbox_inches="tight")
    return result


def main():
    global STATION, DATA_FILE, RESULTS_DIR

    parser = argparse.ArgumentParser(
        description="Analyze a DFO ocean-wave dataset."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="c44137.csv",
        help="CSV dataset to analyze (default: c44137.csv)",
    )
    DATA_FILE = Path(parser.parse_args().dataset)
    if not DATA_FILE.is_absolute():
        DATA_FILE = PROJECT_DIR / DATA_FILE
    STATION = DATA_FILE.stem.upper()
    RESULTS_DIR = PROJECT_DIR / "results" / STATION.lower()

    # Load the selected station and keep its outputs separate.
    df = load_data(DATA_FILE)
    if not df["STN_ID"].eq(STATION).all():
        raise ValueError(f"Expected only station {STATION}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Station:", STATION)
    print("Source:", DATA_FILE)

    # Select a period
    df = filter_dates(df, START, END)

    print('Rows:', len(df))
    print('Dates:', df.index.min(), 'to', df.index.max())
    print('Columns:', df.columns.tolist())
    # Columns = ['STN_ID', 'Q_FLAG', 'LATITUDE', 'LONGITUDE', 'DEPTH', 'VCAR',
    #             'VTPK', 'VWH$', 'VCMX', 'VTP$', 'WDIR', 'WSPD', 'WSS$',
    #             'GSPD', 'WDIR.1', 'WSPD.1', 'WSS$.1', 'GSPD.1', 'ATMS',
    #             'ATMS.1', 'DRYT', 'SSTP']

    # 0    Blank - No quality control (QC) has been performed
    # 1    Good - QC has been performed: record appears correct
    # 3    Doubtful - QC has been performed: record appears doubtful
    # 4    Erroneous - QC has been performed: record appears erroneous
    # 5    Changes - The record has been changed as a result of QC
    # 6    Acceptable - QC has been performed: record seems
    # inconsistent with other records
    # 7    Off Position - There is a problem with the buoy position or mooring.
    #  Data may still be useful.
    # 8    Reserved
    # 9    Reserved - indicates missing elements
    print('Flags:', df['Q_FLAG'].value_counts(dropna=False).to_dict())

    # VCAR: Characteristic significant wave height
    #   (calculated by MEDS) (m)
    # SSTP: Sea surface temperature (°C)
    # WSPD: Horizontal wind speed (m/s)
    print(df[['VCAR', 'SSTP', 'WSPD']].describe())

    print("\nLargest wave-height measurements:")
    print(
        df.nlargest(10, "VCAR")[["VCAR", "VWH$", "Q_FLAG"]]
    )

    print("\nLowest sea temperatures:")
    print(df.nsmallest(10, "SSTP")[["SSTP", "Q_FLAG"]])

    print("\nHighest sea temperatures:")
    print(df.nlargest(10, "SSTP")[["SSTP", "Q_FLAG"]])

    print("\nLowest wind speeds:")
    print(df.nsmallest(10, "WSPD")[["WSPD", "WSPD.1", "Q_FLAG"]])

    print("\nHighest wind speeds:")
    print(df.nlargest(10, "WSPD")[["WSPD", "WSPD.1", "Q_FLAG"]])

    print("\nMissing wind-speed measurements:")
    print(df[["WSPD", "WSPD.1"]].isna().sum())

    # Count missing measurements
    print("\nMissing measurements:")
    print(df[["VCAR", "SSTP", "WSPD"]].isna().sum())

    flag_1_df = df.loc[df["Q_FLAG"] == 1]

    print("\nLargest wave heights with Q_FLAG = 1:")
    print(flag_1_df.nlargest(10, "VCAR")[["VCAR", "VWH$", "Q_FLAG"]])

    print("\nLowest temperatures with Q_FLAG = 1:")
    print(flag_1_df.nsmallest(10, "SSTP")[["SSTP", "Q_FLAG"]])

    coverage = pd.DataFrame({
        "all_records": df.groupby(df.index.year).size(),
        "flag_1_records": flag_1_df.groupby(flag_1_df.index.year).size()
    }).fillna(0).astype(int)
    print("\nYearly record counts before and after flag-1 filtering:")
    print(coverage)

    flag_counts = pd.crosstab(df.index.year, df["Q_FLAG"])

    print("\nQuality flags by year:")
    print(flag_counts)

    # Compare the two wave-height columns.
    print("\nWave-height summary:")
    print(df[["VCAR", "VWH$"]].describe())

    print("\nLargest buoy-reported wave heights:")
    print(
        df.nlargest(10, "VWH$")[["VCAR", "VWH$", "Q_FLAG"]]
    )

    print("\nSmallest buoy-reported wave heights:")
    print(
        df.nsmallest(10, "VWH$")[["VCAR", "VWH$", "Q_FLAG"]]
    )

    # Check availability and range of buoy-reported heights by year.
    yearly_wave = df.groupby(df.index.year)["VWH$"].agg(
        ["size", "count", "min", "max"]
    )
    yearly_wave["missing"] = (
        yearly_wave["size"] - yearly_wave["count"]
    )

    print("\nBuoy-reported wave heights by year:")
    print(yearly_wave.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].boxplot(
        [
            flag_1_df["VCAR"].dropna(),
            flag_1_df["VWH$"].dropna()
        ]
    )
    axes[0].set_xticks([1, 2], ["VCAR", "VWH$"])
    axes[0].set_title("Wave height: Q_FLAG = 1")
    axes[0].set_ylabel("Wave height (m)")

    axes[1].boxplot(
        [
            flag_1_df["WSPD"].dropna(),
            flag_1_df["WSPD.1"].dropna()
        ]
    )
    axes[1].set_xticks([1, 2], ["WSPD", "WSPD.1"])
    axes[1].set_title("Wind speed: Q_FLAG = 1 records")
    axes[1].set_ylabel("Wind speed (m/s)")

    plt.tight_layout()
    # plt.show()

    daily_wave = daily_wave_summary(flag_1_df, "VCAR", min_count=5)
    print("\nDaily wave summary:")
    print(daily_wave.head())
    print("Days with a valid mean:", daily_wave["mean"].notna().sum())

    zoom_max = max(
        1.0,
        flag_1_df[["VCAR", "VWH$"]].max().max() * 1.1
    )
    other_flags = df.loc[df["Q_FLAG"] != 1]

    for column, filename in [
        ("VCAR", "wave_height_time_series"),
        ("VWH$", "wave_height_vwh_time_series"),
    ]:
        daily_wave = daily_wave_summary(
            flag_1_df, column, min_count=5
        )
        monthly_wave = monthly_average(
            daily_wave["mean"], min_days=20
        )

        print(f"\n{column} monthly mean wave heights:")
        print(monthly_wave.head())
        print("Months with enough data:", monthly_wave.notna().sum())

        print(f"\n{column} daily wave summary:")
        print(daily_wave.head())
        print("Days with a valid mean:", daily_wave["mean"].notna().sum())

        fig, axes = plt.subplots(
            3, 1, figsize=(13, 11), sharex=True
        )
        fig.suptitle(
            f"{STATION} {column}: all flags versus flag-1 processing"
        )

        for ax in axes[:2]:
            ax.plot(
                other_flags.index, other_flags[column], ".",
                color="0.45", markersize=1.5, alpha=0.45,
                label="Other flags (including 0)"
            )
            ax.plot(
                flag_1_df.index, flag_1_df[column], ".",
                color="tab:blue", markersize=1.2, alpha=0.35,
                label="Q_FLAG = 1"
            )

        axes[0].set_title(
            f"A. All {len(df):,} records - full numerical range",
            loc="left"
        )

        # Count values outside the zoom without removing them.
        outside_zoom = (
            (df[column] < 0) | (df[column] > zoom_max)
        ).sum()

        axes[1].set_ylim(0, zoom_max)
        axes[1].set_title(
            f"B. All flags - zoomed; {outside_zoom:,}"
            f" values outside this view",
            loc="left"
        )

        axes[2].plot(
            flag_1_df.index, flag_1_df[column], ".",
            color="tab:blue", markersize=1.2, alpha=0.3,
            label="Q_FLAG = 1 observations"
        )
        axes[2].plot(
            daily_wave.index, daily_wave["mean"],
            color="orange", linewidth=0.7,
            label="Daily mean: at least 5 valid observations"
        )
        smooth = moving_average(
            daily_wave["mean"], days=30, min_days=20
        )
        axes[2].plot(
            smooth.index,
            smooth,
            color="black",
            linewidth=1.2,
            label="30-day mean: at least 20 valid days"
        )

        axes[2].set_ylim(0, zoom_max)
        axes[2].set_title(
            f"C. Flag-1 subset ({len(flag_1_df):,} records) and daily means",
            loc="left"
        )
        axes[2].set_xlabel("Date (UTC)")

        for ax in axes:
            ax.set_ylabel(f"{column} (m)")
            ax.set_xlim(
                pd.Timestamp(START),
                pd.Timestamp(END)
            )
            ax.grid(axis="y", alpha=0.2)
            ax.legend(loc="upper left", fontsize=8, markerscale=4)

        fig.text(
            0.5, 0.01,
            "Panels B and C share a vertical scale. Gaps remain missing; "
            "flag selection is not complete measurement validation.",
            ha="center", fontsize=9
        )
        fig.tight_layout(rect=(0, 0.035, 1, 0.96))
        fig.savefig(
            RESULTS_DIR / f"{filename}.pdf",
            dpi=200,
            bbox_inches="tight"
        )
        fig.savefig(
            RESULTS_DIR / f"{filename}.png",
            dpi=200,
            bbox_inches="tight"
        )
    # plt.show()

    print("\nTemperature summary with Q_FLAG = 1:")
    print(flag_1_df["SSTP"].describe())

    print("\nHighest temperatures with Q_FLAG = 1:")
    print(
        flag_1_df.nlargest(10, "SSTP")[["SSTP", "Q_FLAG"]]
    )

    print("\nTemperature availability by year:")
    yearly_temperature = (
        flag_1_df.groupby(flag_1_df.index.year)["SSTP"]
        .agg(["count", "min", "max"])
    )
    print(yearly_temperature.to_string())

    temperature = screen_temperature(flag_1_df["SSTP"])
    excluded = (flag_1_df["SSTP"].notna() & temperature.isna()).sum()
    print("\nSSTP values below -2.6 C excluded:", excluded)
    print("Temperature after lower-bound screening:")
    print(temperature.describe())

    # Inspect this station's flag-1 temperature extremes.
    for date in sorted({flag_1_df["SSTP"].idxmin().normalize(),
                        flag_1_df["SSTP"].idxmax().normalize()}):
        start = pd.Timestamp(date) - pd.Timedelta(days=1)
        end = pd.Timestamp(date) + pd.Timedelta(days=2)

        nearby = df.loc[
            (df.index >= start) & (df.index < end)
        ]

        print(f"\nMeasurements around {date}:")
        print(nearby[["SSTP", "DRYT", "VCAR", "Q_FLAG"]].to_string())

    paired = pair_temperature_wave(df)
    print("Paired measurements:", len(paired))
    print(paired.head())

    monthly_pairs, paired_days = paired_monthly_summary(paired)
    regression_data = monthly_pairs.dropna()
    print("Common months for all regressions:", len(regression_data))
    print("First and last month:", regression_data.index.min(),
          regression_data.index.max())
    print("Qualifying months by year:")
    print(regression_data.groupby(regression_data.index.year).size())

    temperature_trend = plot_time_trend(
        regression_data, "temperature", "degrees C", "temperature_time_trend"
    )
    print("Temperature time trend:", temperature_trend)

    wave_trend = plot_time_trend(
        regression_data, "wave", "m", "wave_time_trend"
    )
    print("Wave-height time trend:", wave_trend)

    fig, ax = plt.subplots(figsize=(8, 5))
    # Winter=0, Spring=1, Summer=2, Autumn=3
    seasons = (regression_data.index.month % 12) // 3

    for number, name, color in [
        (0, "Winter", "tab:blue"),
        (1, "Spring", "tab:green"),
        (2, "Summer", "tab:red"),
        (3, "Autumn", "tab:orange")
    ]:
        selected = regression_data.loc[seasons == number]
        ax.scatter(
            selected["temperature"], selected["wave"],
            color=color, label=name, alpha=0.7
        )

    seasonal_centers = (
        regression_data.assign(season=seasons)
        .groupby("season")[["temperature", "wave"]]
        .mean()
    )

    arrow_color = "deeppink"

    for start, end, curvature in [
        (0, 1, 0.25),    # Winter -> Spring
        (1, 2, 0.20),    # Spring -> Summer
        (2, 3, 0.20),    # Summer -> Autumn
        (3, 0, 0.55),    # Autumn -> Winter
    ]:
        start_point = seasonal_centers.loc[start]
        end_point = seasonal_centers.loc[end]

        ax.annotate(
            "",
            xy=(end_point["temperature"], end_point["wave"]),
            xytext=(start_point["temperature"], start_point["wave"]),
            arrowprops={
                "arrowstyle": "-|>,head_length=1.1,head_width=1.1",
                "connectionstyle": f"arc3,rad={curvature}",
                "color": arrow_color,
                "linewidth": 6,
                "alpha": 0.9,
                "shrinkA": 8,
                "shrinkB": 8,
            },
            zorder=6,
        )

    ax.plot(
        [],
        [],
        color=arrow_color,
        linewidth=6,
        alpha=0.9,
        label="Seasonal progression"
    )
    try:
        association_result = linear_regression(
            regression_data["temperature"], regression_data["wave"]
        )
    except ValueError as error:
        association_result = {"status": str(error)}
        ax.set_title("Insufficient paired data or temperature variation")
    else:
        x = np.sort(regression_data["temperature"].to_numpy())
        ax.plot(
            x,
            association_result["intercept"] + association_result["slope"] * x,
            color="black", label="Descriptive linear fit"
        )
        ax.set_title(
            f"{STATION}: slope={association_result['slope']:.4f} m/degree C; "
            f"R2={association_result['r2']:.3f}; n={association_result['n']}"
        )
        ax.legend()
    ax.set(xlabel="Monthly SSTP (degrees C)", ylabel="Monthly VCAR (m)")
    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / "temperature_wave_monthly.png",
        dpi=200,
        bbox_inches="tight"
    )
    fig.savefig(
        RESULTS_DIR / "temperature_wave_monthly.pdf",
        bbox_inches="tight"
    )
    print("Temperature-wave association:", association_result)

    monthly_pairs.to_csv(
        RESULTS_DIR / "paired_monthly_all.csv",
        index_label="month"
    )
    regression_data.to_csv(
        RESULTS_DIR / "regression_months.csv",
        index_label="month"
    )
    paired_days.to_csv(
        RESULTS_DIR / "paired_daily_coverage.csv",
        index_label="month"
    )
    results = pd.DataFrame([
        {"analysis": "temperature_over_time", "slope_unit": "degrees C/year",
         **temperature_trend},
        {"analysis": "wave_over_time", "slope_unit": "m/year", **wave_trend},
        {"analysis": "temperature_vs_wave", "slope_unit": "m/degree C",
         **association_result}
    ])
    results["station"] = STATION
    results["source_file"] = DATA_FILE.name
    results["first_month"] = regression_data.index.min()
    results["last_month"] = regression_data.index.max()
    results["requested_start"] = START
    results["requested_end_exclusive"] = END
    results.to_csv(RESULTS_DIR / "regression_results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
