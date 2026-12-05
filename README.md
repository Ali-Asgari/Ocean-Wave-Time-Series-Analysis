# Ocean Wave Time-Series Analysis

This project analyzes long-term ocean-wave and sea-surface-temperature observations from Fisheries and Oceans Canada (DFO) buoy stations. It compares raw measurements with quality-flagged and summarized data, then uses simple descriptive trends to explore seasonal and long-term patterns.

## Project goals

- Plot significant wave height over time.
- Compare the two wave-height fields, `VCAR` and `VWH$`.
- Summarize measurements by day, month, and season.
- Examine sea-surface-temperature patterns without an arbitrary upper-temperature cutoff.
- Describe relationships between temperature and wave height.
- Keep the analysis reproducible with unit tests.

## Data

The repository contains two DFO station files: `c44137.csv` (C44137) and `c46205.csv` (C46205). The active station is selected near the top of `main.py`; the current configuration uses C46205 from January 1, 1990 through January 1, 2023, with an exclusive end date.

The CSV files were obtained from the official DFO Marine Environmental Data Service (MEDS) station download pages:

- [DFO MEDS wave data for station C44137](https://www.meds-sdmm.dfo-mpo.gc.ca/isdm-gdsi/waves-vagues/data-donnees/data-donnees-eng.asp?medsid=C44137)
- [DFO MEDS wave data for station C46205](https://www.meds-sdmm.dfo-mpo.gc.ca/isdm-gdsi/waves-vagues/data-donnees/data-donnees-eng.asp?medsid=C46205)

Important variables:

- `VCAR`: characteristic significant wave height calculated by MEDS, in metres.
- `VWH$`: characteristic significant wave height reported by the buoy, in metres.
- `SSTP`: sea-surface temperature, in degrees Celsius.
- `Q_FLAG`: quality-control flag supplied with the observations.

See the [DFO MEDS wave data format](https://www.meds-sdmm.dfo-mpo.gc.ca/isdm-gdsi/waves-vagues/formats-eng.html#CSV) documentation for column definitions.

## Processing approach

1. Read the CSV, remove empty `Unnamed:` columns, and parse `DATE` as a sorted time index.
2. Select the study period.
3. Keep all flags for comparison plots and use `Q_FLAG == 1` for the main summaries and regressions.
4. Apply the documented lower temperature screening limit of `-2.6 °C`; high temperatures are retained for review rather than removed by an arbitrary upper bound.
5. Calculate daily summaries, monthly means, 30-day moving averages, and seasonal groups.
6. Fit descriptive linear regressions.
7. Plot the seasonal temperature-wave pattern with a curved Winter → Spring → Summer → Autumn → Winter progression, showing the rotation of seasonal mean points through the figure.

## Outputs

Run the program to write figures and CSV summaries under `results/<station>/`, including raw/processed wave-height plots, daily means, moving averages, temperature trends, seasonal temperature-wave scatter plots, regression summaries, and exported daily/monthly tables. Curved seasonal arrows show the rotational pattern of wave height and temperature across the seasons.

Example seasonal temperature-wave figure for C46205:

<img src="results/c46205/temperature_wave_monthly.png" alt="C46205 seasonal temperature-wave relationship" width="650">

## Installation and use

```text
python -m pip install -r requirements.txt
python main.py                 # Uses c44137.csv by default
python main.py c44137.csv      # Analyze station C44137
python main.py c46205.csv      # Analyze station C46205
```

The dataset argument is optional. The program derives the station name from the selected filename and writes outputs to the matching folder, such as `results/c44137/` or `results/c46205/`.

## Tests

```text
python -m pytest -q
```

The tests cover date filtering, CSV loading, temperature screening, daily/monthly summaries, moving averages, paired temperature-wave data, and regression calculations.

## Interpretation limits

Winter wave heights can be larger because of stronger winds, longer fetch, longer storm duration, and swell—not simply because temperature is lower. Temperature is an environmental indicator, not proof that warming causes a particular wave response. Small R² values also indicate that a single straight line explains little of the observed variation.

