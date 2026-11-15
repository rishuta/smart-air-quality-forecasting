# Project demonstration

This demonstration presents the saved results of **Multi-Pollutant Time-Series Forecasting and Air Quality Index Classification for Smart Air Quality Monitoring** for Anand Vihar, Delhi.

## What is demonstrated

- Explore LSTM and GRU predictions for all 11 pollutants: PM2.5, PM10, NO, NO2, NOx, NH3, SO2, CO, Ozone, Benzene and Toluene.
- Select six input-to-forecast configurations: hourly → daily, daily → daily, daily → weekly, weekly → weekly, weekly → monthly and monthly → monthly.
- Compare predicted and observed concentrations on a chart and in a table.
- Inspect MAE, RMSE and the number of valid observed periods for each selection.
- Download the selected predictions as a CSV.
- Review the separate Random Forest and XGBoost hourly PM2.5 benchmark.

## Open the interactive page

The complete page is included in [`docs/demonstration/index.html`](demonstration/index.html). GitHub's file viewer displays its source; to interact with it, download or clone this repository and open that file in a browser. No installation, server or API key is required. Keep `app.js` and `data.js` beside the HTML file.

Alternatively, from the repository root:

```sh
python3 -m http.server 8000
```

Then open <http://localhost:8000/docs/demonstration/>.

## Demonstration walkthrough

1. Start with **LSTM**, **PM2.5**, and **hourly → daily**.
2. Compare the dark observed line with the light predicted line. This selection has **228 valid observed periods**, **MAE 27.94**, and **RMSE 40.67**.
3. Switch to **GRU** to inspect the same forecasting task with another recurrent model.
4. Change the pollutant and forecast configuration. Both the chart and the error metrics update.
5. Expand **View forecast values** to inspect individual period averages and signed errors (predicted minus actual). Missing observations are explicitly marked and excluded from error metrics.
6. Select **Download selection** to export the displayed series.

## Dataset and evaluation

The dataset contains 14,592 hourly observations across 11 pollutants from January 2025 to August 2026. The recurrent models train and validate on 2025 and test on 2026. Observed period averages require at least 75% hourly coverage. Monthly findings are exploratory because only one training year is available.

The explorer uses the repository's saved prediction files. Concentrations remain in the source dataset's pollutant units; the display copy is rounded to three decimal places. MAE and RMSE are calculated from valid observed/predicted pairs in that copy.

## Separate hourly PM2.5 benchmark

These models use a separate 70/15/15 chronological evaluation with 2,050 test targets. Errors are in µg/m³.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 15.364 | 22.325 | 0.7016 |
| Random Forest | 14.945 | 21.808 | 0.7152 |
| XGBoost | 15.315 | 21.740 | 0.7170 |

These scores are **not directly comparable** with the recurrent models' daily, weekly and monthly results. See [Rishi's evaluation](../rishi/reports/RESULTS.md) for the partitions and limitations.

## Implementation status

This page demonstrates historical saved forecasts. It does not fetch current readings, run model inference in the browser, or classify AQI. AQI classification and live forecasting deployment are future stages.

## Source results and reports

- [LSTM predictions](../members/rishuta/lstm/results/predictions_2026.csv) and [report](../members/rishuta/lstm/LSTM_Report.pdf)
- [GRU predictions](../members/rishuta/gru/results/predictions_2026.csv) and [report](../members/rishuta/gru/GRU_Report.pdf)
- [LSTM/GRU comparison report](../members/rishuta/comparison/Comparison_Report.pdf)
- [Demonstration data provenance](demonstration/provenance.json)
