# Teacher and student PatchTST forecasts for Anand Vihar

The student predicts PM2.5 one hour ahead using only PM2.5 history. The teacher forecasts PM10, NO, NO2, NOx, NH3, SO2, CO, ozone, benzene and toluene. Both can run independently.

## PM2.5 results

The test covers 5,507 observed hourly targets from January through August 2026. Errors are in µg/m³. Bias is forecast minus observation.

| Forecast | MAE | RMSE | Bias | R² |
|---|---:|---:|---:|---:|
| Last observed value | 21.859 | 33.449 | +0.054 | 0.8435 |
| Same student without guidance | 19.480 | 30.000 | +2.542 | 0.8741 |
| Student with guidance | 19.068 | 29.798 | -0.429 | 0.8758 |

Guidance reduced RMSE by 0.67% versus the control and 10.92% versus persistence. One seed and one station provide limited evidence for the small difference between students. Earlier tree models used a different test period. Team daily and longer forecasts have different horizons.

## How knowledge transfers

Each channel uses six consecutive eight-hour patches from the preceding 48 hours, learned positions and shared temporal attention. The teacher processes channels independently and predicts changes from the last value for the ten non-PM2.5 channels. It has two encoder layers of width 24. The PM2.5 student uses one layer of width 16. Both use four heads and dropout of 0.1.

The frozen teacher produces ten standardized forecasts on training windows. The student predicts the PM2.5 change and learns to approximate those ten forecasts through auxiliary outputs. Its loss adds 0.15 times the auxiliary smooth L1 loss to the supervised PM2.5 smooth L1 loss. Only the PM2.5 output is used at inference. The control uses the same initialization and architecture with no auxiliary loss. The source lacks weather measurements, so this experiment omits the meteorological gate and uses all ten auxiliary targets without feature selection.

Training targets cover January through October 2025. November and December select checkpoints by standardized validation RMSE. AdamW uses learning rate 0.002, batch size 256, seed 42, up to 15 epochs and patience 3. The teacher masks missing labels per channel. Inputs carry observations forward with training means for initial gaps. Scaling uses only the fitting period. Forecasts update each hour with available observations. Long gaps can leave stale inputs.

## Run from this directory with Python 3.12

Use the [station CSV](../data/README.md) matching the [manifest](../../data/manifest.json). Keep the source data local.

~~~sh
python -m pip install -r requirements.txt
python predict.py history.csv
python predict.py station.csv --all
python verify.py station.csv
python model.py station.csv
~~~

Prediction accepts at least 48 consecutive hourly rows with the original Timestamp and PM2.5 headers. Use the full station schema for all outputs. Supply earlier history for forward filling when possible. Verification checks errors against source readings and replays three test hours. Training replaces checkpoints and results. [Forecasts](forecasts.csv) use target timestamps. [Metrics](metrics.json) include parameter counts, elapsed fitting times and batched test inference times in seconds.

## Teacher results

Units follow each source column.

| Pollutant | Observed hours | MAE | RMSE | Bias | R² |
|---|---:|---:|---:|---:|---:|
| PM10 (µg/m³) | 5479 | 52.445 | 79.176 | +3.463 | 0.7548 |
| NO (µg/m³) | 5520 | 13.857 | 25.566 | +1.692 | 0.7974 |
| NO2 (µg/m³) | 5569 | 8.510 | 14.237 | +0.946 | 0.7616 |
| NOx (ppb) | 5604 | 14.087 | 24.861 | +1.730 | 0.8047 |
| NH3 (µg/m³) | 5599 | 4.134 | 8.903 | +0.616 | 0.7017 |
| SO2 (µg/m³) | 5586 | 3.088 | 5.453 | +0.495 | 0.7244 |
| CO (mg/m³) | 5583 | 0.245 | 0.431 | +0.030 | 0.8444 |
| Ozone (µg/m³) | 5521 | 4.724 | 18.500 | +0.267 | 0.1597 |
| Benzene (µg/m³) | 5581 | 0.535 | 1.066 | +0.120 | 0.8050 |
| Toluene (µg/m³) | 5581 | 4.105 | 6.366 | +0.678 | 0.8835 |
