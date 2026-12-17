# Daily PM benchmark

Install the dependencies from ../patchtst/requirements.txt plus scikit-learn 1.9.1 and xgboost 3.4.1. Run python weather.py then OMP_NUM_THREADS=1 python train.py /path/to/station.csv. Weather comes from the OpenAQ AWS archive for location 235. The download caches daily files in /tmp/aq235. The archive can change.

Each model learns the change from the preceding 24-hour average using 48 hours of PM2.5, PM10, temperature and humidity with missing flags and target-specific lags and trailing summaries. Missing input readings carry forward for up to six hours then use fitting means. Both averages require 18 observations. Three-hour training strides yield overlapping examples through October 2025. November and December midnight forecasts select tree depth or neural epoch by MSE. January through August 2026 midnight forecasts are scored on 218 dates per pollutant. All times assume IST and immediate availability of prior measurements. No forecast-day weather is used.

Daily.js contains saved historical predictions for the Atmos explorer. This standalone PatchTST comparison does not use teacher supervision. The live hourly student remains a separate experiment. One seed, one site, overlapping training windows and a previously inspected test period limit conclusions. No isolated weather effect can be inferred.
