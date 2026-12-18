# Atmos · PB55

[Live forecast](https://atmos-delhi.netlify.app/) · [Pre-final presentation](reports/Atmos_Pre_Final.pptx) · [Thesis PDF](reports/Atmos_Thesis.pdf) · [Editable thesis](reports/Atmos_Thesis.docx)

## Model and evaluation

The [multi-city PatchTST experiment](joint/README.md) uses a ten-pollutant teacher, a PM2.5 student and a matched control. See [station scores](joint/test.csv) and [training curves](joint/curves.png). The [earlier Delhi model](../patchtst/) and [daily comparisons](../daily/) use different evaluation settings.

[Daily validation](aqi_daily_validation.csv) compares NM-AQI categories computed from forecasts and observations using the same [index function](website/public/aqi.js). The January–August 2026 Delhi replay retained 31 days with complete observations for seven pollutants and sufficient input history. [Classification metrics](aqi_class_metrics.json) include per-category recall and macro F1 over labels present in either series. Category IDs 0–5 mean Good, Satisfactory, Moderate, Poor, Very Poor and Severe. The project index is distinct from the official AQI.

[Four-station results](station_pm25_metrics.json) cover PM2.5 concentration errors and daily PM2.5 bands only. [Weather correlations](weather_relationships.csv) use 6,474 complete hourly records. These analyses do not establish causation.

## Reproduce the saved scores

Use Python 3, Node.js and curl. Follow the [dataset instructions](../data/README.md) for the original 11-pollutant CSV. Keep raw data local. From this folder run

```sh
python -m pip install -r requirements.txt
python fetch.py
python evaluate_joint.py
python objective_check.py
```

The download uses the public OpenAQ archive and may take several minutes. Archive changes can affect results. To retrain the standalone comparison run transfer.py. To retrain the joint models run joint.py. Both replace local outputs. For the later Delhi calibration run fresh.py followed by delhi_check.py. Use only trusted local model files.

## Deployment

The [Netlify frontend](website/public/) includes browser weights, the historical explorer and NM-AQI. Set the Netlify base directory to rishi/atmos/website and publish public. The station and pollutant routes depend on the existing hosted service. The page embeds the live application if the station route returns 404. The project does not include service credentials. The reports and model evaluation files sit outside the publish directory.
