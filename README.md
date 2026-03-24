### Wind Power Forecasting

This repository contains my implementation of a wind power forecasting project using several
machine learning and neural network models.

It is consist of two modular pipelines for wind power forecasting:

- `lstm/`: time-series forecasting pipeline (Task 3)
- `baselines/`: traditional baseline models (Task 1 + Task 2)


This codebase was originally completed in May 2023 as part of academic coursework in Energy Informatics and is shared here for academic review purposes..




#### 1) LSTM

```bash
python lstm/main.py
```

This pipeline trains and evaluates LSTM + LR/SVR and LSTM + ANN/RNN sequence models and plots forecasts.


#### 2) Baselines

```bash
python baselines/main.py
```

This pipeline trains and evaluates LR/kNN/SVR/ANN/MLR with different feature domains and plots forecasts.

#### Note

The dataset files used in this project, including `TrainData.csv` and `WeatherForecastInput.csv`, are not distributed with this repository. These files were provided by the course instructor, and their redistribution may be restricted.

Users who wish to run the code should supply their own copy of the relevant dataset files.