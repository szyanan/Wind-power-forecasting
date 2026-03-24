import numpy as np
import pandas as pd


TRAIN_PATH = "../TrainData.csv"
WEATHER_PATH = "../WeatherForecastInput.csv"
SOLUTION_PATH = "../Solution.csv"


def load_task12_frames():
    train_df = pd.read_csv(TRAIN_PATH)
    weather_df = pd.read_csv(WEATHER_PATH)
    solution_df = pd.read_csv(SOLUTION_PATH)
    return train_df, weather_df, solution_df


def get_base_features(train_df, weather_df, solution_df):
    x_train = train_df.iloc[:, 4].values.reshape(-1, 1)
    y_train = train_df.iloc[:, 1].values

    x_test = weather_df.iloc[:, 3].values.reshape(-1, 1)
    y_test = solution_df.iloc[:, 1].values
    return x_train, y_train, x_test, y_test


def get_time_slot(template_path):
    template = pd.read_csv(template_path)
    return template.iloc[:, 0].values


def add_angle_feature(train_df, weather_df, x_train, x_test):
    angle_train = (np.arctan2(train_df.iloc[:, 2].values, train_df.iloc[:, 3].values) + 2 * np.pi) % (2 * np.pi)
    angle_test = (np.arctan2(weather_df.iloc[:, 2].values, weather_df.iloc[:, 3].values) + 2 * np.pi) % (2 * np.pi)

    x_train_two_features = np.column_stack((x_train.ravel(), angle_train))
    x_test_two_features = np.column_stack((x_test.ravel(), angle_test))
    return x_train_two_features, x_test_two_features


def save_forecast(template_path, predictions):
    template = pd.read_csv(template_path)
    template["FORECAST"] = predictions
    template.to_csv(template_path, index=False)
