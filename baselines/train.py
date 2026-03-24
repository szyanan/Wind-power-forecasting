import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error

from data import (
    add_angle_feature,
    get_base_features,
    get_time_slot,
    load_task12_frames,
    save_forecast,
)
from model import create_ann, create_knn, create_linear_regression, create_mlr, create_svr


PLOT_STEP = 100


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def plot_prediction(time_slot, true_values, predicted_values, predicted_label):
    plt.figure()
    plt.plot(time_slot, true_values, label="True measurement")
    plt.plot(time_slot, predicted_values, label=predicted_label)
    plt.xticks(range(0, len(time_slot), PLOT_STEP))
    plt.xlabel("Time")
    plt.ylabel("Wind power")
    plt.legend(fontsize=9)


def train_evaluate_export(
    model,
    model_name,
    rmse_label,
    x_train,
    y_train,
    x_test,
    y_test,
    template_path,
    time_slot,
):
    model.fit(x_train, y_train)
    print(f"score of {model_name}: ", model.score(x_train, y_train))

    predictions = model.predict(x_test)
    print(f"RMSE of {rmse_label}: ", rmse(y_test, predictions))

    save_forecast(template_path, predictions)
    plot_prediction(time_slot, y_test, predictions, "Predicted power")
    return predictions


def run_task_1_2_pipeline():
    train_df, weather_df, solution_df = load_task12_frames()
    x_train, y_train, x_test, y_test = get_base_features(train_df, weather_df, solution_df)
    time_slot = get_time_slot("ForecastTemplate1-LR.csv")

    lr_predictions = train_evaluate_export(
        model=create_linear_regression(),
        model_name="Linear regression",
        rmse_label="Linear regression",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        template_path="ForecastTemplate1-LR.csv",
        time_slot=time_slot,
    )

    train_evaluate_export(
        model=create_knn(n_neighbors=500),
        model_name="kNN",
        rmse_label="K-nearest neighbor",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        template_path="ForecastTemplate1-kNN.csv",
        time_slot=time_slot,
    )

    train_evaluate_export(
        model=create_svr(),
        model_name="SVR",
        rmse_label="supported vector regression",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        template_path="ForecastTemplate1-SVR.csv",
        time_slot=time_slot,
    )

    train_evaluate_export(
        model=create_ann(),
        model_name="ANN",
        rmse_label="supported ANN",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        template_path="ForecastTemplate1-NN.csv",
        time_slot=time_slot,
    )

    x_train_two_features, x_test_two_features = add_angle_feature(
        train_df,
        weather_df,
        x_train,
        x_test,
    )

    mlr = create_mlr()
    mlr.fit(x_train_two_features, y_train)
    print("score of MLR: ", mlr.score(x_train_two_features, y_train))

    mlr_predictions = mlr.predict(x_test_two_features)
    print("RMSE of MLR: ", rmse(y_test, mlr_predictions))

    save_forecast("ForecastTemplate2.csv", mlr_predictions)

    plt.figure()
    plt.plot(time_slot, y_test, label="True measurement")
    plt.plot(time_slot, lr_predictions, label="Predicted LR")
    plt.plot(time_slot, mlr_predictions, label="Predicted MLR")
    plt.xticks(range(0, len(time_slot), PLOT_STEP))
    plt.xlabel("Time")
    plt.ylabel("Wind power")
    plt.legend(fontsize=9)
    plt.show()
