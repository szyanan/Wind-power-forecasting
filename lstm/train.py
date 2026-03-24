import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

from data import build_sliding_windows, make_timeseries_dataset, read_csv
from model import (
    create_dense_ann,
    create_linear_regression,
    create_lstm_rnn,
    create_mlp_regressor,
    create_svr,
)


WINDOW_SIZE = 4
PLOT_STEP = 100
FIGURE_SIZE = (30, 10)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def fit_predict_regressor(
    model,
    x_train,
    y_train,
    x_test,
    y_test,
    label,
    flatten_target=False,
):
    if flatten_target:
        y_train_fit = y_train.ravel()
        y_test_eval = y_test.ravel()
    else:
        y_train_fit = y_train
        y_test_eval = y_test

    model.fit(x_train, y_train_fit)
    predictions = model.predict(x_test)
    print(f"RMSE of {label}: ", rmse(y_test_eval, predictions))
    return predictions


def save_forecast(template_path, forecast_values):
    frame = read_csv(template_path)
    frame["FORECAST"] = forecast_values
    frame.to_csv(template_path, index=False)
    return frame


def plot_series(time_slot, true_values, series):
    plt.figure()
    plt.plot(time_slot, true_values, label="True measurement")
    for values, label in series:
        plt.plot(time_slot, values, label=label)
    plt.xticks(range(0, len(time_slot), PLOT_STEP))
    plt.xlabel("Time")
    plt.ylabel("Wind power")
    plt.rcParams["figure.figsize"] = FIGURE_SIZE
    plt.legend(fontsize=9)


def run_pipeline():
    train_frame = read_csv("../TrainData.csv")
    train_values = train_frame.iloc[:, 1].values
    x_train, y_train = build_sliding_windows(train_values, WINDOW_SIZE)
    y_train = y_train.reshape(-1, 1)
    print(x_train[:6])

    test_frame = read_csv("../Solution.csv")
    test_values = test_frame.iloc[:, 1].values
    missing_prefix = np.array(test_values[:5]).reshape(-1, 1)
    x_test, y_test = build_sliding_windows(test_values, WINDOW_SIZE)
    y_test = y_test.reshape(-1, 1)

    y_pred_lr = fit_predict_regressor(
        create_linear_regression(),
        x_train,
        y_train,
        x_test,
        y_test,
        "Linear regression",
    )
    y_pred_svr = fit_predict_regressor(
        create_svr(),
        x_train,
        y_train,
        x_test,
        y_test,
        "SVR",
        flatten_target=True,
    )

    lr_forecast = np.concatenate([missing_prefix, y_pred_lr])
    svr_forecast = np.concatenate([np.squeeze(missing_prefix), y_pred_svr])

    lr_template = save_forecast("ForecastTemplate3-LR.csv", lr_forecast)
    time_slot = lr_template.iloc[:, 0].values
    save_forecast("ForecastTemplate3-SVR.csv", svr_forecast)

    plot_series(
        time_slot,
        test_values,
        [
            (lr_forecast, "Predicted power with LR"),
            (svr_forecast, "Predicted power with SVR"),
        ],
    )

    fit_predict_regressor(
        create_mlp_regressor(hidden_layer_sizes=(4, 6)),
        x_train,
        y_train,
        x_test,
        y_test,
        "ANN",
        flatten_target=True,
    )

    x_train_ts = train_frame.iloc[:, 1].values.astype("float32")
    y_train_ts = train_frame.iloc[4:, 1].values.astype("float32")
    train_data = make_timeseries_dataset(x_train_ts, y_train_ts, WINDOW_SIZE)

    x_test_ts = test_frame.iloc[:, 1].values.astype("float32")
    y_test_ts = test_frame.iloc[4:, 1].values.astype("float32")
    test_data = make_timeseries_dataset(x_test_ts, y_test_ts, WINDOW_SIZE)

    ann = create_dense_ann(input_shape=(4,))
    ann.compile(optimizer="adam", loss="mse")
    ann.fit(train_data, epochs=20, verbose=0)
    y_pred_ann = ann.predict(test_data)
    ann_loss = ann.evaluate(test_data, verbose=0)
    print("RMSE of ANN: ", rmse(y_test_ts, y_pred_ann))
    print("ANN RMSE2: %.3f" % np.sqrt(ann_loss))

    rnn = create_lstm_rnn(window_size=WINDOW_SIZE)
    rnn.compile(optimizer="adam", loss="mse")
    rnn.fit(train_data, epochs=20, verbose=0)
    y_pred_rnn = rnn.predict(test_data)
    rnn_loss = rnn.evaluate(test_data, verbose=0)
    print("RMSE of RNN: ", rmse(y_test_ts, y_pred_rnn))
    print("RNN RMSE2: %.3f" % np.sqrt(rnn_loss))

    ann_forecast = np.concatenate([missing_prefix[:4], y_pred_ann])
    rnn_forecast = np.concatenate([missing_prefix[:4], y_pred_rnn])
    save_forecast("ForecastTemplate3-ANN.csv", ann_forecast)
    save_forecast("ForecastTemplate3-RNN.csv", rnn_forecast)

    plot_series(
        time_slot,
        test_values,
        [
            (ann_forecast, "Predicted power with ANN"),
            (rnn_forecast, "Predicted power with RNN"),
        ],
    )
    plt.show()
