from keras import Input
from keras.layers import Dense, LSTM
from keras.models import Sequential
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


def create_linear_regression():
    return LinearRegression()


def create_svr():
    return SVR()


def create_mlp_regressor(hidden_layer_sizes=(4, 6)):
    return MLPRegressor(hidden_layer_sizes=hidden_layer_sizes)


def create_dense_ann(input_shape=(4,)):
    model = Sequential(
        [
            Input(shape=input_shape),
            Dense(10, activation="relu", kernel_initializer="he_normal"),
            Dense(1),
        ]
    )
    return model


def create_lstm_rnn(window_size):
    model = Sequential(
        [
            Input(shape=(window_size, 1)),
            LSTM(10),
            Dense(1),
        ]
    )
    return model
