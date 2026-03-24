from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


def create_linear_regression():
    return LinearRegression()


def create_knn(n_neighbors=500):
    return KNeighborsRegressor(n_neighbors=n_neighbors)


def create_svr():
    return SVR(kernel="rbf")


def create_ann():
    return MLPRegressor(
        hidden_layer_sizes=(30,),
        activation="logistic",
        solver="adam",
        max_iter=1000,
    )


def create_mlr():
    return LinearRegression()
