# Task 1
# Build a working SGD-trained logistic regression model and observe optimization behavior.

# Import statements and seed initialization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import math
rng = np.random.default_rng(seed = 2026) # Changed "RANDOM_SEED" from guidelines to "seed".


# Helper function #1
def logistic(x):
    """
    Defines the standard sigmoid logistic function of the form 1/(1+exp(-x)).
    :param x: Independent variable
    :return: Float
    """
    value = 1.0 / (1.0 + np.exp(-x))
    return value


# Helper function #2
def gradient_logistic_regression(x, y, w):
    """
    Defines the logistic regression gradient.
    :param x: Instance
    :param y: Binary label
    :param w: Weights
    :return: Logistic regression gradient
    """
    N, D = x.shape   # Assign integer values of array's shape to variables N and D
    y_hat = logistic(x.dot(w))   # Predicted labels
    gradient = np.dot(np.transpose(x), y - y_hat) / N   # lr gradient closed-form derived in lectures

    return gradient


class SGD_LogisticRegression:

    def __init__(self, learning_rate, epochs, batch_size):
        """
        Initializes the stochastic gradient descent algorithm for a logistic regression model.
        :param learning_rate:
        :param epochs:
        :param batch_size:
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

    def start(self, X, Y, W):
        """

        :param X: Design matrix
        :param Y: Target vector
        :param W: Weights
        :return:
        """
        N, D = X.shape   # Assign integer values of array's shape to variables N and D
        epoch_count = 0     # Number of epochs limits the number of SGD iterations, i.e., SGD stop delimiter variable

        while epoch_count < self.epochs:
            permutation_551 = rng.permutation(X.shape[0])   # Generates a permutation used for shuffling
            X = X[permutation_551]   # Shuffle design matrix with said permutation
            Y = Y[permutation_551]   # Shuffle target vector with said permutation

            for i in range(math.ceil(N/self.batch_size)):
                start_index = i*self.batch_size

                # Slice design matrix + target vector into  N/batch_size mini-batches
                X_batch = X[start_index: start_index + self.batch_size]
                Y_batch = Y[start_index: start_index + self.batch_size]

                # Perform stochastic gradient descent on batch i
                mini_batch_gradient = gradient_logistic_regression(X_batch, Y_batch, W)
                W = W - (self.learning_rate * mini_batch_gradient) # Update the weights after SGD iteration

            epoch_count += 1

        return W


class LogisticRegression:

    def __init__(self, add_bias, W):
        """
        Initializes the logistic regression model, with possibility of adding a bias.
        :param add_bias:
        :type add_bias: bool
        :param W: Weights
        """
        self.W = None
        self.add_bias = add_bias

    def add_bias_column(self, X):
        """
        Appends a column with all values of "1" to the design matrix X.

        :param self:
        :param X: Design matrix
        """
        # Handles case where the design matrix is a 1-d numpy array; returns in shape (N,1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # If adding bias w_0 is requested, append a column with N values, all set to "1"
        if self.add_bias:
            X = np.column_stack([X, np.ones(X.shape[0])])

    def fit(self, X, Y, optimizer):
        """

        :param X:
        :param Y:
        :param optimizer: Instance of the class SGD_LogisticRegression
        :return:
        """
        if self.add_bias:
            self.add_bias_column(X)

        N, D = X.shape
        initial_weights = np.zeros(D)   # Set all weights to 0 as initial starting point

        self.W = optimizer.start(X, Y, initial_weights)   # Find final weights via stochastic gradient descent algorithm


    def predict(self, X):
        """
        Description
        :param X:
        :return:
        """
        if self.add_bias:
            self.add_bias_column(X)

        logit = X @ self.W
        y_hat = logistic(logit)


def regularized_cross_entropy_loss_function(Y, y_hat, regularization_strength):
    """"
    Defines the regularized cross-entropy loss function used for logistic regression.
    :param regularization_strength: L2 regularization strength hyperparameter (denoted as λ in class notes)
    :param Y: Actual labels
    :param y_hat: Predicted labels
    """
    standard_function = np.mean(-Y * np.log(y_hat) - (1-Y)*np.log(1 - y_hat))
    regularized_function = standard_function + (regularization_strength * )




# DUMMY DATASET, TO UPDATE BEFORE SUBMISSION
url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/day.csv"   # TO CHANGE
spam_dataset = pd.read_csv(url)
X = spam_dataset.drop("cnt", axis=1) # Design matrix (TO UPDATE)
y = spam_dataset["cnt"] # Target vector (TO UPDATE)

X = X.to_numpy()
y = y.to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.05, random_state = 551)


