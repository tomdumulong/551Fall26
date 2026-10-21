# Task 1
# Build a working SGD-trained logistic regression model and observe optimization behavior.

# Import statements and seed initialization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import math
RANDOM_SEED = 2026
rng = np.random.default_rng(RANDOM_SEED) # Changed "RANDOM_SEED" from guidelines to "seed".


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
def gradient_logistic_regression(X, Y, W):
    """
    Defines the logistic regression gradient.
    :param X: Design matrix
    :param Y: Target vector
    :param W: Weights
    :return: Logistic regression gradient
    """
    N, D = X.shape   # Assign integer values of array's shape to variables N and D
    y_hat = logistic(X.dot(W))   # Predicted labels
    gradient = np.dot(np.transpose(X), y_hat - Y) / N   # closed-form of logistic regression gradient derived in class

    return gradient


# Core class 1 of 2
class l2_SGD_LogisticRegression:

    def __init__(self, learning_rate, epochs, batch_size, regularization_strength, add_bias, history):
        """
        Initializes the stochastic gradient descent algorithm with L2 regularization for a logistic regression model.
        :param learning_rate: Hyperparameter used in all iterations of the stochastic gradient descent algorithm.
        :param epochs: Number of epochs, where an epoch is defined as one pass over all instances of the dataset.
        :param batch_size: Number of instances per batch, where a batch is defined as a subset of the dataset.
        :param add_bias: Adds a bias column added to the design matrix, up to the decision of the user.
        :type add_bias: bool
        :param history: Defines whether to store the history of the weights obtained over time with SGD algorithm.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.regularization_strength = regularization_strength
        self.add_bias = add_bias
        self.history = history

        # If activated, initializes an empty list which will store the weights obtained over time with SGD algorithm.
        # It can come in handy for visualization later on.
        if history:
            self.weights_history_log = []

    def add_bias_column(self, X):
        """
        Appends a column with all values of "1" to the design matrix X.
        :param X: Design matrix
        :return: X, the design matrix, in correct shape with (or without) bias column.
        """
        # Handles case where the design matrix is a 1-d numpy array; returns in shape (N,1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # If adding bias w_0 is requested, append a column with N values, all set to "1"
        if self.add_bias:
            X = np.column_stack([X, np.ones(X.shape[0])])

        return X

    def start(self, X, Y, W):
        """
        Put the L2-regularized SGD algorithm in motion.
        Convention used for lambda is "λ * square of L2 norm of the weights", which generates the
        additional "2λw" term in the gradient expression.
        :param X: Design matrix
        :param Y: Target vector
        :param W: Weights
        :return: Optimized weights
        """
        N, D = X.shape   # Assign integer values of array's shape to variables N and D
        epoch_count = 0     # Number of epochs limits the number of SGD iterations

        while epoch_count < self.epochs:
            permutation_551 = rng.permutation(X.shape[0])   # Generates a permutation used for shuffling
            X = X[permutation_551]   # Shuffle design matrix with said permutation
            Y = Y[permutation_551]   # Shuffle target vector with said permutation

            # For loop, where each iteration corresponds to one gradient descent iteration.
            for i in range(math.ceil(N/self.batch_size)):
                start_index = i * self.batch_size

                # Slice design matrix + target vector into "N / batch_size" mini-batches
                X_batch = X[start_index: start_index + self.batch_size]
                Y_batch = Y[start_index: start_index + self.batch_size]

                # Perform stochastic gradient descent on batch i
                mini_batch_gradient = gradient_logistic_regression(X_batch, Y_batch, W)

                # Derivative of additional L2 regularization term, which is part of L2-regularized
                # gradient of linear regression.
                penalty = 2 * self.regularization_strength * W   # Convention mentioned in docstring
                if self.add_bias:
                    penalty[-1] = 0.0   # If the bias was added, do not penalize of course!

                # Update the weights after SGD iteration, including the L2 penalty derivative
                W = W - (self.learning_rate * (mini_batch_gradient + penalty))

                # Keep data available for future plots, if need be.
                if self.history:
                    self.weights_history_log.append(W)

            epoch_count += 1

        return W


# Core class 2 of 2
class LogisticRegression:

    def __init__(self, add_bias):
        """
        Initializes the logistic regression model, with possibility of adding a bias.
        :param add_bias: Adds a bias column added to the design matrix, up to the decision of the user.
        :type add_bias: bool
        :param W: Weights
        """
        self.W = None
        self.add_bias = add_bias

    def add_bias_column(self, X):
        """
        Appends a column with all values of "1" to the design matrix X.
        :param X: Design matrix
        :return: X, the design matrix, in correct shape with (or without) bias column.
        """
        # Handles case where the design matrix is a 1-d numpy array; returns in shape (N,1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # If adding bias w_0 is requested, append a column with N values, all set to "1"
        if self.add_bias:
            X = np.column_stack([X, np.ones(X.shape[0])])

        return X

    def fit(self, X, Y, optimizer):
        """
        Returns optimal weights w_i for 1<=i<=X.shape[0] via L2-regularized SGD.
        :param X: Design matrix
        :param Y: Target vector
        :param optimizer: Instance of the class l2_SGD_LogisticRegression
        """
        if self.add_bias:
            X = self.add_bias_column(X)

        N, D = X.shape
        initial_weights = np.zeros(D)   # Set all weights to 0 as initial starting point (optimizer init. requires it!)

        # Find final weights via stochastic gradient descent algorithm
        self.W = optimizer.start(X, Y, initial_weights)


    def predict(self, X):
        """
        Predicts future target values "y_hat" based on learnt logistic regression model.
        :param X: Design matrix
        :return: Predicted target values.
        """
        if self.add_bias:
            X = self.add_bias_column(X)

        logit = X @ self.W
        y_hat = logistic(logit)

        return y_hat

    def l2_cross_entropy_loss(self, Y, y_hat, regularization_strength, W):
        """
        Defines the L2 regularized cross-entropy loss function used for logistic regression.
        Convention used for lambda is "λ * square of L2 norm of the weights", which generates the
        additional "2λw" term in the gradient expression.
        :param Y: Actual labels
        :param y_hat: Predicted labels
        :param regularization_strength: L2 regularization strength hyperparameter (denoted as "λ" in class notes)
        :param W: Weights
        :return: L2 regularized cross-entropy loss
        """
        if np.shape(Y) != np.shape(y_hat):
            raise ValueError("Y and y_hat must have same shape to avoid NxN array")

        # Avoid penalizing the bias column with L2 penalty.
        if self.add_bias:
            penalty = regularization_strength * np.sum(np.square(W[:-1]))   # Remove bias from penalty
        else:
            penalty = regularization_strength * np.sum(np.square(W))

        # Add clipping to avoid log(0)
        np.clip(y_hat, 1e-15, 1 - 1e-15, out = y_hat)

        standard_function = np.mean(-Y * np.log(y_hat) - (1 - Y) * np.log(1 - y_hat))
        regularized_function = standard_function + penalty

        # Returns a float value.
        return regularized_function










# # DUMMY DATASET, TO UPDATE BEFORE SUBMISSION
# url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/day.csv"   # TO CHANGE
# spam_dataset = pd.read_csv(url)
# X = spam_dataset.drop("cnt", axis=1) # Design matrix (TO UPDATE)
# y = spam_dataset["cnt"] # Target vector (TO UPDATE)
#
# X = X.to_numpy()
# y = y.to_numpy()
#
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.05, random_state = 551)
#
# model = LogisticRegression(add_bias= True)
#
# model.fit(X_train, y_train)
# y_hat_train = model.predict(X_train)


# SOME TESTING DONE ON MY END
from moreDataCleaning import X_train, X_test, Y_train, Y_test

model_0 = LogisticRegression(add_bias = False)

# Use initial hyperparameters values suggested by TAs for first round of tests (as seen on MyCourses)
optimizer0 = l2_SGD_LogisticRegression(0.1, 200, 16, 0.01,
                                       add_bias = False, history = False)

# Optimizers with different values
optimizer01 = l2_SGD_LogisticRegression(1, 100, 32, 0.1,
                                       add_bias = False, history = False)
optimizer02 = l2_SGD_LogisticRegression(0.1, 200, 1, 0.01,
                                       add_bias = False, history = False)

model_0.fit(X_train, Y_train, optimizer02)
y_hat_values = model_0.predict(X_test)

print(f"Cross entropy loss value for optimizer0: {model_0.l2_cross_entropy_loss(Y_test, y_hat_values,
                                                                                0.01, model_0.W)}")