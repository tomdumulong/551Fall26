# Task 1
# Build a working SGD-trained logistic regression model and observe optimization behavior.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk


rng = np.random.default_rng(seed = 2026) # Changed "RANDOM_SEED" from guidelines to "seed".


def ce_loss_function(y, y_hat):
    """"
    Def
    :param y: Binary label
    :param y_hat: Predicted label
    """
    function = np.mean(-y * np.log(y_hat) - (1-y)*np.log(1 - y_hat))
    return function


def logistic(x):
    """
    Defines the standard sigmoid logistic function of the form 1/(1+exp(-x)).
    :param x: Independent variable
    :return: Float
    """
    value = 1.0 / (1.0 + np.exp(-x))
    return value


def gradient_logistic_regression(x, y, W):
    """
    Defines the logistic regression gradient.
    :param x: Instance
    :param y: Binary label
    :param W: Weights learnt via inference
    :return: Logistic regression gradient
    """
    N, D = x.shape   # Assign integer values of array's shape to variables N and D
    y_hat = logistic(x.dot(W))   # Predicted labels
    gradient_log_reg = np.dot(np.transpose(x), y - y_hat) / N   # lr gradient closed-form derived in lectures

    return gradient_log_reg


class SGD_logistic_regression:
    """
    Defines the logistic regression gradient descent algorithm.
    :return:
    """
    def __init__(self, learning_rate, epochs, iterations):
        """
        Initializes the logistic regression gradient descent algorithm.
        :param learning_rate:
        :param epochs:
        :param iterations:
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.iterations = iterations

    def start(self, x, y, W, gradient_log_reg):
        """

        :param x:
        :param y:
        :param W:
        :param gradient_log_reg:
        :return:
        """
        gradient_norm = np.inf     # Ensures gradient algorithm can start properly
        epoch_count = 0     # Number of epochs limits the number of SGD iterations, i.e., SGD stop delimiter





class LogisticRegression:
    def __init__(self,X,y):
        self.X = X
        self.y = y

