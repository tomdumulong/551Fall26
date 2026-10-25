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
        self.momentum = 0.0   # Creativity task (for now, momentum = 0.0 so things remain at standard L2 SGD)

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
                # gradient of logistic regression.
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

    # Creativity Task
    def start_include_momentum(self, X, Y, W, beta):
        """
        Creativity Task: Visualization of Momentum Effect on Assignment Results When Implemented in L2 SGD Algorithm.
        Function is similar to start() function above, except it is modified with a running average of gradients
        seen so far.
        :param X: Design matrix
        :param Y: Target vector
        :param W: Weights
        :param beta: Numerical value used to compute the gradient running average, that which is
         subsequently used in the gradient update.
        :return: Optimized weights (with momentum)
        """
        self.momentum = beta   # Change initial value of 0.0 for desired float momentum
        N, D = X.shape   # Assign integer values of array's shape to variables N and D
        epoch_count = 0     # Number of epochs limits the number of SGD iterations
        running_average = np.zeros_like(W)   # Initialize the first running average as array of 0, same shape as W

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
                # gradient of logistic regression.
                penalty = 2 * self.regularization_strength * W   # Convention mentioned in docstring
                if self.add_bias:
                    penalty[-1] = 0.0   # If the bias was added, do not penalize of course!

                # Update the weights after SGD iteration, including the L2 penalty derivative
                running_average = ((self.momentum * running_average) + (1 - self.momentum) *
                                   (mini_batch_gradient + penalty))
                W = W - (self.learning_rate * running_average)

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

    # Creativity Task
    def fit_include_momentum(self, X, Y, optimizer, beta):
        """
        Creativity Task: Visualization of Momentum Effect on Assignment Results When Implemented in L2 SGD Algorithm.
        Function is similar to fit() function above, except it is modified to use the momentum L2 SGD algorithm via
        start_include_momentum() function in class # 1 of 2, i.e., class l2_SGD_LogisticRegression.
        Returns optimal weights w_i for 1<=i<=X.shape[0] via L2-regularized SGD with momentum.
        :param X: Design matrix
        :param Y: Target vector
        :param optimizer: Instance of the class l2_SGD_LogisticRegression
        """
        if self.add_bias:
            X = self.add_bias_column(X)

        N, D = X.shape
        initial_weights = np.zeros(D)  # Set all weights to 0 as initial starting point (optimizer init. requires it!)

        # Find final weights via stochastic gradient descent algorithm
        self.W = optimizer.start_include_momentum(X, Y, initial_weights, beta)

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


# Plots
from moreDataCleaning import X_train, X_test, Y_train, Y_test

# Generate two identical test models that differ only for their regularization property
model0_regularized = LogisticRegression(add_bias = False)
model0_no_regularization = LogisticRegression(add_bias = False)
model0_momentum = LogisticRegression(add_bias = False)

# Generate gradient descent objects. Use initial hyperparameters values suggested by TAs for first round
# of tests (as seen on MyCourses)
optimizer0_regularization = l2_SGD_LogisticRegression(0.1, 200, 1,
                                                     0.01,add_bias = False, history = True)
optimizer0_no_regularization = l2_SGD_LogisticRegression(0.1, 200, 1,
                                                         0, add_bias = False, history = True)

optimizer0_momentum = l2_SGD_LogisticRegression(0.1, 200, 1,
                                                0.01, add_bias = False, history = True)

# Training
model0_regularized.fit(X_train, Y_train, optimizer0_regularization)
y_hat_values = model0_regularized.predict(X_test)

model0_no_regularization.fit(X_train, Y_train, optimizer0_no_regularization)
y_hat_values_no_regularization = model0_no_regularization.predict(X_test)

# Value of 0.9 was chosen because it was mentioned in the typed lecture notes this is often used
# in usage. Let's see where this leads...
model0_momentum.fit_include_momentum(X_train, Y_train, optimizer0_momentum, 0.9)
y_hat_values_momentum = model0_momentum.predict(X_test)

# Gather cross-entropy data that will be used for plot #1 (regularization effect on cross-entropy loss)
ce_regularized_values = []
for value in optimizer0_regularization.weights_history_log:
    y_hat_step = logistic(X_train @ value)
    ce_val = model0_regularized.l2_cross_entropy_loss(Y_train, y_hat_step,0, value)
    ce_regularized_values.append(ce_val)

ce_no_regularized_values = []
for value in optimizer0_no_regularization.weights_history_log:
    y_hat_step = logistic(X_train @ value)
    ce_val = model0_no_regularization.l2_cross_entropy_loss(Y_train, y_hat_step,0, value)
    ce_no_regularized_values.append(ce_val)

# Gather accuracy data that will be used for plot #2 (regularization effect on accuracy)
P = np.sum(Y_train == 1)   # Positive label, equivalent to y = 1
N = np.sum(Y_train == 0)   # Negative label, equivalent to y = 0

accuracy_values_regularization = []
accuracy_values_no_regularization = []

for value in optimizer0_regularization.weights_history_log:
    # Logit is of type (W^T)X; use 0.5 threshold seen in logistic regression lecture to
    # turn the list of probabilities generated by the logistic reg. function into "True"/"False" values, and
    # then convert into binary numerical values via astype().
    y_hat_step_binary = (logistic(X_train @ value) >= 0.5).astype(int)

    TP = np.sum((y_hat_step_binary == 1) & (Y_train == 1))   # Number of true positive elements
    TN = np.sum((y_hat_step_binary == 0) & (Y_train == 0))  # Number of true negative elements

    # Append value derived with accuracy formula seen in lectures
    accuracy_values_regularization.append((TP + TN) / (P + N))

for value in optimizer0_no_regularization.weights_history_log:
    y_hat_step_binary = (logistic(X_train @ value) >= 0.5).astype(int)

    TP = np.sum((y_hat_step_binary == 1) & (Y_train == 1))   # Number of true positive elements
    TN = np.sum((y_hat_step_binary == 0) & (Y_train == 0))  # Number of true negative elements

    # Append value derived with accuracy formula seen in lectures
    accuracy_values_no_regularization.append((TP + TN) / (P + N))

# Gather momentum data that will be used for plot #3 (momentum effect on cross-entropy loss, only regularization shown)
momentum_values = []
for value in optimizer0_momentum.weights_history_log:
    y_hat_step = logistic(X_train @ value)
    mom_val = model0_momentum.l2_cross_entropy_loss(Y_train, y_hat_step,0, value)
    momentum_values.append(mom_val)


# Generate plot #1 (regularization effect on cross-entropy loss)
x1 = np.arange(1, len(ce_regularized_values) + 1)
x2 = np.arange(1, len(ce_no_regularized_values) + 1)
plt.plot(x1, ce_regularized_values, label = r"Regularized Model ($\lambda$ = 0.01)")
plt.plot(x2, ce_no_regularized_values, label = r"Unregularized Model ($\lambda$ = 0)")
plt.xlabel("SGD Update Steps")
plt.ylabel("Training Cross Entropy Loss \n(standard function, no regularization)")
plt.title("Regularization Effect On Cross-Entropy Loss Over SGD Updates \n" +
          r"(both models at $\alpha$ = 0.1, 200 epochs, batch size of 1)", fontsize = "medium")
plt.tight_layout()
plt.legend()
plt.show()

# Generate plot #2 (regularization effect on accuracy)
x3 = np.arange(1, len(accuracy_values_regularization) + 1)
x4 = np.arange(1, len(accuracy_values_no_regularization) + 1)
plt.plot(x3, accuracy_values_regularization, label = r"Regularized Model ($\lambda$ = 0.01)")
plt.plot(x4, accuracy_values_no_regularization, label = r"Unregularized Model ($\lambda$ = 0)")
plt.xlabel("SGD Update Steps")
plt.ylabel("Accuracy")
plt.title("Regularization Effect On Accuracy Over SGD Updates \n" +
          r"(both models at $\alpha$ = 0.1, 200 epochs, batch size of 1)", fontsize = "medium")
plt.tight_layout()
plt.legend()
plt.show()

# Generate plot #3 (momentum effect on cross-entropy loss, batch size of 1)
x1 = np.arange(1, len(ce_regularized_values) + 1)
x2 = np.arange(1, len(momentum_values) + 1)
plt.plot(x1, ce_regularized_values, label = r"No momentum model")
plt.plot(x2, momentum_values, label = r"Model with momentum ")
plt.xlabel("SGD Update Steps")
plt.ylabel("Training Cross Entropy Loss \n(standard function, no regularization)")
plt.title("Momentum Effect On Cross-Entropy Loss Over SGD Updates \n" +
          r"(both models at $\alpha$ = 0.1, 200 epochs, batch size of 1, $\lambda$ = 0.01)", fontsize = "medium")
plt.tight_layout()
plt.legend()
plt.show()