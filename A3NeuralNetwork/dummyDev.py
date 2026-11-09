import numpy as np
rng = np.random.default_rng(42)
import math as math




# Core class 1 of 2
class GradientDescent:

    def __init__(self, learning_rate, epochs, batch_size, regularization_strength, add_bias, history, epsilon = 1e-15):
        """
        Initializes the stochastic gradient descent algorithm with L2 regularization for a logistic regression model.
        :param learning_rate: Hyperparameter used in all iterations of the stochastic gradient descent algorithm.
        :param epochs: Number of epochs, where an epoch is defined as one pass over all instances of the dataset.
        :param batch_size: Number of instances per batch, where a batch is defined as a subset of the dataset.
        :param add_bias: Adds a bias column added to the design matrix, up to the decision of the user.
        :type add_bias: bool
        :param history: Defines whether to store the history of the weights obtained over time with SGD algorithm.
        """
        self.epsilon = None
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

    # def add_bias_column(self, X):
    #     """
    #     Appends a column with all values of "1" to the design matrix X.
    #     :param X: Design matrix
    #     :return: X, the design matrix, in correct shape with (or without) bias column.
    #     """
    #     # Handles case where the design matrix is a 1-d numpy array; returns in shape (N,1)
    #     if X.ndim == 1:
    #         X = X.reshape(-1, 1)
    #
    #     # If adding bias w_0 is requested, append a column with N values, all set to "1"
    #     if self.add_bias:
    #         X = np.column_stack([X, np.ones(X.shape[0])])
    #
    #     return X

    def start_with_L1(self, X, y, gradient_function, parameters):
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

        norms = np.array([np.inf])

        while epoch_count < self.epochs and np.any(norms > self.epsilon):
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
                mini_batch_gradient = gradient_function(X_batch, Y_batch, parameters)

                # Derivative of additional L1 regularization term, which is part of L1-regularized
                # gradient
                penalty = self.regularization_strength * np.sign()   # Convention mentioned in docstring
                # if self.add_bias:
                #     penalty[-1] = 0.0   # If the bias was added, do not penalize of course!

                gradient = gradient_function(X, y, parameters)

                # Update the weights after SGD iteration, including the L2 penalty derivative
                for i in range(len(parameters)):
                 parameters[i] -= (self.learning_rate * (mini_batch_gradient + penalty))

            epoch_count += 1

        return parameters


    def start_with_L2(self, X, Y, W):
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



# Class 2 of 2
class MLP():

    """"
    hell
    """
    def __init__(self, X, HU, HL, activation_function, final_layer_activation_function,
                 activation_function_derivative):
        """
        :param X: Input
        :param HU: Number of hidden units
        :param HL: Number of hidden layers
        :param SGD: May delete later
        :param activation_function: Activation function of choice (design decision to review)
        """
        self.X = X
        self.HU = HU
        self.HL = HL
        self.activation_function = activation_function
        self.final_layer_activation_function = final_layer_activation_function
        self.activation_function_derivative = activation_function_derivative
        self.parameters = None  # Later updated via gradient descent algorithm


    # Adam: I changed it from capital Y to little y
    def fit(self, X, y, optimizer):
        """"
        optimizer is a gradient descent object"""
        N, D = X.shape
        nb_classes = y.shape[1]

        # Initially wanted to have the gradient function outside (as a helper function) until I realized some MLP
        # properties (e.g., activation function) were required for it -> just better off using self."..." instead.
        def gradient(x, y, parameters):
            """
            :param x: Initial input features array (N, D)
            :param y: Labels array (N, )
            :param parameters: List containing weights found across MLP model ("self.HU + 1"-many elements)
            :return:
            """
            N, D = x.shape
            neuron_history = [x]   # Keep track of neurons + initial input "x" added from the start

            # FORWARD PASS
            input = x   # Initialize the input with desired function parameter
            for i in range(self.HL):

                # -----------ADDED BY ADAM----------
                residual = input
                # -----------ADDED BY ADAM----------


                preactivation = np.dot(input, parameters[i])
                neuron = self.activation_function(preactivation)

                # -----------ADDED BY ADAM----------
                # Add residual connection
                if neuron.shape == residual.shape:
                    neuron = neuron + residual
                # -----------ADDED BY ADAM----------

                input = neuron

                neuron_history.append(neuron)

            # Compute output prediction ŷ via the last neuron and weight before output layer
            y_hat = self.final_layer_activation_function(np.dot(neuron_history[self.HL], parameters[self.HL]))


            # BACKWARD PASS (BACKPROPAGATION)
            # Parameters here are W^{i}, but since they could include bias, we use the term "parameters"
            # In backpropagation, parameters derivatives (or the gradients) are filled within the table from
            # the end to the beginning, so we initialize the list with "None" values and ensure its size
            # corresponds to the number of derivatives (i.e., number of hidden layers + 1, where +1 is to
            # accommodate the output layer)
            parameters_derivatives = [None] * (self.HL + 1)   # List of gradients

            # Backpropagation for output layer (to get things started)
            dy = y_hat - y   # Error at output preactivation (NOT AT ACTIVATION)
            dw = np.dot(neuron_history[self.HL].T, dy) / N   # 1st weights gradient (goes in last table slot)
            dz = np.dot(dy, parameters[self.HL].T)   # Error backpropagated to prev. layer (required by all dw_i)
            parameters_derivatives[self.HL] = dw  # Last slot is attributed dw (computed gradient #1)

            # Backpropagation for all hidden layers.
            for i in range(self.HL - 1, -1, -1):
                # Convert layer's output error through the activation derivative (this turns into error
                # at preactivation stage)
                preactivation_error = dz * self.activation_function_derivative(neuron_history[i + 1])

                # Gradient for output weights W^{i}, also make sure to average just like for gradient
                # of output layer (see dw just above for loop)
                parameters_derivatives[i] = np.dot(neuron_history[i].T, preactivation_error) / N

                # Pass the error one layer back; reused for next iteration.
                # Weight-proportional output error dist. across hidden units
                dz = np.dot(preactivation_error, parameters[i].T)

            return parameters_derivatives   # Since parameters derivatives are the gradients, we return that obviously


        initial_parameters = []
        for i in range(self.HL + 1):
          if i == 0:
            nb_rows = D   # Parameter for input layer, which uses the input's number of columns
          else:
            nb_rows = self.HU

          if i == self.HL:
            nb_columns = nb_classes   # Parameter for output layer, which is based on number of classes
          else:
            nb_columns = self.HU

          # Initializes via random (small) weights to avoid symmetry in NN.
          # np.random.randn samples from univariate Gaussian distribution (i.e., includes
          # negative values as well)
          w = np.random.randn(nb_rows, nb_columns) * 0.01
          initial_parameters.append(w)


        # Find parameters via gradient descent algorithm
        self.parameters = optimizer.start(gradient, X, y, initial_parameters)

        return self

    def predict(self, x):
        """
        Predict class probabilities for input x using learned parameters.
        param x: Input features array (N, D)
        returns y_hat: Predicted class probabilities (N, C)
        """
        # The idea is to get predict() to support any arbitrary number of
        # hidden layers, so I'm passing it through for loop on number of
        # hidden layers

        for i in range(self.HL):

            z = np.dot(x, self.parameters[i]) # Compute z by applying x to weights
            x = self.activation_function(z) # Apply the result to activation function

        # parameters[self.HL] is our final weight, we're applying our final version of x to it
        z = np.dot(x, self.parameters[self.HL])
        # Before giving the result back to the user, we process it through the last activation function
        y_hat = self.final_layer_activation_function(z)

        return y_hat


