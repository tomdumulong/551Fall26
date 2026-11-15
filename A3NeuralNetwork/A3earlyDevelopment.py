import numpy as np
rng = np.random.default_rng(42)
import math

# Activation function #1
def logistic(x):
    """
    Defines the standard sigmoid logistic function of the form 1/(1+exp(-x)).
    :param x: Independent variable
    :return: Float
    """
    return 1.0 / (1.0 + np.exp(-x))

# Activation function #2
def softmax(x):
    return np.exp(x) / sum(np.exp(x))

# Activation function #3
def hyperbolic_tangent(x):
    return (2 * logistic(x)) - 1

# Activation function #4
def ReLU(x):
    return np.maximum(0, x)

# Activation function #5
def leaky_relu(x, gamma = 0.02):
    # gamma at 0.02 by default, but this could be a hyperparameter
    return np.maximum(0, x) + (gamma * np.minimum(0, x))


# NEED ALL DERIVATIVES OF


# Helper function #1 (Kiana)
# def evaluate_acc(y, y_hat):
#     pass


# Core class 1 of 2
class GradientDescent:

    def __init__(self, learning_rate, epochs, batch_size, regularization_strength, epsilon=1e-5):
        """
        Initializes the stochastic gradient descent algorithm with regularization (if wanted)
        for a multilayer perceptron model.
        :param learning_rate: Hyperparameter used in all iterations of the stochastic gradient descent algorithm.
        :param epochs: Number of epochs, where an epoch is defined as one pass over all instances of the dataset.
        :param batch_size: Number of instances per batch, where a batch is defined as a subset of the dataset.
        :param epsilon: Threshold used as a limiter to the number of gradient descent iterations.
        """
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.regularization_strength = regularization_strength

    def start(self, X, y, mlp_gradient, parameters, regularization_method):
        """
        :param X: Inputs
        :param y: Labels
        :param mlp_gradient: Gradients list of MLP model
        :param parameters: Weights used for MLP model
        :param regularization_method: String value, either "l1" or "l2". For any other string, no reg. is used.
        """
        N, D = X.shape  # Assign integer values of array's shape to variables N and D
        epoch_count = 0  # Number of epochs limits the number of SGD iterations

        norms = np.array([np.inf])

        while epoch_count < self.epochs and np.any(norms > self.epsilon):
            permutation_551 = rng.permutation(X.shape[0])  # Generates a permutation used for shuffling
            X = X[permutation_551]  # Shuffle design matrix with said permutation
            y = y[permutation_551]  # Shuffle target vector with said permutation

            # For loop, where each iteration corresponds to one batch gradient descent iteration
            for i in range(math.ceil(N / self.batch_size)):
                start_index = i * self.batch_size

                # Slice design matrix + target vector into "N / batch_size" mini-batches
                X_batch = X[start_index: start_index + self.batch_size]
                y_batch = y[start_index: start_index + self.batch_size]

                # Perform stochastic gradient descent on batch i, and update the weights
                # after SGD iteration, including the chosen penalty derivative
                mini_batch_gradient = mlp_gradient(X_batch, y_batch, parameters)

                # Parameters updates via gradient descent
                for j in range(len(parameters)):
                    if regularization_method == "l1":
                        # Derivative of L1 regularization term, part of L1-regularized gradient
                        penalty = self.regularization_strength * np.sign(parameters[j])  # Penalty matrix

                        # Update each weights matrix in the list with the gradient descent rule
                        parameters[j] -= self.learning_rate * (mini_batch_gradient[j] + penalty)

                    elif regularization_method == "l2":
                        # Derivative of L2 regularization term, part of L2-regularized gradient
                        # The convention we use is 2λw, just like Assignment 2.
                        penalty = 2 * self.regularization_strength * parameters[j]  # Penalty matrix

                        # Update each weights matrix in the list with the gradient descent rule
                        parameters[j] -= self.learning_rate * (mini_batch_gradient[j] + penalty)

                    else:
                        # Update each weights matrix in the list with the gradient descent rule
                        # (no penalty here)
                        parameters[j] -= self.learning_rate * (mini_batch_gradient[j])

            # Update the norms so that gradient descent algorithm stops if the updates are small enough
            epoch_gradient = mlp_gradient(X, y, parameters)
            # Reassign new values to norms, where each element in the norms array is the norm of each
            # matrix of weights (one such matrix between neural layers), regularization included
            if regularization_method == "l1":
                norms = np.array([np.linalg.norm(epoch_gradient[i] + self.regularization_strength
                                                 * np.sign(parameters[i])) for i in range(len(parameters))])
            elif regularization_method == "l2":
                norms = np.array([np.linalg.norm(epoch_gradient[i] +
                                                 (2 * self.regularization_strength * parameters[i]))
                                  for i in range(len(parameters))])
            else:
                norms = np.array([np.linalg.norm(epoch_gradient[i])
                                  for i in range(len(parameters))])

            epoch_count += 1

        return parameters

# Class 2 of 2
class MLP():

    def __init__(self, HU, HL, activation_function, final_layer_activation_function,
                 activation_function_derivative, initialization_method = "None"):
        """
        Initializes a multilayer perceptron model (scratch implementation)
        :param HU: Number of hidden units
        :param HL: Number of hidden layers
        :param activation_function: Activation function of choice
        :param final_layer_activation_function: Final layer activation function of choice
        :param activation_function_derivative: Activation function derivative (must match activation function)
        :param initialization_method: String, either "glorot" or "he", else 0.01 is used
        """
        self.HU = HU
        self.HL = HL
        self.activation_function = activation_function
        self.final_layer_activation_function = final_layer_activation_function
        self.activation_function_derivative = activation_function_derivative
        self.parameters = None  # Later updated via gradient descent algorithm
        self.initialization_method = initialization_method

        self.dropout_rate = None   # Will be initialized via the "fit" function

    def fit(self, X, y, optimizer, regularization_method, dropout_rate = 0):
        """"
        :param X: Input
        :param y: Labels
        :param optimizer: Gradient descent optimizer object
        :param regularization_method: String, either "l1" or "l2"
        :param dropout_rate: Dropout rate used for dropout in the MLP model; defaults to 0, i.e., no dropout
        """
        if dropout_rate < 0 or dropout_rate > 1:
            raise ValueError("Dropout rate should be between 0 and 1")
        self.dropout_rate = dropout_rate
        N, D = X.shape
        nb_classes = y.shape[1]

        # Initially wanted to have the gradient function outside (as a helper function) until I realized some MLP
        # properties (e.g., activation function) were required for it -> just better off using self."..." instead.
        def gradient(x, y, parameters):
            """
            :param x: Initial input features array (N, D)
            :param y: Labels array (N, )
            :param parameters: List containing weights found across MLP model
            :return: List of gradients
            """
            N, D = x.shape
            neurons_history = [x]   # Keep track of neurons + initial input "x" added from the start
            pre_dropout_activations = []   # Later used for activation derivatives
            masks_values = []   # Contains masking values (either "0" or "1") for dropout

            # FORWARD PASS
            input = x   # Initialize the input with desired function parameters
            for i in range(self.HL):
                preactivation = np.dot(input, parameters[i])
                neurons = self.activation_function(preactivation)
                pre_dropout_activations.append(neurons)

                if self.dropout_rate > 0:
                    # Create an array of mask values, where the probability p corresponds to the dropout rate
                    masks = (rng.random(neurons.shape) >= self.dropout_rate) # All true/false
                    masks = masks.astype(int) # Converted to integers (0, or 1)
                else:
                    # Returns an array with shape of "neurons" with all "1". This is basically equivalent to
                    # no dropout at all since we'll multiply everything by 1 (i.e., all weights stay present)
                    masks = np.ones_like(neurons)

                masks_values.append(masks)

                # Arrays multiplication; some weights will get masked as a result if dropout is activated
                input = neurons * masks   # input for next round, i.e., output at layer is input for next layer
                neurons_history.append(input)

            # Compute output prediction ŷ via the last neuron and weight before output layer
            y_hat = self.final_layer_activation_function(np.dot(neurons_history[self.HL], parameters[self.HL]))

            # BACKWARD PASS (BACKPROPAGATION)
            # Parameters here are W^{i}, but since they could include bias, we use the term "parameters"
            # In backpropagation, parameters derivatives (or the gradients) are filled within the table from
            # the end to the beginning, so we initialize the list with "None" values and ensure its size
            # corresponds to the number of derivatives (i.e., number of hidden layers + 1, where +1 is to
            # accommodate the output layer)
            parameters_derivatives = [None] * (self.HL + 1)   # List of gradients

            # Backpropagation for output layer (to get things started)
            dy = y_hat - y   # Error at output preactivation (NOT AT ACTIVATION)
            dw = np.dot(neurons_history[self.HL].T, dy) / N   # 1st weights gradient (goes in last table slot)
            dz = np.dot(dy, parameters[self.HL].T)   # Error backpropagated to prev. layer (required by all dw_i)
            parameters_derivatives[self.HL] = dw  # Last slot is attributed dw (computed gradient #1)

            # Backpropagation for all hidden layers.
            for i in range(self.HL - 1, -1, -1):
                # If dropout was chosen in forward pass, make sure it's reflected in the error backpropagated to
                # previous layer, i.e., make sure the masked weights are not having any effect on the previous layer
                dz = dz * masks_values[i]
                # Convert layer's output error through the activation derivative (this turns into error
                # at preactivation stage)
                preactivation_error = dz * self.activation_function_derivative(pre_dropout_activations[i])

                # Gradient for output weights W^{i}, also make sure to average just like for gradient
                # of output layer (see dw just above for loop)
                parameters_derivatives[i] = np.dot(neurons_history[i].T, preactivation_error) / N

                # Pass the error one layer back; reused for next iteration.
                dz = np.dot(preactivation_error, parameters[i].T)  # Weight-proportional output error dist. across hidden units

            return parameters_derivatives   # Since parameters derivatives are the gradients, we return that obviously

        # Weights initialization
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

            # Scaling factor determination: np.random.randn below uses univariate Gaussian distribution
            # (mean 0, variance 1), and we need an "adaptative" variance. Multiplying a PDF by a scaling
            # factor scales the mean and standard dev. by this factor, and the variance is scaled by the
            # square of this factor. Thus, a variance of 2 / (D_in + D_out), i.e., Xavier Glorot, or
            # 2/D_in, i.e., Kaiming He, is obtained by scaling by the square root of those expressions.
            if self.initialization_method == "glorot":
                scaling_factor = np.sqrt(2 / (nb_rows + nb_columns))
            elif self.initialization_method == "he":
                scaling_factor = np.sqrt(2 / nb_rows)
            else:
                scaling_factor = 0.01   # Small default value, follows from code review.

            # np.random.randn samples from univariate Gaussian distribution (i.e., includes
            # negative values as well)
            w = np.random.randn(nb_rows, nb_columns) * scaling_factor
            initial_parameters.append(w)

        # Find parameters via gradient descent algorithm
        self.parameters = optimizer.start(X, y, gradient, initial_parameters, regularization_method)

        return self

    # Done by Adam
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
            x = self.activation_function(z) * (1- self.dropout_rate) # Apply the result to activation function

        # parameters[self.HL] is our final weight, we're applying our final version of x to it
        z = np.dot(x, self.parameters[self.HL])
        # Before giving the result back to the user, we process it through the last activation function
        y_hat = self.final_layer_activation_function(z)

        return y_hat
