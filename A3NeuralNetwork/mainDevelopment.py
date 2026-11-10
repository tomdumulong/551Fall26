import numpy as np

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
    return np.maximum(0, x) + (gamma * np.min(0, x))


# NEED ALL DERIVATIVES OF


# Helper function #1
def evaluate_acc(y, y_hat):
    pass


# Class 1 of 2
class GradientDescent:
    def __init__(self, learning_rate, +?):
        self.learning_rate = learning_rate

    def start(self, ):
        pass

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

    def fit(self, X, Y, optimizer):
        """"
        optimizer is a gradient descent object"""
        N, D = X.shape
        nb_classes = Y.shape[1]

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
            neuron_history = [x]   # Keep track of neurons + initial input "x" added from the start

            # FORWARD PASS
            input = x   # Initialize the input with desired function parameter
            for i in range(self.HL):
                preactivation = np.dot(input, parameters[i])
                neuron = self.activation_function(preactivation)
                input = neuron

                neuron_history.append(neuron)

            # Compute output prediction ŷ via the last neuron and weight before output layer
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
                dz = np.dot(preactivation_error, parameters[i].T)  # Weight-proportional output error dist. across hidden units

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
        self.parameters = optimizer.start(gradient, X, Y, initial_parameters)

        return self

    def predict(self):
        pass