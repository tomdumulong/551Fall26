import numpy as np

# Activation function #1
def logistic(x):
    """
    Defines the standard sigmoid logistic function of the form 1/(1+exp(-x)).
    :param x: Independent variable
    :return: Float
    """
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    return np.exp(x) / sum(np.exp(x))

# Activation function #2
def hyperbolic_tangent(x):
    return (2 * logistic(x)) - 1

# Activation function #3
def ReLU(x):
    return np.maximum(0, x)

# Activation function #4
def leaky_relu(x, gamma = 0.02):
    # gamma at 0.02 by default, but this could be a hyperparameter
    return np.maximum(0, x) + (gamma * np.min(0, x))


# Helper function #1
def evaluate_acc(y, y_hat):
    pass


# Class 1 of 2
class GradientDescent:
    def __init__(self, learning_rate, ):
        self.learning_rate = learning_rate

    def start(self, ):

# Class 2 of 2
class MLP():
    """"
    hell
    """
    def __init__(self, X, HU, HL, SGD, activation_function, final_layer_activation_function):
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
        self.SGD = SGD
        self.activation_function = activation_function
        self.final_layer_activation_function = final_layer_activation_function
        self.parameters = None  # Later updated via gradient descent algorithm

    def fit(self, X, Y, optimizer):
        """"
        optimizer is a gradient descent object"""
        N, D = X.shape

        # Initially wanted to have the gradient function outside (as a helper function) until I realized some MLP
        # properties (e.g., activation function) were required for it -> just better off using self."..." instead.
        def gradient(x, y, parameters):
            """
            # Parameters could be weights, but also biases, need description
            :param x:
            :param y:
            :param parameters:
            :return:
            """
            N, D = x.shape
            input = x
            neuron_history = []   # Keep track of neurons (could be useful for future reference)

            # Forward pass
            for i in range(self.HL):
                preactivation = np.dot(input, parameters[i] - 1)
                neuron = self.activation_function(preactivation)
                input = neuron

                neuron_history.append(neuron)

            # Compute output prediction ŷ via the last neuron and weight before output layer
            last_index = self.HL - 1
            y_hat = self.final_layer_activation_function(np.dot(neuron_history[last_index],
                                                                self.parameters[last_index]))

            # Backward pass (backpropagation)


        initial_parameters = []
        for i in range(self.HL + 1):
            w = np.random.rand() * 0.01   # Initializes via random (small) weights to avoid symmetry in NN.
            initial_parameters.append(w)

        # Find parameters via gradient descent algorithm
        self.parameters = optimizer.start(gradient, X, Y, initial_parameters)

        return self

    def predict(self):
        pass