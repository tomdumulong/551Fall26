import numpy as np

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
            neuron_history = []  # Keep track of neurons (useful for future reference)

            # Forward pass
            input = x  # Initialize the input with desired function parameter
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
            parameters_derivatives = []
            dy = y_hat - y[last_index]  # Output layer gradient
            for i in range(self.HL, -1, -1):
                dw = np.dot(neuron_history[i].T, dy) / N  # Gradient for output weights W^{i}
                dz = np.outer(dy, parameters[i])  # Weight-proportional output error dist. across hidden units

        initial_parameters = []
        for i in range(self.HL + 1):
            w = np.random.rand() * 0.01  # Initializes via random (small) weights to avoid symmetry in NN.
            initial_parameters.append(w)

        # Find parameters via gradient descent algorithm
        self.parameters = optimizer.start(gradient, X, Y, initial_parameters)

        return self