class TestingArea:
    def __init__(self, param1):
        self.param1 = param1

    def call(self):
        print("your value is " + str(self.param1))



x = TestingArea(15)
x.call()

print("TOM")
import numpy as np
t = np.array([1,2,3,4])
print(t.shape[0])


# def l2_cross_entropy_loss_function(Y, y_hat, regularization_strength, W, bias):
#     """
#     Defines the L2 regularized cross-entropy loss function used for logistic regression.
#     :param Y: Actual labels
#     :type Y: np.array
#     :param y_hat: Predicted labels
#     :type y_hat: np.array
#     :param regularization_strength: L2 regularization strength hyperparameter (denoted as λ in class notes)
#     :type regularization_strength: float
#     :param W: Weights
#     :type W: np.array
#     :param bias: Boolean value that indicates whether bias was initially added.
#     :type bias: bool
#     """
#     if np.shape(Y) != np.shape(y_hat):
#         raise ValueError("Y and y_hat must have same shape to avoid NxN array")
#
#     if bias:
#         penalty = (regularization_strength / 2) * np.sum(np.square(W[:-1]))
#     else:
#         penalty = (regularization_strength / 2) * np.sum(np.square(W))
#
#     standard_function = np.mean(-Y * np.log(y_hat) - (1-Y)*np.log(1 - y_hat))
#     regularized_function = standard_function + penalty
#
#     return regularized_function


def test(a,b,c):
    """
    fucko just trying to cut the line
    cleanly
    :param a: something along a line that is
              too long
    :param b: another something
    :param c: and one more something
    :return: None
    """