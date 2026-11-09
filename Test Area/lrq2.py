import pandas as pandas

# import numpy as np
#
# class LinearRegression:
#     def __init__(self, add_bias=True):
#         """
#         Initialize Linear Regression model.
#
#         Parameters:
#         add_bias: if True, adds an intercept term (bias/w_0) to the model
#         """
#         self.add_bias = add_bias
#         pass
#
#     def fit(self, x, y):
#         """
#         Fit the linear regression model by computing optimal weights.
#
#         Parameters:
#         x: input features, shape (N,) or (N, D) where N=samples, D=features
#         y: target values, shape (N,)
#         """
#         # If x is 1D (shape: (N,)), convert to 2D column vector (shape: (N, 1))
#         # x[:, None] adds a new axis, transforming (N,) -> (N, 1)
#         if x.ndim == 1:
#             x = x[:, None]
#
#         N = x.shape[0]  # Number of samples
#
#         if self.add_bias:
#             # Add bias feature: append a column of ones to x
#             # np.ones(N) creates array [1, 1, ..., 1] of length N
#             # np.column_stack horizontally stacks x and the ones column
#             # Result: if x is (N, D), new x is (N, D+1)
#             x = np.column_stack([x, np.ones(N)])
#
#         # Solve the least squares problem: minimize ||xw - y||^2
#         # This is equivalent to: w = (x^T x)^-1 x^T y
#         # np.linalg.lstsq is more numerically stable than computing inverse directly
#         # [0] extracts the solution (lstsq returns multiple values)
#         self.w = np.linalg.lstsq(x, y, rcond=None)[0]
#
#         return self
#
#     def predict(self, x):
#         """
#         Predict target values for input x using learned weights.
#
#         Parameters:
#         x: input features, shape (N,) or (N, D)
#
#         Returns:
#         yh: predicted values, shape (N,)
#         """
#         if self.add_bias:
#             # Note: This assumes x has the same number of samples as training data
#             # This will cause an error - should use x.shape[0] instead of N
#             x = np.column_stack([x, np.ones(x.shape[0])])
#
#         # Matrix multiplication: x @ w computes predictions
#         # If x is (N, D+1) and w is (D+1,), result is (N,)
#         yh = x @ self.w
#
#         return yh
#
#
#
# model = LinearRegression()
# X = np.array([[1], [1], [2], [3], [3]])
# y = np.array([[1], [2], [2], [2], [3]])
#
# yh = model.fit(X,y).predict(X)
# print(yh.)


url = "https://raw.githubusercontent.com/tomdumulong/551-Datasets/refs/heads/main/day.csv"

test_dataset = pandas.read_csv(url)

print(test_dataset.head(10))
print(test_dataset.describe())


def twoSum(self, nums, target):
    """
    :type nums: List[int]
    :type target: int
    :rtype: List[int]
    """

    for i in nums:
        for j in nums[i + 1:]:
            if i + j == target:
                # if i = j:
                #  pass
                return [nums.index(i), nums.index(j)]

