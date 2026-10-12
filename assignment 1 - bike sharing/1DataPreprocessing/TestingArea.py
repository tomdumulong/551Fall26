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