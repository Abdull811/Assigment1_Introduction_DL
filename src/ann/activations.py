
import numpy as np
# Activation function forward & backward
# ReLu Function
class Relu:
    def forward(self, z):
        self.z = z
        return np.maximum(0,z)

    def backward(self,da):
        return da * (self.z > 0)

# Sigmoid function
class Sigmoid:
    def forward(self,z):
       self.a = 1 / (1 + np.exp(-z))
       return self.a

    def backward(self, da):
       return da * self.a * (1 - self.a)

# Tanh function
class Tanh:
   def forward(self, z):
      self.a = np.tanh(z)
      return self.a

   def backward(self, da):
       return da * (1- self.a ** 2)

# Softmax function
class Softmax:
    def forward(self,z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(z)
        self.a = exp / np.sum(exp, axis=1, keepdims=True)
        return self.a
