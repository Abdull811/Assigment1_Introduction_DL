
import numpy as np

# Fully connected layer of MLP
# Perfom liner z = wx + b and store gradiend during back propagation
class NeuralLayer:
    def __init__(self, input_dim, output_dim, weight_init):
       # Weight initialization
       if weight_init == "random":
          self.w = np.random.randn(input_dim, output_dim).astype(np.float32) * 0.01 # Random initialization
       elif weight_init == "xavier":
          self.w = (np.random.randn(input_dim, output_dim)  * np.sqrt(2.0 / (input_dim + output_dim))).astype(np.float32) # Xavier: Variance stability
       elif weight_init == "zeros":
          self.w = np.zeros((input_dim, output_dim))  
       else:
           raise ValueError("Weight_init is either random, xavier or zeros")     

       # Bias initialization
       self.b = np.zeros((1, output_dim), dtype=np.float32)

    # Forward pass of the layer
    def forward(self, x):
        self.x = x  # Store input of gradient
        return x @ self.w + self.b # Linear equation

    # Backward pass of the layer
    def backward(self, dz, weight_decay):
        m = self.x.shape[0] # Batch size
        self.grad_w = (self.x.T @ dz) / m + (weight_decay / m) * self.w # Derivatives of weight
        self.grad_b = np.sum(dz, axis=0, keepdims=True) / m # Derivaties of bias
        return dz @ self.w.T
