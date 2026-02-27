
import numpy as np
from src.ann.neural_layer import NeuralLayer
from src.ann.activations import Relu, Sigmoid, Tanh, Softmax
from src.ann.objective_functions import CrossEntropyLoss, MSELoss

class NeuralNetwork:
     def __init__(self, input_dim, hidden_sizes, activation, weight_init, loss):
         self.layers = [] # To store all layers
         self.activations = [] # To store activation function
         dims = [input_dim] + hidden_sizes + [10] # List of layer dimension

         for i in range(len(dims) - 1): # Create hidden layer
             self.layers.append(NeuralLayer(dims[i], dims[i+1], weight_init))
             # Activation function after each hidden layer
             if i < len(dims) - 2:
               if activation == 'relu':
                  self.activations.append(Relu())
               elif activation == 'sigmoid':
                   self.activations.append(Sigmoid())
               elif activation == 'tanh':
                   self.activations.append(Tanh())

         self.softmax = Softmax() # Last layer for classification
         # Loss function
         if loss == "cross_entropy":
            self.loss_fn = CrossEntropyLoss()
         else:
             self.loss_fn = MSELoss()

     # Forward Propagation (Input > compute prediction)
     def forward(self, x): # Hidden layer
         for u, activation in zip(self.layers[:-1], self.activations):
            x = activation.forward(u.forward(x))

         logits = self.layers[-1].forward(x) # Last layer (Softmax)
         return self.softmax.forward(logits)

      # Backward Propagation
     def backward(self, weight_decay):
         dz = self.loss_fn.backward() # Gradient of loss function
         da = self.layers[-1].backward(dz, weight_decay) # backward propagation for last layer

         # For hidden layers
         for i in reversed(range(len(self.activations))):
             dz = self.activations[i].backward(da) # Compute gradient of activation
             da = self.layers[i].backward(dz, weight_decay) # compute gradient of neural layer
