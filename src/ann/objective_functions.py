
import numpy as np
class CrossEntropyLoss:
     # Forward (-1/N *sum(y_lab*log(y_pred)))
     def forward(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        m = y_true.shape[0]
        return -np.sum(y_true * np.log(y_pred + 1e-8)) / m

     def backward(self):
         m = self.y_true.shape[0]
         return (self.y_pred - self.y_true) / m

class MSELoss:
  # Forward (1/N * sum((y_lab - y_pred)**2)
     def forward(self, y_true, y_pred):
         self.y_true = y_true
         self.y_pred = y_pred
         m = y_true.shape[0]
         return np.sum((y_true - y_pred) ** 2) / m

     def backward(self):
         m = self.y_true.shape[0]
         return 2 * (self.y_pred - self.y_true) / m
