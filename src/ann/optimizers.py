
import numpy as np
# Stochastic Gradient Descent (SGD)
class SGD:
    def __init__(self, lr):
       self.lr = lr # lr = learning rate

    # Update function: w = w - lr * grad_w : For weight and grad_b for bias
    def update(self, layers):
         for i in layers:
          i.w -= self.lr * i.grad_w # Updates of weight
          i.b -= self.lr * i.grad_b # Updates of bias

# Adaptive Momentum Estimation (Adam Optimizer)
class Adam:
     def __init__(self, lr, bet1=0.9, bet2=0.999, eps=1e-8):
        self.lr = lr # Learning rate
        self.bet1 = bet1 # Momentum parameter
        self.bet2 = bet2 # Root mean squared propagation parameter
        self.eps = eps # Small number
        self.avg = {} # Store mean of gradients
        self.v = {} # Store mean of square gradients
        self.t = 0 # Time step counter

     def update(self, layers):
        self.t += 1
        for i, k in enumerate(layers):
           # Initial momentum values for each layer
           if i not in self.avg:
              self.avg[i] = {"w": np.zeros_like(k.w),
                           "b": np.zeros_like(k.b)}
              self.v[i] = {"w": np.zeros_like(k.w),
                           "b": np.zeros_like(k.b)}

           # Momentum update: w_t+1 = w_t -lr*m_t
           # m_t = bet1*m_t-1 + (1-bet1)*dl_dw_t
           self.avg[i]['w'] = self.bet1 * self.avg[i]['w'] + (1 - self.bet1) * k.grad_w
           self.avg[i]['b'] = self.bet1 * self.avg[i]['b'] + (1 - self.bet1) * k.grad_b

           # Root mean square propagation (RMSprop) update
           # w_t+1 = w_t - (lr/(v_t + eps)**0.5)*dl_dw_t
           # v_t = bet2*v_t-1 + (1-bet2)*(dl_dw_t)**2
           self.v[i]['w'] = self.bet2 * self.v[i]['w'] + (1 - self.bet2)*(k.grad_w ** 2)
           self.v[i]['b'] = self.bet2 * self.v[i]['b'] + (1 - self.bet2)*(k.grad_b ** 2)

           # Bias correction (m_t = m_t/(1-bet1^t))
           avg_hat_w = self.avg[i]['w'] / (1 - self.bet1 ** self.t)
           avg_hat_b = self.avg[i]['b'] / (1 - self.bet1 ** self.t)

           v_hat_w = self.v[i]['w'] / (1 - self.bet2 ** self.t)
           v_hat_b = self.v[i]['b'] / (1 - self.bet2 ** self.t)

           # Finally weights and bias update
           k.w -=  self.lr * avg_hat_w / (np.sqrt(v_hat_w) + self.eps)
           k.b -=  self.lr * avg_hat_b / (np.sqrt(v_hat_b) + self.eps)
