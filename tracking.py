
#Demonstrating Batch vs. Stochastic vs. Mini-Batch GD on a synthetic 2D regression dataset with visual trajectory tracking.
import numpy as np
import matplotlib.pyplot as plt
import torch

# 1. Generate Synthetic Dataset
np.random.seed(42)
N = 300
X = np.random.randn(N, 2)
true_w = np.array([[2.0], [-3.0]])
true_b = 1.0
y = X @ true_w + true_b + 0.1 * np.random.randn(N, 1)

def run_gd_variant(X, y, mode="batch", batch_size=32, lr=0.05, epochs=30):
    N, D = X.shape
    w = np.zeros((D, 1))
    b = 0.0
    history = []
    
    for epoch in range(epochs):
        indices = np.random.permutation(N)
        X_shuf, y_shuf = X[indices], y[indices]
        
        if mode == "batch":
            batches = [(X, y)]
        elif mode == "sgd":
            batches = [(X_shuf[i:i+1], y_shuf[i:i+1]) for i in range(N)]
        elif mode == "mini_batch":
            batches = [(X_shuf[i:i+batch_size], y_shuf[i:i+batch_size]) 
                       for i in range(0, N, batch_size)]
            
        for X_b, y_b in batches:
            y_pred = X_b @ w + b
            error = y_pred - y_b
            grad_w = (2 / len(X_b)) * (X_b.T @ error)
            grad_b = (2 / len(X_b)) * np.sum(error)
            
            w -= lr * grad_w
            b -= lr * grad_b
            
        # Compute loss on entire set after epoch
        epoch_loss = np.mean((X @ w + b - y) ** 2)
        history.append((epoch_loss, w.copy()))
        
    return history

hist_batch = run_gd_variant(X, y, mode="batch", lr=0.05, epochs=40)
hist_sgd = run_gd_variant(X, y, mode="sgd", lr=0.01, epochs=40) # Lower LR for stability
hist_mini = run_gd_variant(X, y, mode="mini_batch", batch_size=32, lr=0.05, epochs=40)

# Summary of Convergence
print(f"Batch GD Final Loss:      {hist_batch[-1][0]:.5f}")
print(f"SGD Final Loss:           {hist_sgd[-1][0]:.5f}")
print(f"Mini-Batch GD Final Loss: {hist_mini[-1][0]:.5f}")
