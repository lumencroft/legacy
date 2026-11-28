import numpy as np
import jax.numpy as jnp
from sklearn.datasets import make_circles

def get_circle(n=1000):
    X, y = make_circles(n_samples=n, noise=0.1, factor=0.5)
    return jnp.array(X, dtype=jnp.float32), jnp.array(y, dtype=jnp.float32)

def get_xor(n=1000):
    # Add some noise to XOR to make it learnable/robust
    X = np.random.uniform(low=-1.0, high=1.0, size=(n, 2))
    y = np.zeros(n)
    for i in range(n):
        if (X[i, 0] > 0 and X[i, 1] > 0) or (X[i, 0] < 0 and X[i, 1] < 0):
            y[i] = 0
        else:
            y[i] = 1
    # Add slight separation gap or noise
    return jnp.array(X, dtype=jnp.float32), jnp.array(y, dtype=jnp.float32)

def get_spiral(n=10000):
    theta = np.sqrt(np.random.rand(n)) * 2 * np.pi
    r_a = 2 * theta + np.pi
    data_a = np.array([np.cos(theta) * r_a, np.sin(theta) * r_a]).T
    x_a = data_a + np.random.randn(n, 2) * 0.2

    r_b = -2 * theta - np.pi
    data_b = np.array([np.cos(theta) * r_b, np.sin(theta) * r_b]).T
    x_b = data_b + np.random.randn(n, 2) * 0.2

    res_a = np.append(x_a, np.zeros((n, 1)), axis=1)
    res_b = np.append(x_b, np.ones((n, 1)), axis=1)

    res = np.append(res_a, res_b, axis=0)
    np.random.shuffle(res)

    # Normalize to -1..1 range roughly
    X = res[:, :2] / 15.0 
    y = res[:, 2]
    
    return jnp.array(X, dtype=jnp.float32), jnp.array(y, dtype=jnp.float32)