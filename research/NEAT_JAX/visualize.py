import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import jax
import jax.numpy as jnp
from functools import partial
import jax_neat

def draw_net(genome, filename="network_view.png"):
    """
    Draws the neural network topology using NetworkX.
    """
    g = nx.DiGraph()
    
    # Add Nodes with colors
    colors = []
    for n in genome.nodes.values():
        g.add_node(n.id)
        if n.type == 'in': colors.append('skyblue')
        elif n.type == 'out': colors.append('salmon')
        else: colors.append('lightgray')
            
    # Add Edges
    for c in genome.conns.values():
        if c.enabled:
            g.add_edge(c.in_id, c.out_id, weight=c.weight)

    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(g, seed=42)
    
    # Draw logic
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=500)
    nx.draw_networkx_labels(g, pos)
    
    edges = g.edges(data=True)
    weights = [e[2]['weight'] for e in edges]
    edge_colors = ['green' if w > 0 else 'red' for w in weights]
    widths = [min(abs(w), 3.0) for w in weights]
    
    nx.draw_networkx_edges(g, pos, edge_color=edge_colors, width=widths, arrows=True)
    
    plt.title("Evolved Network Topology")
    plt.savefig(filename)
    print(f"Network topology saved to {filename}")
    plt.close()

def plot_decision_boundary(genome, X, y, filename="decision_boundary.png"):
    """
    Plots the decision boundary of the genome on the dataset.
    """
    # 1. Prepare JAX function
    data = genome.to_jax_data()
    params = (data['w_matrix'], data['biases'])
    config = (data['act_types'], data['node_mask'], data['n_in'], data['n_out'])
    
    # JIT compile inference
    @jax.jit
    def predict(input_batch):
        return jax.vmap(partial(jax_neat.forward_pass, params, config))(input_batch)

    # 2. Create Meshgrid
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.05
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # 3. Predict
    mesh_input = jnp.c_[xx.ravel(), yy.ravel()]
    Z = predict(mesh_input)
    Z = np.array(Z).reshape(xx.shape)
    
    # 4. Plot
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdBu, alpha=0.8)
    
    # Plot data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdBu_r, edgecolors='k')
    
    plt.title("Decision Boundary")
    plt.savefig(filename)
    print(f"Decision boundary saved to {filename}")
    plt.close()