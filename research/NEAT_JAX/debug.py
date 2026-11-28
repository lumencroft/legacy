import neat_core
import jax_neat
import jax.numpy as jnp
import numpy as np
import os
from neat_core import MAX_NODES
import jax

def check():
    print("=== JAX vs CPU Discrepancy Check ===")
    
    if not os.path.exists("best_genome.json"):
        print("Run main.py first to generate a genome.")
        return

    # Load Genome
    innov_db = neat_core.InnovationDB()
    genome = neat_core.load_genome("best_genome.json", innov_db)
    data = genome.to_jax_data()
    
    # Prepare Inputs
    params = (data['w_matrix'], data['biases'])
    config = (data['act_types'], data['node_mask'], data['n_in'], data['n_out'])
    
    # Random Input
    x_in = np.random.uniform(-1, 1, size=(2,)).astype(np.float32)
    print(f"Test Input: {x_in}")
    
    # --- 1. Run JAX Forward ---
    print("\n[JAX Execution]")
    jax_out = jax_neat.forward_pass(params, config, x_in)
    print(f"JAX Output: {jax_out}")
    
    # --- 2. Run CPU Forward ---
    print("\n[CPU Execution]")
    w_mat = data['w_matrix']
    biases = data['biases']
    masks = data['node_mask']
    acts = data['act_types']
    n_in = data['n_in']
    n_out = data['n_out']
    
    state = np.zeros(MAX_NODES)
    state[:n_in] = x_in
    
    for step in range(8): # MAX_DEPTH
        pre = np.dot(state, w_mat) + biases
        new_state = np.zeros_like(state)
        
        for i in range(MAX_NODES):
            if masks[i] == 0: continue
            val = pre[i]
            act = acts[i]
            if act == 0: val = np.tanh(val)
            elif act == 1: val = max(0, val) 
            elif act == 2: val = 1 / (1 + np.exp(-val)) 
            elif act == 3: val = np.sin(val)
            new_state[i] = val
        
        new_state[:n_in] = x_in
        state = new_state
        # Debug print for first few steps
        if step < 2:
            print(f"  Step {step} State Sum: {np.sum(np.abs(state)):.4f}")

    cpu_out = state[n_in : n_in + n_out]
    print(f"CPU Output: {cpu_out}")
    
    # --- Compare ---
    diff = np.abs(jax_out - cpu_out).sum()
    print(f"\nDifference: {diff:.6f}")
    
    if diff < 1e-4:
        print("✅ JAX and CPU match perfectly. The discrepancy is NOT in the forward pass logic.")
    else:
        print("❌ CRITICAL MISMATCH! JAX and CPU calculate differently.")
        print("Possible causes: Activation function implementation, float precision, or initialization.")

if __name__ == "__main__":
    check()