import neat_core
import jax_neat
import datasets
import visualize
import numpy as np
import random
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import os
from neat_core import MAX_NODES

# --- CONFIGURATION ---
DATASET_NAME = "spiral"
GENERATIONS = 100       
POP_SIZE = 128          
TRAIN_STEPS = 100      
LEARNING_RATE = 0.01    
SAVE_INTERVAL = 1    
RESULT_DIR = "history"  
# ---------------------

def get_data(name):
    if name == "circle": return datasets.get_circle()
    if name == "xor": return datasets.get_xor()
    if name == "spiral": return datasets.get_spiral(n=10000) 
    raise ValueError(f"Unknown dataset: {name}")

# --- CPU Verification Function (The Source of Truth) ---
def verify_cpu(genome, X, y):
    """Run the network on CPU to verify performance truthfully."""
    correct = 0
    data = genome.to_jax_data()
    w_mat = data['w_matrix']
    biases = data['biases']
    masks = data['node_mask']
    acts = data['act_types']
    n_in = data['n_in']
    n_out = data['n_out']
    
    # Randomly sample 200 points for speed
    indices = np.random.choice(len(X), min(200, len(X)), replace=False)
    
    for idx in indices:
        state = np.zeros(MAX_NODES)
        state[:n_in] = X[idx]
        
        for _ in range(8): # Max Depth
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
            
            new_state[:n_in] = X[idx] 
            state = new_state
            
        pred = state[n_in : n_in + n_out][0]
        label = 1.0 if pred > 0.5 else 0.0
        if label == y[idx]: correct += 1
        
    return correct / len(indices)

def main():
    print(f"--- JAX Backprop NEAT: {DATASET_NAME.upper()} (Truth Mode) ---")
    
    os.makedirs(RESULT_DIR, exist_ok=True)
    
    # 1. Data Setup
    X_all, y_all = get_data(DATASET_NAME)
    X_np, y_np = np.array(X_all), np.array(y_all)
    
    # Train/Test Split
    indices = np.random.permutation(len(X_np))
    split = int(len(X_np) * 0.8)
    idx_train, idx_test = indices[:split], indices[split:]
    
    X_train = jnp.array(X_np[idx_train])
    y_train = jnp.array(y_np[idx_train])
    X_test = jnp.array(X_np[idx_test])
    y_test = jnp.array(y_np[idx_test])
    
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    
    input_dim = 2
    output_dim = 1
    
    # 2. Population Init
    innov_db = neat_core.InnovationDB()
    population = []
    for _ in range(POP_SIZE):
        g = neat_core.Genome(input_dim, output_dim, innov_db)
        for _ in range(5): g.add_connection_mutation()
        for _ in range(2): g.add_node_mutation()
        population.append(g)

    best_genome = None

    for gen in range(GENERATIONS):
        # A. Prepare JAX Data
        batch_w, batch_b, batch_act, batch_mask = [], [], [], []
        for g in population:
            data = g.to_jax_data()
            batch_w.append(data['w_matrix'])
            batch_b.append(data['biases'])
            batch_act.append(data['act_types'])
            batch_mask.append(data['node_mask'])
            
        pop_w = jnp.stack(batch_w)
        pop_b = jnp.stack(batch_b)
        pop_act = jnp.stack(batch_act)
        pop_mask = jnp.stack(batch_mask)
        
        # B. Run Training (Backprop)
        print(f"Gen {gen}: Training...", end="", flush=True)
        
        # We ignore JAX's returned accuracy since it's suspect.
        (final_w, final_b, _, _) = jax_neat.train_population_jit(
            pop_w, pop_b, pop_act, pop_mask,
            input_dim, output_dim,
            X_train, y_train,   # Train
            X_train, y_train,   # Eval (Ignored)
            steps=TRAIN_STEPS, lr=LEARNING_RATE
        )
        
        # C. Honest Evaluation using CPU
        scored_pop = []
        np_w = np.array(final_w)
        np_b = np.array(final_b)
        
        best_train_acc = 0.0
        
        for i, g in enumerate(population):
            g.update_from_jax(np_w[i], np_b[i])
            
            # Verify on Train Set (Trusted Metric)
            train_acc = verify_cpu(g, np.array(X_train), np.array(y_train))
            best_train_acc = max(best_train_acc, train_acc)
            
            # Fitness logic
            complexity = len(g.conns) * 0.0002
            fitness = (train_acc ** 3) - complexity
            scored_pop.append((g, fitness))
            
        scored_pop.sort(key=lambda x: x[1], reverse=True)
        best_genome = scored_pop[0][0]
        
        # D. Verify on Test Set
        test_acc = verify_cpu(best_genome, np.array(X_test), np.array(y_test))
        
        print(f" Done. | REAL Train Acc: {best_train_acc:.2%} | REAL Test Acc: {test_acc:.2%}")

        # --- SAVE HISTORY ---
        if gen % SAVE_INTERVAL == 0:
            net_path = f"{RESULT_DIR}/gen_{gen:03d}_net.png"
            bound_path = f"{RESULT_DIR}/gen_{gen:03d}_bound.png"
            visualize.draw_net(best_genome, filename=net_path)
            visualize.plot_decision_boundary(best_genome, np.array(X_test), np.array(y_test), filename=bound_path)
        
        if test_acc > 0.99:
            print(f"\nSolved! CPU Verification confirmed {test_acc:.2%} accuracy.")
            neat_core.save_genome(best_genome, "best_genome.json")
            break
            
        # E. Reproduction
        cutoff = int(POP_SIZE * 0.2)
        new_pop = [x[0] for x in scored_pop[:cutoff]]
        while len(new_pop) < POP_SIZE:
            parent = random.choice(scored_pop[:cutoff*2])[0]
            child = parent.copy()
            if random.random() < 0.7: child.add_connection_mutation()
            if random.random() < 0.3: child.add_node_mutation()
            if random.random() < 0.1: child.mutate_act()
            new_pop.append(child)
        population = new_pop

    print("\n--- Evolution Complete ---")
    neat_core.save_genome(best_genome, "best_genome.json")

if __name__ == "__main__":
    main()