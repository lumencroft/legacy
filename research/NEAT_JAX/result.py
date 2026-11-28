import neat_core
import jax_neat
import datasets
import jax.numpy as jnp
import numpy as np
import os
import jax
from functools import partial

def verify():
    if not os.path.exists("best_genome.json"):
        print("Error: best_genome.json not found. Run main.py first.")
        return

    # 1. Load the Saved Genome
    print(">>> Loading 'best_genome.json'...")
    # We need a dummy DB to instantiate the genome class, though we won't mutate it here
    innov_db = neat_core.InnovationDB() 
    genome = neat_core.load_genome("best_genome.json", innov_db)
    
    # 2. Convert to JAX format (Weights/Biases/Masks)
    data = genome.to_jax_data()
    params = (data['w_matrix'], data['biases'])
    config = (data['act_types'], data['node_mask'], data['n_in'], data['n_out'])
    
    # 3. Load the Spiral Dataset (Freshly generated)
    print(">>> Generating fresh Spiral Dataset (1000 points)...")
    X_all, y_all = datasets.get_spiral(n=1000)
    
    # 4. Define Prediction Function
    @jax.jit
    def predict_one(x):
        # Forward pass returns an array [output], we want the float
        pred_array = jax_neat.forward_pass(params, config, x)
        return pred_array[0]

    # 5. Check Individual Samples
    print("\n" + "="*85)
    print(f" {'IDX':<5} | {'Coordinates (X, Y)':<22} | {'Ground Truth':<12} | {'Prediction':<10} | {'Status'}")
    print("="*85)
    
    correct_count = 0
    # Let's check 20 random points, not just the first 20 (which might be sorted)
    indices = np.random.choice(len(X_all), 20, replace=False)
    
    for i in indices:
        x_in = X_all[i]
        y_true = y_all[i]
        
        # Run Network
        prob = float(predict_one(x_in))
        
        # Threshold at 0.5
        pred_label = 1.0 if prob > 0.5 else 0.0
        is_correct = (pred_label == y_true)
        if is_correct: correct_count += 1
        
        status = "✅ OK" if is_correct else "❌ FAIL"
        
        # Formatting for cleaner output
        coord_str = f"({x_in[0]:.4f}, {x_in[1]:.4f})"
        conf_str = f"{prob:.4f}"
        
        print(f" {i:<5} | {coord_str:<22} | {int(y_true):<12} | {conf_str:<10} | {status}")

    print("-" * 85)
    print(f"Sample Accuracy: {correct_count}/20")

    # 6. Global Double-Check
    print("\n>>> Running Full Dataset Verification (1000 samples)...")
    
    # Vectorized prediction for speed
    preds = jax.vmap(partial(jax_neat.forward_pass, params, config))(X_all)
    preds = jnp.squeeze(preds)
    
    # Hard accuracy
    predictions = (preds > 0.5)
    accuracy = jnp.mean(predictions == y_all)
    
    print(f"Global Accuracy on Fresh Data: {accuracy:.2%}")
    
    if accuracy > 0.99:
        print("\n[Conclusion] The network is legitimate.") 
        print("Reason: 800 steps of Gradient Descent on a small valid topology is sufficient to solve this Spiral.")
    else:
        print("\n[Conclusion] The network failed on fresh data. The 100% earlier was likely overfitting.")

if __name__ == "__main__":
    verify()