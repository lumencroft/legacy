import jax
import jax.numpy as jnp
import optax
from jax import jit, vmap, lax
import numpy as np
from functools import partial

# Import configs
from neat_core import MAX_NODES, MAX_DEPTH

# ---- 1. Activation Functions ----
def get_activation(x, type_idx):
    return lax.switch(type_idx, [
        lambda z: jnp.tanh(z),
        lambda z: jax.nn.relu(z),
        lambda z: jax.nn.sigmoid(z),
        lambda z: jnp.sin(z),
    ], x)

# ---- 2. Static Forward Pass ----
def forward_pass(params, constant_config, x):
    w_matrix, biases = params
    act_types, node_mask, n_in, n_out = constant_config
    
    state = jnp.zeros((MAX_NODES,))
    state = state.at[:n_in].set(x)
    
    def step(curr_state, _):
        pre_act = jnp.dot(curr_state, w_matrix) + biases
        new_state = vmap(get_activation)(pre_act, act_types)
        new_state = new_state * node_mask
        new_state = new_state.at[:n_in].set(x)
        return new_state, None

    final_state, _ = lax.scan(step, state, None, length=MAX_DEPTH)
    return final_state[n_in : n_in + n_out]

# ---- 3. Loss Function ----
def loss_fn(params, constant_config, x_batch, y_batch):
    preds = vmap(partial(forward_pass, params, constant_config))(x_batch)
    preds = jnp.squeeze(preds)
    # [CRITICAL FIX] Ensure shapes match for loss calculation
    y_batch = jnp.squeeze(y_batch) 
    
    eps = 1e-7
    preds = jnp.clip(preds, eps, 1.0 - eps)
    bce = -jnp.mean(y_batch * jnp.log(preds) + (1 - y_batch) * jnp.log(1 - preds))
    return bce

# ---- 4. Training Step ----
def train_single_genome(w_init, b_init, const_act, const_mask, n_in, n_out, X, y, steps, lr):
    params = (w_init, b_init)
    constant_config = (const_act, const_mask, n_in, n_out)
    
    opt = optax.adam(lr)
    opt_state = opt.init(params)
    
    def update_step(carry, _):
        params, opt_s, key = carry
        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (32,), 0, X.shape[0])
        bx, by = X[idx], y[idx]
        loss, grads = jax.value_and_grad(loss_fn)(params, constant_config, bx, by)
        updates, new_opt_s = opt.update(grads, opt_s)
        new_params = optax.apply_updates(params, updates)
        return (new_params, new_opt_s, key), loss

    key = jax.random.PRNGKey(0)
    (final_params, _, _), _ = lax.scan(update_step, (params, opt_state, key), None, length=steps)
    return final_params

# ---- 5. Global Evaluation (버그 수정됨) ----
def eval_single_genome(w, b, const_act, const_mask, n_in, n_out, X, y):
    params = (w, b)
    constant_config = (const_act, const_mask, n_in, n_out)
    
    # Run on ALL X
    preds = vmap(partial(forward_pass, params, constant_config))(X)
    
    # [CRITICAL FIX] 1D 배열로 강제 변환하여 브로드캐스팅 오류 방지
    preds = jnp.reshape(preds, (-1,))  
    targets = jnp.reshape(y, (-1,))    
    
    # Accuracy
    predictions = jnp.where(preds > 0.5, 1.0, 0.0)
    accuracy = jnp.mean(predictions == targets)
    
    # Loss
    eps = 1e-7
    preds = jnp.clip(preds, eps, 1.0 - eps)
    loss = -jnp.mean(targets * jnp.log(preds) + (1 - targets) * jnp.log(1 - preds))
    
    return loss, accuracy

# ---- 6. Population Trainer ----
@partial(jit, static_argnames=("n_in", "n_out", "steps"))
def train_population_jit(
    pop_w, pop_b, pop_act, pop_mask,
    n_in, n_out,
    X_train, y_train,
    X_eval, y_eval,
    steps=200, lr=0.05
):
    final_params = vmap(
        train_single_genome, 
        in_axes=(0, 0, 0, 0, None, None, None, None, None, None)
    )(pop_w, pop_b, pop_act, pop_mask, n_in, n_out, X_train, y_train, steps, lr)
    
    final_w, final_b = final_params

    final_loss, final_acc = vmap(
        eval_single_genome,
        in_axes=(0, 0, 0, 0, None, None, None, None)
    )(final_w, final_b, pop_act, pop_mask, n_in, n_out, X_eval, y_eval)
    
    return final_w, final_b, final_loss, final_acc