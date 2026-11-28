import random
import math
import json
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np

# Configuration constants for JAX
MAX_NODES = 64   # Maximum nodes allowed in a genome
MAX_DEPTH = 8    # How many times we propagate signal (simulates layers)

@dataclass
class NodeGene:
    id: int
    type: str  # 'in', 'out', 'hid'
    activation: int = 0  # 0:tanh, 1:relu, 2:sigmoid, 3:sin
    bias: float = 0.0

@dataclass
class ConnGene:
    in_id: int
    out_id: int
    weight: float
    enabled: bool
    innov: int

class InnovationDB:
    def __init__(self):
        self.counter = 0
        self.table = {}

    def get(self, in_id, out_id):
        key = (in_id, out_id)
        if key not in self.table:
            self.table[key] = self.counter
            self.counter += 1
        return self.table[key]

class Genome:
    def __init__(self, n_inputs, n_outputs, innovation_db):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.nodes: Dict[int, NodeGene] = {}
        self.conns: Dict[int, ConnGene] = {}
        self.innovation_db = innovation_db
        
        # Initialize Inputs (Type 0: tanh default)
        for i in range(n_inputs):
            self.nodes[i] = NodeGene(i, "in", 0, 0.0)
            
        # Initialize Outputs
        for j in range(n_outputs):
            nid = n_inputs + j
            self.nodes[nid] = NodeGene(nid, "out", 2, 0.0) # 2 = Sigmoid default for output

        self.next_node_id = n_inputs + n_outputs

    def add_connection_mutation(self):
        # Standard NEAT mutation
        node_ids = list(self.nodes.keys())
        if len(node_ids) < 2: return False
        
        for _ in range(20):
            a, b = random.sample(node_ids, 2)
            if a == b: continue
            
            innov = self.innovation_db.get(a, b)
            if innov in self.conns: continue
            
            self.conns[innov] = ConnGene(a, b, random.gauss(0, 1.0), True, innov)
            return True
        return False

    def add_node_mutation(self):
        enabled_conns = [c for c in self.conns.values() if c.enabled]
        if not enabled_conns: return False
        conn = random.choice(enabled_conns)
        conn.enabled = False

        new_id = self.next_node_id
        self.next_node_id += 1
        
        # Add new node (Random activation)
        self.nodes[new_id] = NodeGene(new_id, "hid", random.randint(0, 3), 0.0)

        innov1 = self.innovation_db.get(conn.in_id, new_id)
        innov2 = self.innovation_db.get(new_id, conn.out_id)
        
        self.conns[innov1] = ConnGene(conn.in_id, new_id, 1.0, True, innov1)
        self.conns[innov2] = ConnGene(new_id, conn.out_id, conn.weight, True, innov2)
        return True
    
    def mutate_act(self):
        # Mutate activation function
        hid_nodes = [n for n in self.nodes.values() if n.type == 'hid']
        if not hid_nodes: return
        n = random.choice(hid_nodes)
        n.activation = random.randint(0, 3)

    def copy(self):
        g = Genome(self.n_inputs, self.n_outputs, self.innovation_db)
        g.nodes = {i: NodeGene(**vars(n)) for i, n in self.nodes.items()}
        g.conns = {i: ConnGene(**vars(c)) for i, c in self.conns.items()}
        g.next_node_id = self.next_node_id
        return g

    def to_jax_data(self):
        """
        Returns a dictionary of fixed-size numpy arrays ready for JAX.
        """
        in_ids = sorted([n.id for n in self.nodes.values() if n.type == 'in'])
        out_ids = sorted([n.id for n in self.nodes.values() if n.type == 'out'])
        hid_ids = sorted([n.id for n in self.nodes.values() if n.type == 'hid'])
        
        all_ordered = in_ids + out_ids + hid_ids
        
        if len(all_ordered) > MAX_NODES:
            print(f"WARNING: Genome too large ({len(all_ordered)}). Truncating.")
            all_ordered = all_ordered[:MAX_NODES]
            
        id_map = {nid: i for i, nid in enumerate(all_ordered)}
        
        w_matrix = np.zeros((MAX_NODES, MAX_NODES), dtype=np.float32)
        biases = np.zeros((MAX_NODES,), dtype=np.float32)
        act_types = np.zeros((MAX_NODES,), dtype=np.int32)
        node_mask = np.zeros((MAX_NODES,), dtype=np.float32)
        
        for nid in all_ordered:
            idx = id_map[nid]
            node = self.nodes[nid]
            biases[idx] = node.bias
            act_types[idx] = node.activation
            node_mask[idx] = 1.0
            
        for c in self.conns.values():
            if c.enabled:
                if c.in_id in id_map and c.out_id in id_map:
                    src = id_map[c.in_id]
                    dst = id_map[c.out_id]
                    w_matrix[src, dst] = c.weight
        
        return {
            "w_matrix": w_matrix,
            "biases": biases,
            "act_types": act_types,
            "node_mask": node_mask,
            "n_in": self.n_inputs,
            "n_out": self.n_outputs
        }

    def update_from_jax(self, w_matrix, biases):
        in_ids = sorted([n.id for n in self.nodes.values() if n.type == 'in'])
        out_ids = sorted([n.id for n in self.nodes.values() if n.type == 'out'])
        hid_ids = sorted([n.id for n in self.nodes.values() if n.type == 'hid'])
        all_ordered = in_ids + out_ids + hid_ids
        id_map = {nid: i for i, nid in enumerate(all_ordered)}
        
        for nid, idx in id_map.items():
             if idx < MAX_NODES:
                self.nodes[nid].bias = float(biases[idx])
        
        for c in self.conns.values():
            if c.enabled and c.in_id in id_map and c.out_id in id_map:
                src = id_map[c.in_id]
                dst = id_map[c.out_id]
                if src < MAX_NODES and dst < MAX_NODES:
                    c.weight = float(w_matrix[src, dst])

# ---- Serialization Helpers ----
def save_genome(g: Genome, path: str):
    data = {
        "n_inputs": g.n_inputs, "n_outputs": g.n_outputs,
        "nodes": [vars(n) for n in g.nodes.values()],
        "conns": [vars(c) for c in g.conns.values()],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved genome to {path}")

def load_genome(path: str, innovation_db: InnovationDB) -> Genome:
    with open(path, "r") as f:
        data = json.load(f)
    g = Genome(data["n_inputs"], data["n_outputs"], innovation_db)
    g.nodes = {n["id"]: NodeGene(**n) for n in data["nodes"]}
    g.conns = {c["innov"]: ConnGene(**c) for c in data["conns"]}
    g.next_node_id = max(g.nodes.keys()) + 1
    return g