import torch
import torch.nn as nn
import torch.optim as optim
import copy

class UltimatePrunableXOR(nn.Module):
    def __init__(self, size=6):
        super().__init__()
        self.fc1 = nn.Linear(2, size)
        self.fc2 = nn.Linear(size, 1)
        self.mask = torch.ones(size)

    def forward(self, x):
        h = torch.sigmoid(self.fc1(x))
        h = h * self.mask 
        return torch.sigmoid(self.fc2(h))

if __name__ == "__main__":
    model = UltimatePrunableXOR(size=6)
    optimizer = optim.Adam(model.parameters(), lr=0.05)
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[0.], [1.], [1.], [0.]])

    def get_accuracy():
        return ((model(X) > 0.5).float() == y).sum().item() / 4.0 * 100

    best_state = None
    best_mask = None
    prune_stage = 1

    print("Phase 1: Initialize network with 6 hidden neurons. Starting iterative pruning.")

    while True:
        print(f"\n--- Stage {prune_stage}: Training and Recovery Phase ---")
        
        reached_100 = False
        for epoch in range(3000):
            optimizer.zero_grad()
            loss = nn.MSELoss()(model(X), y)
            loss.backward()
            
            with torch.no_grad():
                if model.fc1.weight.grad is not None:
                    model.fc1.weight.grad *= model.mask.unsqueeze(1)
                    model.fc1.bias.grad *= model.mask
                    model.fc2.weight.grad *= model.mask.unsqueeze(0)
                
            optimizer.step()
            
            if get_accuracy() == 100.0:
                reached_100 = True
                print(f"Epoch {epoch}: 100% Accuracy reached and stabilized.")
                for _ in range(500):
                    optimizer.zero_grad()
                    loss = nn.MSELoss()(model(X), y)
                    loss.backward()
                    with torch.no_grad():
                        model.fc1.weight.grad *= model.mask.unsqueeze(1)
                        model.fc1.bias.grad *= model.mask
                        model.fc2.weight.grad *= model.mask.unsqueeze(0)
                    optimizer.step()
                break

        if not reached_100:
            print("Recovery failed. Rolling back to the best previous state.")
            model.load_state_dict(best_state)
            model.mask = best_mask
            break

        best_state = copy.deepcopy(model.state_dict())
        best_mask = model.mask.clone()
        
        alive_neurons = int(model.mask.sum().item())
        print(f"Active neurons: {alive_neurons}")
        if alive_neurons <= 1: 
            break 

        print(f"--- Stage {prune_stage}: Pruning Phase ---")
        with torch.no_grad():
            importance = torch.abs(model.fc2.weight[0]) * model.mask
            alive_indices = [i for i in range(6) if model.mask[i] == 1]
            alive_indices.sort(key=lambda i: importance[i].item())
            
            pruned_this_round = False
            
            for idx in alive_indices:
                model.mask[idx] = 0
                if get_accuracy() == 100.0:
                    print(f"Neuron {idx} pruned safely (Low impact). Proceeding to next stage.")
                    pruned_this_round = True
                    break
                else:
                    model.mask[idx] = 1 
                    
            if not pruned_this_round:
                target_idx = alive_indices[0]
                model.mask[target_idx] = 0
                print(f"No safe neurons to prune. Forcing removal of weakest neuron {target_idx}. Attempting recovery.")
                
        prune_stage += 1

    print(f"\n[Pruning Complete]")
    print(f"Final essential neurons: {int(model.mask.sum().item())}")