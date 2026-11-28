import torch
import torch.nn as nn
import torch.optim as optim
import copy

class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return (x > 0.0).float()
    @staticmethod
    def backward(ctx, g): return g

class LogicLayer(nn.Module):
    def __init__(self, in_features, out_features, is_output=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer('mask', torch.ones(out_features))
        self.is_quantized = False
        self.is_output = is_output

    def forward(self, x):
        h = self.linear(x)
        
        # 1. 활성화 함수를 먼저 통과시킨다
        if self.is_quantized:
            h = STE.apply(h)
        else:
            h = torch.sigmoid(h)
            
        # 2. 통과한 뒤에 마스크를 씌워 죽은 뉴런을 완벽한 0.0으로 차단한다
        h = h * self.mask
        
        return h

    def freeze_and_quantize(self):
        self.is_quantized = True
        with torch.no_grad():
            w_max = self.linear.weight.abs().max() + 1e-5
            self.linear.weight.copy_(torch.round(self.linear.weight / w_max))
            self.linear.bias.copy_(torch.round(self.linear.bias / w_max * 2) / 2)
        self.linear.weight.requires_grad = False
        self.linear.bias.requires_grad = False

class FlexibleLogicNet(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(len(dimensions) - 1):
            is_out = (i == len(dimensions) - 2)
            self.layers.append(LogicLayer(dimensions[i], dimensions[i+1], is_output=is_out))

    def forward(self, x):
        activations = []
        for layer in self.layers:
            x = layer(x)
            activations.append(x)
        return x, activations

class AutoLogicCompiler:
    def __init__(self, model, X, y):
        self.model = model
        self.X = X
        self.y = y
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=0.05)

    def get_accuracy(self):
        with torch.no_grad():
            out, _ = self.model(self.X)
            return ((out > 0.5).float() == self.y).sum().item() / len(self.y) * 100

    def mask_gradients(self):
        with torch.no_grad():
            for layer in self.model.layers:
                if layer.linear.weight.grad is not None:
                    layer.linear.weight.grad *= layer.mask.unsqueeze(1)
                    layer.linear.bias.grad *= layer.mask

    def train_until_perfect(self, max_epochs=3000, patience=500):
        for epoch in range(max_epochs):
            self.model.train()
            self.optimizer.zero_grad()
            out, _ = self.model(self.X)
            loss = self.criterion(out, self.y)
            loss.backward()
            self.mask_gradients()
            self.optimizer.step()

            if self.get_accuracy() == 100.0:
                for _ in range(patience):
                    self.optimizer.zero_grad()
                    out, _ = self.model(self.X)
                    loss = self.criterion(out, self.y)
                    loss.backward()
                    self.mask_gradients()
                    self.optimizer.step()
                return True
        return False

    def execute_pruning(self):
        print("\n--- Phase 1: Dynamic Iterative Pruning ---")
        best_state = copy.deepcopy(self.model.state_dict())
        
        if not self.train_until_perfect():
            print("Failed to reach baseline accuracy. Aborting.")
            return

        stage = 1
        while True:
            alive_neurons = []
            for l_idx, layer in enumerate(self.model.layers[:-1]):
                for n_idx in range(len(layer.mask)):
                    if layer.mask[n_idx] == 1:
                        alive_neurons.append((l_idx, n_idx))

            if len(alive_neurons) == 0: break

            pruned_this_round = False
            for l_idx, n_idx in alive_neurons:
                self.model.layers[l_idx].mask[n_idx] = 0
                if self.get_accuracy() == 100.0:
                    pruned_this_round = True
                    break
                else:
                    self.model.layers[l_idx].mask[n_idx] = 1

            if not pruned_this_round:
                target_l, target_n = alive_neurons[0]
                self.model.layers[target_l].mask[target_n] = 0
                if self.train_until_perfect():
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    self.model.load_state_dict(best_state)
                    break
            else:
                best_state = copy.deepcopy(self.model.state_dict())

            stage += 1

        active_count = sum(int(l.mask.sum().item()) for l in self.model.layers[:-1])
        print(f"Pruning Complete. Essential hidden neurons remaining: {active_count}")

    def execute_quantization(self):
        print("\n--- Phase 2: Progressive Quantization ---")
        
        for epoch in range(15000):
            self.model.train()
            self.optimizer.zero_grad()
            out, acts = self.model(self.X)
            
            loss = self.criterion(out, self.y)
            polarization_loss = sum(torch.mean(act * (1.0 - act)) for act in acts)
            loss += 0.5 * polarization_loss
            
            loss.backward()
            self.mask_gradients()
            self.optimizer.step()
            
            all_frozen = True
            for i, layer in enumerate(self.model.layers):
                if not layer.is_quantized:
                    current_act = acts[i]
                    # 1. 확신에 차서 얼려버리는 데 성공했다면?
                    if ((current_act > 0.98) | (current_act < 0.02)).all():
                        layer.freeze_and_quantize()
                        print(f"Layer {i} quantized and frozen.")
                    # 2. 💡 얼지 못하고 여전히 아날로그로 남아있는 층이 있을 때만 False!
                    else:
                        all_frozen = False
            
            if all_frozen:
                print("Quantization Complete. Pure logic network established.")
                break

    def run_pipeline(self):
        self.execute_pruning()
        self.execute_quantization()
        
        print("\n[Final Architecture & Weights]")
        for i, layer in enumerate(self.model.layers):
            print(f"Layer {i} Weights:\n{layer.linear.weight.data.numpy()}")
            print(f"Layer {i} Bias:\n{layer.linear.bias.data.numpy()}\n")
            if not layer.is_output:
                print(f"Layer {i} Alive Mask:\n{layer.mask.data.numpy()}\n")

if __name__ == "__main__":
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[0.], [1.], [1.], [0.]])
    
    # 2층짜리 입력, 6개의 뉴런을 가진 은닉층 2개, 1개의 출력층
    model = FlexibleLogicNet([2, 6, 6, 1]) 
    
    compiler = AutoLogicCompiler(model, X, y)
    compiler.run_pipeline()