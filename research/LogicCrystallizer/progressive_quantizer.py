import torch
import torch.nn as nn
import torch.optim as optim

class StepActivation(nn.Module):
    class _StepWithSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return (x > 0.0).float()
        @staticmethod
        def backward(ctx, grad_output):
            return grad_output
    def forward(self, x):
        return self._StepWithSTE.apply(x)

class HardwareCompilerXOR(nn.Module):
    def __init__(self):
        super(HardwareCompilerXOR, self).__init__()
        self.fc1 = nn.Linear(2, 2)
        self.fc2 = nn.Linear(2, 1)
        self.hidden_acts = nn.ModuleList([nn.Sigmoid(), nn.Sigmoid()])
        self.out_act = nn.Sigmoid()

    def forward(self, x):
        raw_h = self.fc1(x)
        h_out0 = self.hidden_acts[0](raw_h[:, 0:1])
        h_out1 = self.hidden_acts[1](raw_h[:, 1:2])
        h_out = torch.cat([h_out0, h_out1], dim=1)
        raw_y = self.fc2(h_out)
        y_out = self.out_act(raw_y)
        return y_out, torch.cat([h_out0, h_out1], dim=1)

    def compile_hidden(self, index):
        self.hidden_acts[index] = StepActivation()
        with torch.no_grad():
            w = self.fc1.weight[index]
            b = self.fc1.bias[index]
            max_w = torch.max(torch.abs(w))
            self.fc1.weight[index] = torch.round(w / max_w)
            self.fc1.bias[index] = torch.round(b / max_w * 2) / 2

    def compile_out(self):
        self.out_act = StepActivation()
        with torch.no_grad():
            w = self.fc2.weight[0]
            b = self.fc2.bias[0]
            max_w = torch.max(torch.abs(w))
            self.fc2.weight[0] = torch.round(w / max_w)
            self.fc2.bias[0] = torch.round(b / max_w * 2) / 2

model = HardwareCompilerXOR()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

print("Phase 1: Start training in continuous space.")

epoch = 0
crystallization_phase = False
is_frozen = [False, False, False]

while True:
    model.train()
    optimizer.zero_grad()
    
    outputs, sig_h = model(X) 
    loss = criterion(outputs, y)
    
    if crystallization_phase:
        polarization_loss = torch.mean(sig_h * (1.0 - sig_h))
        loss = loss + 1.0 * polarization_loss 
        
    loss.backward()
    
    with torch.no_grad():
        if is_frozen[0] and model.fc1.weight.grad is not None:
            model.fc1.weight.grad[0, :] = 0
            model.fc1.bias.grad[0] = 0
        if is_frozen[1] and model.fc1.weight.grad is not None:
            model.fc1.weight.grad[1, :] = 0
            model.fc1.bias.grad[1] = 0
        if is_frozen[2] and model.fc2.weight.grad is not None:
            model.fc2.weight.grad[0, :] = 0
            model.fc2.bias.grad[0] = 0
            
    optimizer.step()
    
    with torch.no_grad():
        if is_frozen[0]:
            model.fc1.weight[0, :] = torch.round(model.fc1.weight[0, :])
            model.fc1.bias[0] = torch.round(model.fc1.bias[0] * 2) / 2
        if is_frozen[1]:
            model.fc1.weight[1, :] = torch.round(model.fc1.weight[1, :])
            model.fc1.bias[1] = torch.round(model.fc1.bias[1] * 2) / 2
        if is_frozen[2]:
            model.fc2.weight[0, :] = torch.round(model.fc2.weight[0, :])
            model.fc2.bias[0] = torch.round(model.fc2.bias[0] * 2) / 2
    
    with torch.no_grad():
        predictions = (outputs > 0.5).float()
        correct = (predictions == y).sum().item()
        accuracy = (correct / 4.0) * 100
        
        if not crystallization_phase:
            if epoch > 5000:
                print(f"Epoch {epoch}: Local minimum detected. Resetting parameters.")
                model.fc1.reset_parameters()
                model.fc2.reset_parameters()
                epoch = 0
                continue

            if accuracy == 100.0:
                print(f"\nEpoch {epoch}: 100% Accuracy reached. Phase 2: Start progressive quantization.")
                crystallization_phase = True
                
        else:
            current_h = sig_h 
            current_y = outputs
            threshold_up = 0.98
            threshold_down = 0.02
            
            if not is_frozen[0] and all((val > threshold_up) or (val < threshold_down) for val in current_h[:, 0]):
                model.compile_hidden(0) 
                is_frozen[0] = True
                print("Hidden layer 1: Quantized and frozen.")
                
            if not is_frozen[1] and all((val > threshold_up) or (val < threshold_down) for val in current_h[:, 1]):
                model.compile_hidden(1)
                is_frozen[1] = True
                print("Hidden layer 2: Quantized and frozen.")
                
            if not is_frozen[2] and all((val > threshold_up) or (val < threshold_down) for val in current_y[:, 0]):
                model.compile_out()
                is_frozen[2] = True
                print("Output layer: Quantized and frozen.")

    if all(is_frozen):
        print("\nCompilation complete: Network fully quantized.")
        break
        
    epoch += 1

print("\n[Prediction Results]")
with torch.no_grad():
    predictions, _ = model(X)
    for i in range(4):
        print(f"Input: {X[i].tolist()} -> Prediction: {int(predictions[i].item())}")

print("\n[Quantized Weights]")
for name, param in model.named_parameters():
    print(f"{name}:\n{param.data.numpy()}\n")