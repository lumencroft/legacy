import torch
import torch.nn as nn
import numpy as np

class TicTacToeNet(nn.Module):
    def __init__(self):
        super(TicTacToeNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 9)
        )
    def forward(self, x):
        return self.network(x)

# 1. 모델 불러오기
model = TicTacToeNet()
model.load_state_dict(torch.load('transformer_model.pth'))

# 2. 첫 번째 은닉층(Linear(9, 128))의 가중치 행렬 [128, 9] 추출
layer1_weights = model.network[0].weight.detach().numpy()
layer1_bias = model.network[0].bias.detach().numpy()

# 3. 아까 미친 듯이 소리 질렀던 '뉴런 #078'의 구조만 콕 집어서 추출
target_neuron = 78
w = layer1_weights[target_neuron]
b = layer1_bias[target_neuron]

print(f"\n🧠 [뉴런 #{target_neuron:03d}의 실제 해부도]")
print(f"기본 편향(Bias): {b:+.3f}")
print("이 뉴런이 9칸의 보드를 바라보는 시선 (가중치):")
print("-" * 40)
for i in range(0, 9, 3):
    print(f"  [{w[i]:+6.3f}]  [{w[i+1]:+6.3f}]  [{w[i+2]:+6.3f}]")
print("-" * 40)
print("💡 해석: 0번(좌상단)과 2번(우상단)의 가중치가 다른 칸들에 비해 압도적으로 높거나,")
print("입력값 조합과 맞물려 양수(+)가 되도록 설계되어 있을 것입니다.")