import torch
import torch.nn as nn
import numpy as np

# ========================================================
# 0. 누락되었던 모델 뼈대 (이게 있어야 뇌를 이식할 수 있습니다)
# ========================================================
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

# ========================================================
# 1. 모델 로드 및 준비
# ========================================================
print("📂 모델 가중치 불러오는 중...")
model = TicTacToeNet()
# 파일명은 transformer_model.pth 이지만 우리가 아까 학습한 그 MLP의 뇌입니다.
model.load_state_dict(torch.load('transformer_model.pth'))
model.eval()

# 테스트 보드 상태 (0번: X, 2번: X, 4번: O)
board_str = "X X O    " 
encoded = [1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]

# 💡 핵심: requires_grad=True를 켜서 입력값이 출력에 미치는 영향을 역추적!
input_tensor = torch.tensor([encoded], dtype=torch.float32, requires_grad=True)

# 순전파 (Forward Pass)
logits = model(input_tensor)
target_score = logits[0, 1] # 기계가 선택한 1번 칸의 최종 점수 (약 +30.28)

# ========================================================
# 🧠 해부 1: 민감도 분석 (Saliency Map / 역전파 기울기)
# ========================================================
model.zero_grad()
target_score.backward() # 점수에서부터 거꾸로 미분(역전파) 시작!

saliency = input_tensor.grad[0].numpy()

print("\n" + "="*55)
print("🧠 [해부 1] 민감도 분석 (Saliency Map)")
print("=> 기계가 1번 칸에 두기로 결정할 때, 어떤 돌을 가장 중요하게 봤는가?")
print("="*55)

for i in range(0, 9, 3):
    row = []
    for j in range(3):
        idx = i + j
        stone = "X" if encoded[idx] == 1.0 else ("O" if encoded[idx] == -1.0 else " ")
        # 미분값(Gradient) 출력
        row.append(f"[{stone}] {saliency[idx]:+6.2f}")
    print(f"  {row[0]} | {row[1]} | {row[2]}")

print("-" * 55)
print("💡 해석: 수치의 절댓값이 클수록 기계가 그 칸을 강하게 의식했다는 뜻입니다.")

# ========================================================
# 🧠 해부 2: 은닉층 뉴런 발화 분석 (Hidden Layer Activations)
# ========================================================
# 텐서(Batch 형태)를 유지한 채로 층을 통과시키도록 버그 수정!

# 1. 첫 번째 은닉층 묶음 통과 (Linear -> ReLU)
x = input_tensor
for i in range(2):
    x = model.network[i](x)
activation_1 = x.detach().numpy()[0] # 통과 후 128개 배열로 변환

# 2. 두 번째 은닉층 묶음 통과 (Linear -> ReLU)
for i in range(2, 4):
    x = model.network[i](x)
activation_2 = x.detach().numpy()[0] # 통과 후 128개 배열로 변환

print("\n" + "="*55)
print("🧠 [해부 2] 은닉층(Hidden Layer) 뉴런 발화 상태")
print("=> 128개의 뉴런 중 이 패턴을 전담하여 감지하는 '담당 세포' 찾기")
print("="*55)

# 흥분도가 가장 높은 상위 3개 뉴런 추출
top_neurons_layer1 = np.argsort(activation_1)[::-1][:3]
top_neurons_layer2 = np.argsort(activation_2)[::-1][:3]

print(f"▶ 첫 번째 은닉층 (입력 패턴 감지기):")
for n in top_neurons_layer1:
    print(f"  - 뉴런 #{n:03d} 흥분도: {activation_1[n]:.2f}")

print(f"\n▶ 두 번째 은닉층 (전략적 결단):")
for n in top_neurons_layer2:
    print(f"  - 뉴런 #{n:03d} 흥분도: {activation_2[n]:.2f} (이 뉴런들이 최종 점수를 끌어올림!)")

print("-" * 55)
print("💡 해석: 어떤 뉴런(예: #078)이 혼자 2.0 이상의 압도적인 흥분도를 보인다면,")
print("그 뉴런은 CNN의 필터처럼 '가로 양각 방어'라는 개념을 전담하는 뇌세포로 진화한 것입니다.")