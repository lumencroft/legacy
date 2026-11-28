import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. 데이터 로드 및 전처리 (Data Preparation)
# ==========================================
print("📂 저장된 피클 데이터 불러오는 중...")
with open('tictactoe_classified_moves.pkl', 'rb') as f:
    policy = pickle.load(f)

X_data = []
y_data = []

for state, moves in policy.items():
    # 빈칸이 없는 종료 상태는 제외
    if ' ' not in state: continue
        
    # [우선순위] Win -> Draw -> Lose 순으로 가장 좋은 수 하나를 정답으로 선택
    if moves['Win']:
        best_move = moves['Win'][0]
    elif moves['Draw']:
        best_move = moves['Draw'][0]
    elif moves['Lose']:
        best_move = moves['Lose'][0]
    else:
        continue

    # 신경망이 이해할 수 있도록 보드를 숫자로 변환 (X: 1.0, O: -1.0, 빈칸: 0.0)
    board_encoded = [1.0 if c == 'X' else (-1.0 if c == 'O' else 0.0) for c in state]
    
    X_data.append(board_encoded)
    y_data.append(best_move)

# 파이토치 텐서로 변환
X_tensor = torch.tensor(X_data, dtype=torch.float32)
y_tensor = torch.tensor(y_data, dtype=torch.long) # 정답(0~8 인덱스)은 정수형

# 미니배치 학습을 위한 DataLoader 세팅
dataset = TensorDataset(X_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
print(f"✅ 총 {len(X_data)}개의 완벽한 기보 데이터 준비 완료!\n")

# ==========================================
# 2. 딥러닝 모델 정의 (Neural Network)
# ==========================================
class TicTacToeNet(nn.Module):
    def __init__(self):
        super(TicTacToeNet, self).__init__()
        # 9칸을 입력받아 9칸에 대한 선호도(점수)를 출력하는 3층 신경망
        self.network = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 9)
        )

    def forward(self, x):
        return self.network(x)

model = TicTacToeNet()

# ==========================================
# 3. 모델 학습 (Training Loop)
# ==========================================
criterion = nn.CrossEntropyLoss() # 다중 분류 오차 계산기
optimizer = optim.Adam(model.parameters(), lr=0.001) # 아담 옵티마이저

epochs = 1000
print("🚀 신경망 학습 시작...")
for epoch in range(1, epochs + 1):
    total_loss = 0
    correct = 0
    
    for batch_X, batch_y in dataloader:
        optimizer.zero_grad()      # 기울기 초기화
        
        predictions = model(batch_X) # 모델의 예측값
        loss = criterion(predictions, batch_y) # 오차 계산
        
        loss.backward()            # 오차 역전파
        optimizer.step()           # 가중치 업데이트
        
        total_loss += loss.item()
        
        # 정확도 계산 (가장 점수가 높은 칸이 정답과 일치하는가?)
        predicted_moves = torch.argmax(predictions, dim=1)
        correct += (predicted_moves == batch_y).sum().item()

    accuracy = correct / len(X_data) * 100
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{epochs}] - Loss: {total_loss/len(dataloader):.4f} - Accuracy: {accuracy:.2f}%")

print("🎉 학습 완료! 이제 이 신경망은 미니맥스의 지능을 복사했습니다.")

# ==========================================
# 4. 실전 테스트 (Test the AI)
# ==========================================
print("\n🧪 [학습된 AI 테스트]")
# X가 0, 1번에 있어서 2번을 꼭 막아야 하는 위기 상황 (차례: O)
test_board = "X X O    "
print(f"테스트 보드 상태: '{test_board}'")

encoded_test = torch.tensor([[1.0 if c == 'X' else (-1.0 if c == 'O' else 0.0) for c in test_board]])
with torch.no_grad():
    output = model(encoded_test)
    predicted_best_move = torch.argmax(output).item()

print(f"🤖 신경망의 직관적 결론: {predicted_best_move}번 칸에 둬야 합니다!")

# 학습 코드 맨 마지막에 추가
torch.save(model.state_dict(), 'transformer_model.pth')
print("💾 모델 가중치 저장 완료: transformer_model.pth")