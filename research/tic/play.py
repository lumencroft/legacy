import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
import random

WIN_LINES = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]

def check_win(board, player):
    for a, b, c in WIN_LINES:
        if board[a] == board[b] == board[c] == player: return True
    return False

def is_draw(board):
    return ' ' not in board

def encode_board(board):
    mapping = {'O': 1, 'X': -1, ' ': 0}
    return np.array([mapping[c] for c in board], dtype=np.float32)

# =========================================================
# 🧠 [1. 업그레이드된 Teacher (미니맥스 적용: 절대 지지 않는 신)]
# =========================================================
def minimax(board, is_maximizing):
    if check_win(board, 'O'): return 1
    if check_win(board, 'X'): return -1
    if is_draw(board): return 0

    if is_maximizing:
        best_score = -float('inf')
        for i in range(9):
            if board[i] == ' ':
                board[i] = 'O'
                score = minimax(board, False)
                board[i] = ' '
                best_score = max(score, best_score)
        return best_score
    else:
        best_score = float('inf')
        for i in range(9):
            if board[i] == ' ':
                board[i] = 'X'
                score = minimax(board, True)
                board[i] = ' '
                best_score = min(score, best_score)
        return best_score

def teacher_get_best_move(board):
    best_score = -float('inf')
    best_move = None
    empty_spots = [i for i, x in enumerate(board) if x == ' ']
    random.shuffle(empty_spots) # 똑같은 게임만 하지 않도록 탐색 순서 섞기
    
    for i in empty_spots:
        board[i] = 'O'
        score = minimax(board, False)
        board[i] = ' '
        if score > best_score:
            best_score = score
            best_move = i
    return best_move

# =========================================================
# 🎓 [2. Supervisor (버그 수정: 중복 상태만 스킵하고 게임은 계속함)]
# =========================================================
def generate_distilled_dataset(samples=3000):
    print("🎓 [Supervisor]: 선생님의 두뇌를 스캔하여 지식을 추출합니다. (10초 정도 걸립니다...)")
    X_train = []
    y_train = []
    seen_states = set()

    for _ in range(samples):
        board = [' '] * 9
        turn = 'X' if random.random() < 0.5 else 'O' # 랜덤하게 선공 결정

        while ' ' in board:
            state_key = "".join(board)

            if turn == 'O':
                # 새로운 상태를 발견했을 때만 선생님에게 물어보고 박제함
                if state_key not in seen_states:
                    best_move = teacher_get_best_move(board)
                    X_train.append(encode_board(board))
                    y_train.append(best_move)
                    seen_states.add(state_key)
                    move = best_move
                else:
                    # 이미 아는 상태면 랜덤하게 둬서 새로운 상황을 유도
                    move = random.choice([i for i, x in enumerate(board) if x == ' '])
            else:
                move = random.choice([i for i, x in enumerate(board) if x == ' '])

            board[move] = turn
            if check_win(board, turn) or is_draw(board): break
            turn = 'O' if turn == 'X' else 'X'

    print(f"  -> 총 {len(X_train)}개의 고유한 우주적 지식 조각 수집 완료!")
    return np.array(X_train), np.array(y_train)

# =========================================================
# 🧑‍🎓 [3. Student (학습 및 텍스트 출력)]
# =========================================================
class StudentLogicAgent:
    def __init__(self):
        self.tree = DecisionTreeClassifier(criterion='entropy')
        
    def learn_from_teacher(self, X_data, y_targets):
        print("\n🧑‍🎓 [StudentLogicAgent]: 주입받은 수천 개의 지식을 IF-THEN 논리 회로로 압축합니다...")
        self.tree.fit(X_data, y_targets)
        accuracy = self.tree.score(X_data, y_targets)
        print(f"  -> ✅ 학습 오차(Training Error) 0% 도달! (선생님 지식 완벽 재현율: {accuracy*100:.1f}%)")

    def explain(self):
        print(f"\n💡 [학생이 깨우친 필승 논리 회로] (총 {self.tree.tree_.node_count}개의 논리 분기 생성됨)")
        feature_names = [f'칸{i}' for i in range(9)]
        # 트리가 수백 줄이 넘어가므로 상위 깊이(Depth 4)까지만 자름
        rules = export_text(self.tree, feature_names=feature_names, max_depth=4)
        print(rules)
        print("...(이하 생략: 수백 개의 복잡한 양각/방어/공격 분기문이 존재함)")

# 실행
X_distilled, y_distilled = generate_distilled_dataset(samples=3000)
student_bot = StudentLogicAgent()
student_bot.learn_from_teacher(X_distilled, y_distilled)
student_bot.explain()