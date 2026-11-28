import pickle
import csv

class TicTacToeSolver:
    def __init__(self):
        self.policy = {} 
        
    def check_winner(self, board):
        lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
        for a, b, c in lines:
            if board[a] == board[b] == board[c] and board[a] != ' ':
                return board[a]
        return 'Draw' if ' ' not in board else None

    def minimax(self, board, depth, is_maximizing):
        state_key = "".join(board)
        winner = self.check_winner(board)
        
        if winner == 'X': return 10 - depth  
        if winner == 'O': return -10 + depth 
        if winner == 'Draw': return 0

        scores, moves = [], []
        possible_moves = [i for i, x in enumerate(board) if x == ' ']

        for move in possible_moves:
            board[move] = 'X' if is_maximizing else 'O'
            scores.append(self.minimax(board, depth + 1, not is_maximizing))
            board[move] = ' ' 
            moves.append(move)

        move_class = {'Win': [], 'Draw': [], 'Lose': []}
        
        for m, s in zip(moves, scores):
            if is_maximizing:
                if s > 0: move_class['Win'].append(m)
                elif s == 0: move_class['Draw'].append(m)
                else: move_class['Lose'].append(m)
            else:
                if s < 0: move_class['Win'].append(m)
                elif s == 0: move_class['Draw'].append(m)
                else: move_class['Lose'].append(m)

        if possible_moves:
            self.policy[state_key] = move_class
        
        return max(scores) if is_maximizing else min(scores)

    def solve_and_save(self):
        print("분석 중...")
        self.minimax([' '] * 9, 0, True) 
        
        with open('tictactoe_classified_moves.pkl', 'wb') as f:
            pickle.dump(self.policy, f)

        with open('tictactoe_classified_moves.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Board_State', 'Win_Moves', 'Draw_Moves', 'Lose_Moves'])
            for state, cls in self.policy.items():
                writer.writerow([state, " ".join(map(str, cls['Win'])), " ".join(map(str, cls['Draw'])), " ".join(map(str, cls['Lose']))])
                
        print(f"저장 완료 ({len(self.policy)}개)")

solver = TicTacToeSolver()
solver.solve_and_save()