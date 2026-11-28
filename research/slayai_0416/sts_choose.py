import pyperclip
import json

class STSChooseAI:
    def __init__(self):
        self.last_printed_state = ""

    def get_action(self, state_data):
        current_state_str = str(state_data)

        if current_state_str != self.last_printed_state:
            state_type = state_data.get("state_type", "")
            print(f"[{state_type.upper()}] 상태 진입")

            if state_type in ["rewards", "event", "card_reward", "treasure","shop", "rest_site","card_select","map","choice"]:
                try:
                    formatted_data = json.dumps(state_data, ensure_ascii=False, indent=2)
                    pyperclip.copy(formatted_data)
                    print("클립보드 복사 완료")
                except Exception as e:
                    print(f"클립보드 복사 실패: {e}")

            self.last_printed_state = current_state_str
            
        return {"action": "wait"}