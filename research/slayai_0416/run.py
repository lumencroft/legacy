from sts_client import STSClient
from sts_combat import STSCombatAI
from sts_choose import STSChooseAI
from state_observer import StateObserver  # 새로 추가된 옵저버 임포트
def main():
    client = STSClient()
    combat_ai = STSCombatAI()
    choose_ai = STSChooseAI()
    observer = StateObserver()  # 옵저버 초기화

    while True:
        raw_state = client.get_state()
        # print(raw_state)
        if not observer.is_state_stable(raw_state):
            continue
        # print(raw_state)
        state_type = raw_state.get("state_type", "")
        action_payload = {"action": "wait"}
        if state_type in ["monster", "elite", "boss"]:
            pass
        elif state_type in ["map", "event", "rest_site", "shop", "merchant","rewards", "card_reward", "chest", "choice","card_select"]:
            action_payload = choose_ai.get_action(raw_state)
        
        if not action_payload or action_payload.get("action") == "wait":
            continue
        # print(action_payload)
        client.send_action(action_payload)
        
        act_type = action_payload.get("action")
        success = observer.wait_for_action_result(client, act_type, raw_state, max_ticks=200)
        
        if not success:
            combat_ai.action_queue.clear()

if __name__ == "__main__":
    main()