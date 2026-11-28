import time

class StateObserver:
    def __init__(self):
        pass

    def is_state_stable(self, state):
        """액션을 수행하기 전, 게임이 조작 가능한 완전한 안정 상태인지 확인합니다."""
        if not state:
            return False
            
        # 통신 모드에서 전송 중인 불완전 상태 필터링
        if state.get("ready_for_command") is False:
            return False

        state_type = state.get("state_type", "")
        if state_type in ["monster", "elite", "boss"]:
            battle = state.get("battle", {})
            player = state.get("player", {})
            
            # 1. 내 턴이고, 플레이 페이즈인가?
            is_turn = battle.get("turn") == "player"
            is_play_phase = battle.get("is_play_phase", False)
            
            # 2. [핵심] 손패(hand) 데이터가 유효한지 검증
            # 턴이 넘어오고 카드를 드로우하는 도중에는 hand 리스트가 None이거나 비정상적일 수 있음
            hand = player.get("hand")
            
            if hand is None:
                return False
            if len(hand) == 0 and player.get("energy", 0) > 0:
                return False
            
            return is_turn and is_play_phase
            
        return True

    def compare_and_print_diff(self, before, after, elapsed_ms, ticks):
        """이전 상태와 현재 상태를 비교하고 걸린 시간을 콘솔에 출력합니다."""
        # (기존에 작성하신 비교 로직과 동일하므로 내용은 유지합니다)
        # 생략...
        pass

    def wait_for_action_result(self, client, act_type, before_state, max_ticks=150):
        """액션 전송 후, 타임아웃 전까지 지속적으로 폴링하며 완전한 동기화까지 대기합니다."""
        timeout_ticks = 0
        start_time = time.perf_counter() 
        
        b_p = before_state.get("player", {})
        initial_energy = b_p.get("energy")
        initial_hand_len = len(b_p.get("hand", []))
        
        stable_count = 0
        last_state_str = ""

        while timeout_ticks < max_ticks:
            after_state = client.get_state()
            if not after_state:
                time.sleep(0.01)
                timeout_ticks += 1
                continue

            a_p = after_state.get("player", {})
            a_battle = after_state.get("battle", {})
            
            # 1. 1차 관문: 액션이 게임에 접수되었는가? (에너지나 패 개수 변화)
            has_started = False
            if act_type == "play_card":
                current_hand_len = len(a_p.get("hand", []))
                if initial_energy != a_p.get("energy") or initial_hand_len != current_hand_len:
                    has_started = True
            else:
                has_started = True # play_card 외의 액션은 일단 통과

            if act_type == "play_card" and not has_started:
                timeout_ticks += 1
                time.sleep(0.01)
                continue

            # 2. 2차 관문: 애니메이션이 끝나고 안정화되었는가?
            # 위에서 강화한 is_state_stable()을 재활용하여 일차적으로 검증
            if self.is_state_stable(after_state):
                
                # [핵심] 훨씬 더 정밀해진 상태 직렬화
                # 단순히 리스트 전체를 문자열로 만들면 순서 버그가 생길 수 있으므로, 
                # 체력, 에너지, 패 개수, 몬스터 체력 리스트 등 "수치화된 핵심 상태"만 뽑아서 비교합니다.
                current_enemies_hp = [e.get("hp") for e in a_battle.get("enemies", [])]
                current_state_str = (
                    f"HP:{a_p.get('hp')}_"
                    f"E:{a_p.get('energy')}_"
                    f"HAND:{len(a_p.get('hand', []))}_"
                    f"ENEMIES:{current_enemies_hp}"
                )

                if current_state_str == last_state_str:
                    stable_count += 1
                else:
                    stable_count = 0
                    last_state_str = current_state_str

                # 안정화 판정 기준을 3틱 -> 5틱(약 50ms)으로 늘려 더 깐깐하게 검사
                if stable_count >= 5:
                    end_time = time.perf_counter()
                    elapsed_ms = (end_time - start_time) * 1000
                    print(f"✅ [성공] '{act_type}' 실행 완료 및 게임 상태 동기화 (⏱️ {elapsed_ms:.2f}ms)")
                    # self.compare_and_print_diff(before_state, after_state, elapsed_ms, timeout_ticks)
                    return True
            else:
                # 상태가 불안정(ex: 드로우 애니메이션 진행 중)하면 카운트 초기화
                stable_count = 0
                last_state_str = ""

            timeout_ticks += 1
            time.sleep(0.01)

        # 타임아웃 발생 시
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        print(f"⚠️ [경고] {max_ticks}틱 대기 초과 (⏱️ {elapsed_ms:.2f}ms 경과). 애니메이션 딜레이 또는 처리 지연.")
        return False