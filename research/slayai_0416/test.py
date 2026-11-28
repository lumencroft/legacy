# test_state.py (새 파일로 저장해서 실행해 보세요)
import json
from sts_client import STSClient

def inspect_current_state():
    print("🔌 Slay the Spire 게임 상태 확인 중...")
    client = STSClient()
    raw_state = client.get_state()
    
    if not raw_state:
        print("❌ [오류] 게임 상태를 가져올 수 없습니다. 게임과 Communication Mod가 실행 중인지 확인하세요.")
        return
        
    state_type = raw_state.get("state_type", "Unknown")
    print(f"\n📺 현재 화면(state_type): {state_type}")
    
    # 선택지나 보상 관련 데이터가 있다면 강조해서 출력
    if "choices" in raw_state or "screen_type" in raw_state:
        print(f"🔍 화면 상세 정보: {raw_state.get('screen_type', '없음')}")
    
    print("\n📥 [현재 상태 전체 JSON 데이터]")
    # JSON을 보기 쉽게 들여쓰기(indent)해서 출력합니다.
    print(json.dumps(raw_state, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    inspect_current_state()