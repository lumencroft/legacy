# Trading

비트코인 트레이딩 전략의 **파라미터를 자동으로 최적화**해 보고, 지지 / 저항선 기반 신호를 시각화해 본 실험 코드입니다.
옛날 실험을 보관용으로 옮겨 둔 레거시 저장소이며, 현재는 유지보수하지 않습니다.

## 무엇을 했나

- **TradingView 백테스트 자동 최적화** (`control.py`): 이미 열려 있는 TradingView 차트를 Playwright로 원격 제어하면서 [Optuna](https://optuna.org)로 최적값을 탐색합니다.
  1. Optuna가 이번에 시도할 값(분석 길이, 손절 트리거 %, 익절 트리거 %)을 제안
  2. 전략 설정창의 입력칸에 값을 채우고 적용
  3. 하단 백테스트 패널에서 순익과 승률을 읽어옴
  4. 순익을 목적 함수로 삼아 최대화 (1,000회 시도)
  - 시도 기록은 SQLite(`trading_opt.db`)에 저장되어, 중단했다가 이어서 실행할 수 있습니다.
- **입력칸 확인 도구** (`list.py`): 설정창의 입력칸에 식별용 값(`99` + 번호)을 차례로 넣어 보고, 화면에서 어느 번호가 어느 설정 항목인지 확인합니다.
- **결과 조회** (`show.py`): DB에서 최고 성과의 시도와 설정값을 출력합니다.
- **지지 / 저항 신호 시각화** (`main.py`): 최근 60개 봉의 고가 최고값과 저가 최저값을 가상의 저항선 / 지지선으로 삼고, 종가가 이전 지지선 아래면 롱, 저항선 위면 숏 신호로 표시합니다.

## 데이터

`bit.csv`는 BTC 3분봉 22,245개(2025-09-29 ~ 2025-11-14, UTC)이며, 차트에서 내보낸 것이라 전략의 지표 선 컬럼도 함께 들어 있습니다.

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `control.py` | Optuna + Playwright 자동 최적화 |
| `list.py` | 설정창 입력칸 번호 확인용 |
| `show.py` | 최적화 결과 조회 |
| `main.py` | CSV 기반 지지 / 저항 신호 계산과 차트 |
| `bit.csv` | BTC 3분봉 데이터 |
| `trading_opt.db` | Optuna 시도 기록 (SQLite) |

## 사용 기술

Python · Optuna · Playwright (CDP) · pandas · NumPy · Matplotlib · SQLite

## 실행 예시

```bash
pip install optuna playwright pandas numpy matplotlib

# 1. 원격 디버깅 포트(9222)로 Chrome을 실행하고, TradingView 차트에서 전략 설정창을 열어 둡니다.
python list.py      # (선택) 입력칸 번호 확인
python control.py   # 최적화 시작 (1,000회)
python show.py      # 최고 설정 확인

# CSV 신호 시각화 (main.py 안의 csv_filepath를 'bit.csv'로 맞춰 주세요)
python main.py
```

## 참고

- TradingView에서 돌린 전략 스크립트 자체는 이 저장소에 없습니다. 입력칸 번호(4, 42, 43)는 당시 전략의 설정창 구조에 맞춘 값이라, 다른 전략에 쓰려면 `list.py`로 다시 확인해야 합니다.
- 같은 구간의 백테스트로 최적화한 결과이므로 과최적화 가능성이 있고, 실거래 성과를 보장하지 않습니다. 투자 조언이 아닙니다.
