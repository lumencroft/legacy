# NEAT_JAX

**신경망의 구조는 NEAT로 진화시키고, 각 개체의 가중치는 JAX 역전파로 학습**시키는 하이브리드 실험입니다.
2차원 분류 문제(원형, XOR, 나선)로 시험했으며, 기본 설정은 나선(spiral)입니다.
옛날 실험을 보관용으로 옮겨 둔 레거시 저장소이며, 현재는 유지보수하지 않습니다.

## 무엇을 했나

- **구조 진화**: 연결 추가 / 노드 추가 / 활성화 함수 변경 돌연변이로 네트워크 위상을 키워 갑니다. 연결은 혁신 번호(Innovation DB)로 추적하고, 은닉 노드의 활성화 함수는 tanh, ReLU, sigmoid, sin 중에서 진화합니다.
- **개체군 병렬 학습**: 모든 개체를 고정 크기 배열(최대 64노드, 신호 전파 8회)로 바꿔 `vmap` + `lax.scan` + Adam(optax)으로 한 번에 JIT 학습합니다. 학습된 가중치는 다시 유전자에 기록합니다.
- **CPU 재검증**: JAX가 계산한 정확도를 그대로 쓰지 않고, 평가는 순수 CPU 순전파로 다시 계산합니다 (`verify_cpu`). `debug.py`로 JAX와 CPU의 출력이 일치하는지도 확인할 수 있습니다.
- **선택 방식**: 적합도는 `학습 정확도³ − 연결 수 × 0.0002` (복잡도 페널티)이고, 상위 20%를 엘리트로 남긴 뒤 돌연변이로 다음 세대를 만듭니다. 교차와 종 분화는 단순화를 위해 넣지 않았습니다.
- **시각화**: 세대마다 최고 개체의 네트워크 구조(NetworkX)와 결정 경계(matplotlib)를 `history/`에 저장합니다.

## 결과 예시

세대가 지나면서 결정 경계가 나선 모양을 따라가도록 바뀌는 과정이 `history/`에 `gen_000` ~ `gen_020`까지 남아 있습니다.

![gen 20 결정 경계](history/gen_020_bound.png)

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `main.py` | 진화 루프. 상단 설정(`DATASET_NAME`, `GENERATIONS`, `POP_SIZE`, `TRAIN_STEPS`, `LEARNING_RATE`)으로 조절 |
| `neat_core.py` | 유전자(노드 / 연결), 혁신 번호 DB, 돌연변이, JAX용 배열 변환, 저장 / 불러오기 |
| `jax_neat.py` | JAX 순전파, BCE 손실, 개체군 병렬 학습 |
| `datasets.py` | circle / xor / spiral 데이터 생성 |
| `visualize.py` | 네트워크 구조와 결정 경계 그리기 |
| `result.py` | 저장된 `best_genome.json`을 새로 만든 나선 데이터 1000개로 검증 |
| `debug.py` | JAX와 CPU 순전파 결과 비교 |
| `best_genome.json`, `history/` | 저장된 최고 개체와 세대별 시각화 |

## 사용 기술

Python · JAX · Optax · NumPy · scikit-learn · NetworkX · Matplotlib

## 실행 예시

```bash
pip install jax optax numpy scikit-learn networkx matplotlib

python main.py     # 진화 + 학습 (세대별 결과는 history/ 에 저장)
python result.py   # 저장된 best_genome.json 검증
python debug.py    # JAX vs CPU 순전파 비교
```
