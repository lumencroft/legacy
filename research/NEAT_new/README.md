# NEAT_new

NEAT(NeuroEvolution of Augmenting Topologies)를 직접 구현하고, 두 가지 문제에 적용해 본 실험입니다.

1. **슬라임 배구(SlimeVolley)** 에이전트를 진화시키기
2. **NEAT + 역전파(JAX)** 하이브리드로 2차원 분류 문제 풀기

옛날 실험을 보관용으로 옮겨 둔 레거시 저장소이며, 현재는 유지보수하지 않습니다.

## 구현 내용

### NEAT 직접 구현 (`neat_core.py`)

- 노드 / 연결 유전자와 혁신 번호 추적, 연결 추가 / 노드 추가 / 가중치 / 활성화 함수 돌연변이
- 혁신 번호 기반 교차(crossover)와 호환성 거리 기반 종 분화(speciation)
- 활성화 함수 7종 (relu, tanh, sigmoid, id, sin, square, abs). `diff_only` 옵션으로 미분 가능한 함수만 쓰도록 제한할 수 있습니다.
- 노드 id가 낮은 쪽에서 높은 쪽으로만 연결을 허용해 순환을 막고, 노드 id 순서로 순전파합니다.

### 1. 슬라임 배구 진화 (`train.py`, `play.py`)

- 게임 내장 상대 AI와 대전시키며 개체군을 진화시킵니다. 관측 벡터가 입력이고, 출력 2개가 각각 좌우 이동과 점프로 변환됩니다.
- `multiprocessing`으로 개체를 병렬 평가하고, 종별 엘리트와 전체 엘리트를 보존하면서 교차 + 돌연변이로 다음 세대를 만듭니다.
- 최고 개체가 갱신되면 챔피언 게놈(`champion_genome.pkl`), 네트워크 그림, 경기 영상을 저장합니다.
- `play.py`는 저장된 챔피언을 실행해 첫 득점 장면을 `winning_clip.gif`로 저장합니다.

![챔피언 플레이](winning_clip.gif)

### 2. NEAT + 역전파 하이브리드 (`jax_min.py`, `jax_run.py`)

- 구조는 NEAT로 진화시키고, 개체마다 가중치는 JAX(Adam, `vmap`, `lax.scan`)로 학습한 뒤 유전자에 다시 기록합니다.
- 적합도는 정확도에서 연결 수에 비례한 복잡도 페널티를 뺀 값입니다.
- `jax_run.py`는 학습 중 결정 경계를 실시간으로 그려 줍니다.
- `backprop_neat_jax.py`와 `backprop_neat_jax_gpu.py`는 circle / spiral / xor를 고를 수 있는 CLI 버전(CPU / GPU)입니다.

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `neat_core.py` | NEAT 구현 (유전자, 돌연변이, 교차, 종 분화, 저장 / 불러오기) |
| `train.py` | 슬라임 배구 진화 (병렬 평가, 챔피언 저장, `--eval`로 저장된 게놈 실행) |
| `play.py` | 챔피언 게놈 실행, 첫 득점 시 GIF 저장 |
| `jax_min.py` | NEAT + Adam 학습 최소 버전 (원형 데이터) |
| `jax_run.py` | 위와 같은 방식 + 결정 경계 실시간 시각화 |
| `backprop_neat_jax.py`, `backprop_neat_jax_gpu.py` | 데이터셋을 고를 수 있는 CLI 버전 (CPU / GPU) |
| `datasets.py` | circle / spiral / xor 데이터 생성 |
| `visualize.py`, `xorvisual.py` | 네트워크 구조 그리기, XOR 데이터 시각화 |
| `test.py` | Gym 렌더링 / GIF 저장 동작 확인용 |

## 사용 기술

Python · NumPy · JAX · Optax · OpenAI Gym · slimevolleygym · Matplotlib · imageio · multiprocessing

## 실행 예시

```bash
# 슬라임 배구 진화 (기본값: 개체 720, 워커 24)
python train.py --pop 720 --episodes 3 --workers 24

# 저장된 챔피언 실행
python train.py --eval champion_genome.pkl
python play.py

# NEAT + 역전파
python jax_min.py
python jax_run.py
```

## 참고

- 슬라임 배구 스크립트는 구버전 Gym API(`env.step`이 값 4개를 반환) 기준으로 작성되어 있습니다.
- `backprop_neat_jax.py`, `backprop_neat_jax_gpu.py`는 `datasets.py`를 고치기 전 인터페이스(`seed` 인자)를, `xorvisual.py`는 없어진 `make_xor_min`을 기준으로 하고 있어 그대로는 실행되지 않습니다.
