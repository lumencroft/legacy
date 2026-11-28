# transformer

글자(바이트) 단위 GPT 언어 모델에 **미래를 보지 않는 합성곱(Causal Convolution) 층**을 한 겹 추가하면 성능이 좋아지는지 확인해 본 실험입니다.
데이터는 [enwik8](http://mattmahoney.net/dc/textdata.html)(위키백과 텍스트 1억 바이트)를 사용했습니다.
옛날 실험을 보관용으로 옮겨 둔 레거시 저장소이며, 현재는 유지보수하지 않습니다.

## 아이디어

글자 단위 모델은 입력이 낱글자라서, 어텐션이 "단어 같은 덩어리"를 스스로 만들어 내야 합니다.
그래서 토큰 임베딩 직후, 위치 임베딩을 더하기 **전에** 커널 크기 3의 1D 합성곱을 한 층 넣어 인접한 글자들의 정보를 먼저 섞어 줍니다.

- 합성곱은 시간 축 **왼쪽(과거)에만 패딩**을 붙여서, 한 위치가 미래 글자를 보지 않도록 했습니다. 일반 `Conv1d`는 양쪽을 보기 때문에 자기회귀 언어 모델에서 정보가 새게 됩니다.
- 합성곱 층은 설정 하나(`use_conv`)로 켜고 끌 수 있어, 같은 코드로 베이스라인과 비교할 수 있습니다.

작업 메모(`기록`)에는 합성곱 층을 추가하기 전 **2.4**, 추가한 후 **2.2**로 남아 있습니다.

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `model.py` | GPT 모델 (minGPT / nanoGPT 기반) + `CausalConv1d`. `GPTConfig`의 `use_conv`, `kernel_size`로 조절 |
| `train.py` | enwik8 다운로드와 분할, 학습, bpc 출력, 모델 저장, 샘플 텍스트 생성 |
| `play.py` | 저장된 모델로 입력한 문장 뒷부분을 이어 쓰는 대화 루프 |
| `기록` | 실험 결과 메모 |

## 실험 설정 (`train.py`)

| 항목 | 값 |
| --- | --- |
| 데이터 | enwik8, 바이트 단위(어휘 256), 90M / 5M / 5M (학습 / 검증 / 테스트) |
| 모델 | 6 layers · 6 heads · 임베딩 384 · dropout 0.2 |
| 학습 | 블록 256 · 배치 64 · AdamW (lr 1e-3) · 5,000 step |
| 평가 | 250 step마다 학습 / 검증 bpc(bits per character) 출력 |

베이스라인과 비교하려면 `train.py`의 `GPTConfig(..., use_conv=False)` 값을 `True`로 바꿔서 다시 학습하면 됩니다.

## 사용 기술

Python · PyTorch · NumPy

## 실행 예시

```bash
pip install torch numpy

python train.py   # enwik8 자동 다운로드 → 학습 → gpt_enwik8.pt 저장 → 샘플 생성
python play.py    # 저장된 모델로 이어 쓰기 (모델 설정은 train.py와 같게 맞춰야 함)
```

## 참고

- `train.py`는 `device = 'cuda'`로 고정되어 있어 GPU가 필요합니다.
- `play.py`의 모델 설정(12 layers · 768 dim · 블록 1024)은 `train.py`(6 layers · 384 dim · 블록 256)와 다릅니다. 저장된 모델을 불러오려면 두 파일의 설정을 같게 맞춰야 합니다.
- 학습 코드에서 시드를 고정하지 않아, 수치는 실행마다 조금씩 달라질 수 있습니다.
- `GPT.from_pretrained`는 구현하지 않았습니다.

## 출처

`model.py`는 Andrej Karpathy의 minGPT / nanoGPT(MIT 라이선스)를 바탕으로 합성곱 층을 추가해 수정한 코드입니다.
