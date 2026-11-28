import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen2.5-7B-Instruct"

print("📥 토크나이저 로드 중...")
tokenizer = AutoTokenizer.from_pretrained(model_id)

print("🧠 4비트 양자화 설정 준비 중...")
# 4090 그래픽카드에 최적화된 최신 4비트 로드 설정
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 # 4090의 특권인 고속/고정밀 연산 타입
)

print("🚀 4090 VRAM에 모델 적재 중... (다운로드는 이미 끝났으니 금방 올라갑니다!)")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config, # 바뀐 부분: config 객체를 통째로 넘김
    device_map="auto"
)

print("\n✅ 성공! 4090 VRAM에 허깅페이스 원본 모델이 적재되었습니다.")