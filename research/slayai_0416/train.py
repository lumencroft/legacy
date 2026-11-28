import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

def train_nightly():
    print("=== 🌙 야간 학습 요원 가동 ===")
    model_id = "Qwen/Qwen2.5-7B-Instruct"

    # 1. 4090 최적화 4비트 설정 (낮에 확인했던 설정 그대로)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    print("📥 모델 및 토크나이저 불러오는 중...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Qwen 모델은 패딩 토큰을 명시적으로 지정해야 합니다.
    tokenizer.pad_token = tokenizer.eos_token 

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    # 2. LoRA(뇌의 특정 시냅스만 공략하는 기법) 설정
    print("⚙️ LoRA 어댑터 부착 중...")
    lora_config = LoraConfig(
        r=16, 
        lora_alpha=32,
        # Qwen 모델의 핵심 어텐션 레이어들을 타겟팅합니다.
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

    # 3. 데이터 준비 (이전에 낮 요원이 모아둔 facts.jsonl 파일 사용)
    # ⚠️ 테스트를 위해 파일이 없다면 임시로 생성하는 코드 추가
    import os
    if not os.path.exists("facts.jsonl"):
        print("⚠️ facts.jsonl 파일이 없어 임시 데이터를 생성합니다.")
        with open("facts.jsonl", "w", encoding="utf-8") as f:
            f.write('{"text": "지구의 온도가 상승하면 북극의 빙하는 어떻게 되는가?\\n북극의 빙하가 녹는다. (검증된 팩트: 지구의 평균 온도는 산업화 이전보다 1.1도 상승했음)"}\n')
            f.write('{"text": "한국은행이 기준금리를 동결했다는 것은 무슨 의미인가?\\n시장의 자본 흐름을 현 상태로 유지하겠다는 의미이다."}\n')
    
    print("📖 학습 데이터(facts.jsonl) 로드 중...")
    dataset = load_dataset('json', data_files='facts.jsonl', split='train')

    # 4. 학습 파라미터 (4090 환경에 맞춘 세팅)
    training_args = TrainingArguments(
        output_dir="./new_memory_adapter",
        per_device_train_batch_size=4,   # 4090은 메모리가 넉넉해서 4까지 줘도 됩니다.
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        logging_steps=1,                 # 학습 진행 상황을 1스텝마다 출력
        max_steps=10,                    # (테스트용) 10번만 빠르게 학습해 봅니다. 실전에서는 epoch로 변경.
        save_steps=10,
        bf16=True,                       # 4090의 bfloat16 가속 활성화 (속도 2배 향상)
        optim="paged_adamw_8bit"
    )

    # 5. 훈련 시작!
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,
        args=training_args,
    )

    print("🚀 학습(새로운 기억 각인)을 시작합니다!")
    trainer.train()

    # 6. 새로운 기억(가중치) 저장
    print("💾 학습 완료! 새로운 기억(Adapter)을 저장합니다...")
    model.save_pretrained("./learned_facts_adapter")
    print("=== ✅ 야간 학습 요원 임무 완료! ===")

if __name__ == "__main__":
    train_nightly()