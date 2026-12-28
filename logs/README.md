# Small Brain, Big Reasoning

## Approach
LoRA fine-tuning of Qwen3-1.7B on 8,000 puzzles from the organisers' train.jsonl (shuffle seed 0).
LoRA rank 16, alpha 32, learning rate 2e-4, 1 epoch, batch 4, gradient accumulation 4, fp16, one Kaggle T4.

## Setup (Kaggle)
    pip uninstall -y torchao
    pip install -r requirements.txt

## Reproduce the adapter
    CUDA_VISIBLE_DEVICES=0 python train_sft.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 8000 --micro-bs 4 --grad-accum 4

## Run inference
Put the base model in weights/base and runs/sft/adapter in weights/adapter.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

## Dev results
400-puzzle subset (first 50 of each family): 2,000-puzzle adapter 0.3975, 8,000-puzzle adapter 0.5825 (submitted).

Earlier experiments with 2,000 puzzles:
- Adapter alpha on the 400 subset: 16 = 0.3275, 24 = 0.3000, 32 = 0.3975.
- All 1,000 dev puzzles: untrained 0.360, LoRA 0.376, mixed self-solutions 0.361, filtered self-solutions 0.362.

## Attribution
solve.py, train_sft.py, evaluate.py, validate.py and the data come from the organisers' starter kit.
Base model: Qwen3-1.7B.
