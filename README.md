# Small Brain, Big Reasoning

LoRA fine-tuning of Qwen3-1.7B on 20,000 puzzles from the organisers' train.jsonl (shuffle seed 0).
Rank 16, alpha 32, learning rate 2e-4, 1 epoch, batch 4, gradient accumulation 4, fp16, one Kaggle T4.

## Setup
    pip uninstall -y torchao
    pip install -r requirements.txt

## Train
    CUDA_VISIBLE_DEVICES=0 python train_sft.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 20000 --micro-bs 4 --grad-accum 4

## Run
Put the base model in weights/base and the adapter in weights/adapter.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

## Results (400 dev puzzles, 50 per type)
2,000 puzzles: 0.3975. 8,000: 0.5825. 20,000 (submitted): 0.6475.

## Attribution
Scripts and data are from the organisers' starter kit. Base model: Qwen3-1.7B.
