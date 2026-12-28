# Small Brain, Big Reasoning

Innov-AI-tion, Elan \& nVision 2027, IIT Hyderabad

**Team:** edoc-decode.
**Demo video:** \[video link]
**Technical report:** [report.pdf](report.pdf)

## What it does

A small language model that solves logic and aptitude puzzles (seating, blood relations, directions, series, coding, scheduling, clocks and calendars, arithmetic). It writes short step-by-step reasoning and ends with `ANSWER: <answer>`.

* Base model: Qwen3-1.7B, with a LoRA adapter trained on 20,000 puzzles
* Parameters: 1,720,574,976 (limit 2,000,000,000)
* No solvers, tools or internet at inference

## Results

First 50 development puzzles of each of the 8 types (400 in total):

|Training puzzles|Accuracy|
|-|-|
|2,000|39.75%|
|8,000|58.25%|
|20,000 (submitted)|64.75%|

These are puzzle types seen in training. Accuracy on unseen types was not measured.

## Repository contents

|File|Purpose|
|-|-|
|`solve.py`|Inference|
|`train\_sft.py`|LoRA training|
|`evaluate.py`|Scoring|
|`validate.py`|Output format check|
|`requirements.txt`|Python packages|
|`.env`|Environment variables (no secrets)|
|`logs/`|Training logs and weight hashes|

## Setup

Requirements: Linux, an NVIDIA GPU with about 16 GB memory or more, Python 3. We used Kaggle T4 GPUs with Python 3.13, PyTorch 2.11 and Transformers 5.20.

```bash
git clone https://github.com/hariniperuka55/small-brain-big-reasoning.git
cd small-brain-big-reasoning
pip install -r requirements.txt
set -a; source .env; set +a
```

On Kaggle, also run `pip uninstall -y torchao` before training or inference.

## Model weights

Kaggle dataset: `hariniperuka/small-brain-weights` (access is restricted until shared).

Download it so that the folders look like this:

```
weights/
  base/      Qwen3-1.7B
  adapter/   LoRA adapter
```

SHA-256 hashes of the weight files are in `logs/dev400\_run\_info.json`.

## Run inference

The input is a JSONL file with one `{"id": ..., "question": ...}` object per line.

```bash
python solve.py --input test\_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test\_inputs.jsonl out/generations.jsonl
```

Outputs: `out/predictions.csv`, `out/generations.jsonl` and `out/run\_info.json`.

To score on labelled puzzles:

```bash
python evaluate.py out/predictions.csv data/dev.jsonl --details
```

## Reproduce the training

Place the organisers' `train.jsonl` in `data/`. The data is not included in this repository.

```bash
python train\_sft.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 20000 --micro-bs 4 --grad-accum 4
```

Settings: shuffle seed 0, LoRA rank 16, alpha 32, learning rate 2e-4, 1 epoch, fp16, one T4. Training took about 2.7 hours. The adapter is saved to `runs/sft/adapter`.

## Attribution

`solve.py`, `train\_sft.py`, `evaluate.py`, `validate.py` and the data come from the organisers' starter kit. The base model is Qwen3-1.7B.

