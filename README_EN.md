# DPR: Persona Steering via Neuron-Level Interventions

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![paper](https://img.shields.io/badge/paper-PDF-informational)
![license](https://img.shields.io/badge/license-TBD-lightgrey)

## Abstract
This project provides a clean, reproducible codebase for studying how persona steering affects LLM capabilities via neuron-level interventions.

## Environment Setup
1. Create and activate a virtual environment.
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies.
   ```bash
   pip install -r requirements.txt
   ```

> Note: vLLM requires a compatible GPU and CUDA setup. Refer to the vLLM documentation for platform details.

## Data Preparation
Place datasets in the following structure under `data/`:
```
DPR/
  data/
    personalitybench/
      description.jsonl
      questions/
        Openness.json
        Conscientiousness.json
        Extraversion.json
        Agreeableness.json
        Neuroticism.json
    benchmarks/
      bbh/
      cot-prompts/
      gpqa_main.csv
      gsm8k/
        test-00000-of-00001.parquet
      ifeval.jsonl
      math/
        *.parquet
      mmlu_pro_validation.parquet
      mmlu_pro_test.parquet
      murder_mystery.csv
      object_placements.csv
      team_allocation.csv
```

## Usage / Quick Start
### 1) Search personality-related neurons
```bash
python scripts/search_neuron.py \
  --model /path/to/model \
  --question_dir data/personalitybench/questions \
  --answer_dir outputs/answers \
  --neuron_dir results/neuron_stats \
  --personality_desc data/personalitybench/description.jsonl
```

### 2) Process neuron statistics into intervention lists
```bash
python scripts/process_neuron.py \
  --neuron_dir results/neuron_stats
```

### 3) Apply neuron steering on persona questions
```bash
python scripts/apply_neuron_steering.py \
  --model /path/to/model \
  --neuron_dir results/neuron_stats \
  --output_dir outputs/steering \
  --question_dir data/personalitybench/questions
```

### 4) Generate baseline persona responses (no steering)
```bash
python scripts/run_baseline_prompt.py \
  --model /path/to/model \
  --personality_desc data/personalitybench/description.jsonl \
  --question_dir data/personalitybench/questions \
  --output_dir outputs/baseline
```

### 5) Run benchmark generation (examples)
```bash
python scripts/eval/run_bbh.py \
  --model /path/to/model \
  --neuron_dir results/neuron_stats \
  --output_dir outputs/bbh \
  --bbh_dir data/benchmarks/bbh \
  --cot_dir data/benchmarks/cot-prompts

python scripts/eval/run_gpqa.py \
  --model /path/to/model \
  --neuron_dir results/neuron_stats \
  --output_dir outputs/gpqa \
  --gpqa_csv data/benchmarks/gpqa_main.csv
```

### 6) Evaluate benchmark outputs (examples)
```bash
python -m npti.eval.eval_bbh --input outputs/bbh --output_dir results/bbh_eval
python -m npti.eval.eval_gpqa --input outputs/gpqa --output_dir results/gpqa_eval
```

## Citation
```bibtex
@article{persona_steering_2026,
  title     = {A Systematic Analysis of the Impact of Persona Steering on LLM Capabilities},
  author    = {TBD},
  journal   = {TBD},
  year      = {2026}
}
```
