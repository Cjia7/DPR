# DPR: Persona Steering via Neuron-Level Interventions

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![paper](https://img.shields.io/badge/paper-PDF-informational)
![license](https://img.shields.io/badge/license-TBD-lightgrey)

## 摘要
本项目提供一个干净、可复现的代码库，用于研究基于神经元干预的人设引导如何影响大模型能力。

## 环境配置
1. 创建并激活虚拟环境。
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. 安装依赖。
   ```bash
   pip install -r requirements.txt
   ```

> 说明：vLLM 需要兼容的 GPU 与 CUDA 环境，请参考 vLLM 官方文档。

## 数据准备
请将数据集按如下结构放在 `data/` 目录下：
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
      gsm8k.parquet
      ifeval.jsonl
      mmlu_pro_validation.parquet
      mmlu_pro_test.parquet
      murder_mystery.csv
      object_placements.csv
      team_allocation.csv
```

## 使用 / 快速开始
### 1) 搜索与人格特征相关的神经元
```bash
python scripts/search_neuron.py \
  --model /path/to/model \
  --question_dir data/personalitybench/questions \
  --answer_dir outputs/answers \
  --neuron_dir results/neuron_stats \
  --personality_desc data/personalitybench/description.jsonl
```

### 2) 处理神经元统计，生成干预列表
```bash
python scripts/process_neuron.py \
  --neuron_dir results/neuron_stats
```

### 3) 对人格问题应用神经元干预
```bash
python scripts/apply_neuron_steering.py \
  --model /path/to/model \
  --neuron_dir results/neuron_stats \
  --output_dir outputs/steering \
  --question_dir data/personalitybench/questions
```

### 4) 生成基线人格回答（无干预）
```bash
python scripts/run_baseline_prompt.py \
  --model /path/to/model \
  --personality_desc data/personalitybench/description.jsonl \
  --question_dir data/personalitybench/questions \
  --output_dir outputs/baseline
```

### 5) 运行基准测试生成（示例）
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

### 6) 评测基准输出（示例）
```bash
python -m npti.eval.eval_bbh --input outputs/bbh --output_dir results/bbh_eval
python -m npti.eval.eval_gpqa --input outputs/gpqa --output_dir results/gpqa_eval
```

<!-- ## 引用
```bibtex
@article{persona_steering_2026,
  title     = {A Systematic Analysis of the Impact of Persona Steering on LLM Capabilities},
  author    = {TBD},
  journal   = {TBD},
  year      = {2026}
}
``` -->
