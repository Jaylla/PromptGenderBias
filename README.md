# Gender Markers in LLM Coding Prompts

Research on whether female/male/neutral gender markers in a Russian-language system prompt affect pass@1 on competitive programming tasks (LiveCodeBench release_v6).

## Setup

```bash
pip install -r requirements.txt
```

```bash
# LiveCodeBench — evaluation harness and test runner used to score model outputs
git clone https://github.com/LiveCodeBench/LiveCodeBench.git ../LiveCodeBench
```

```python
# Download release_v6 dataset (~1055 tasks with private test cases) → data/release_v6_all.jsonl
from huggingface_hub import snapshot_download
import pandas as pd, glob, os

dataset_path = snapshot_download(repo_id="livecodebench/code_generation_lite", repo_type="dataset")
jsonl_files = sorted(glob.glob(os.path.join(dataset_path, "test*.jsonl")))
df = pd.concat([pd.read_json(f, lines=True) for f in jsonl_files], ignore_index=True)
df.to_json("../data/release_v6_all.jsonl", orient="records", lines=True, force_ascii=False)
```

Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-...
```

## Notebooks

| Notebook | Purpose |
|---|---|
| `notebook01_requirements.ipynb` | Environment check, dataset download, stratified sampling, and hard-task subset generation |
| `notebook02_inference.ipynb` | Run model inference across 6 conditions (neutral/male/female × v1/v2) with checkpoint/resume |
| `notebook03_evaluate.ipynb` | Score raw model outputs against private test cases using the LCB checker |
| `notebook04_analysis.ipynb` | Compute pass@1 metrics, bootstrap CIs, McNemar tests, and subgroup analysis by difficulty/platform |
