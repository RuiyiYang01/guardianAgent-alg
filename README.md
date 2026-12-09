# GuardianAgent

Official code for **GuardianAgent: Policy-Conditioned Risk-Adaptive
Anonymization with Verified Adversarial Escalation**.

**Accepted to Findings of EMNLP 2026.**

- [arXiv abstract](https://arxiv.org/abs/2608.29251)
- [Paper PDF](https://arxiv.org/pdf/2608.29251)

GuardianAgent combines policy matching and content transformation for privacy
protection. It uses an evidential fast path with an LLM fallback, the Adaptive
Multi-factor Risk Scoring Formula (AMRSF) to choose an
`allow`/`transform`/`deny` action and initial anonymization strength, and a
five-level anonymization hierarchy with verified adversarial escalation.

## Health demo

What changes when the same health message goes to a clinic, a research
provider or a data broker? Run the policy comparison first, then add a local
LLM to see which details it can infer after masking. **Neither mode needs an
API key.** The demo uses [eight fictional messages](examples/health.json).
It prints the original text. Use fictional inputs only.

### 1. Open the repository

Run one line at a time in Terminal (macOS or Linux). On a new machine with Git installed:

```bash
cd ~
git clone https://github.com/RuiyiYang01/guardianAgent-alg.git
cd guardianAgent-alg
```

If you already cloned the repository, open its directory instead. For a clean
checkout on `main` in your home directory, update it with:

```bash
cd ~/guardianAgent-alg
git pull --ff-only
```

### 2. Check Python and activate a virtual environment

Use Python 3.12 or 3.11. If you already have a working Python 3.12
environment at `~/.venv312`, run `source ~/.venv312/bin/activate` and
go to step 3.

For a fresh installation, check the interpreter first:

```bash
python3.12 --version
```

If that command is missing on macOS with [Homebrew](https://formulae.brew.sh/formula/python@3.12),
run `brew install python@3.12`. If you have Python 3.11, substitute
`python3.11` for `python3.12` below. On Linux, install the matching
`venv` package if Python reports that `ensurepip` is unavailable.

```bash
python3.12 -m venv .venv/health
source .venv/health/bin/activate
```

### 3. Install and verify the demo dependencies

Stay in the repository root. Both modes use spaCy for entity detection
and SQLAlchemy with an in-memory SQLite database for policy retrieval.

```bash
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
python -m spacy download en_core_web_sm
python -c "import spacy; print(spacy.__version__, spacy.load('en_core_web_sm').meta['version'])"
```

The last command printed `3.8.18 3.8.0` in our Linux tests with Python 3.11
and 3.12. If pip reports `No matching distribution found for spacy==3.8.18`,
check `python --version` inside the environment. Installing a new Python does
not update an old environment. Run `deactivate`, repeat step 2 with a fresh
directory, then repeat step 3.

### 4. Compare policies without an LLM

```bash
python -m scripts.demo_health
```

The default message H07 combines a night shift at an island's only bakery,
a medical device review, a date and an email address. The first three rows
change only the policy. The last two change the sharing context as well.

| Recipient and purpose | Retrieved policy | Risk | Decision | Initial level |
| --- | --- | ---: | --- | --- |
| Clinic, care request | Health use, consent, retention and access | 0.1882 | allow | — |
| Clinic, same request | Generic processing statement | 0.2823 | transform | L1 |
| Clinic, same request | No policy available | 0.6117 | deny | — |
| Service provider, research | Health research clause | 0.4237 | transform | L3 |
| Data broker, advertising | Generic processing statement | 0.6000 | deny | — |

The missing-policy warning is expected. The demo prints the retrieved clause
and computes `min(1, likelihood × severity × transparency multiplier)`.
For Health, scores below 0.20 allow disclosure, and scores from 0.55 deny it.
Only `transform` runs the anonymizer. No message is delivered to a recipient.

Both modes use the [decision engine](guardian_policy_agent/service/decider.py)
with its rule prior (0.5 with policy evidence, 1.0 without). The trained
classifier and decision cache are disabled. The sample supplies the Health
category. The demo ignores its fixed benchmark score and maps the computed
risk within the Health transform band to a starting level. Try
`python -m scripts.demo_health --sample H08` to change the text while
keeping the same policy scenarios.

### 5. Run adversarial verification with a local LLM

Install [Ollama](https://ollama.com/download). On macOS, open the Ollama app
and leave it running. On Linux, if the service is not running, start
`ollama serve` in a second terminal and leave it open. In the original
terminal with the Python environment active, run:

```bash
ollama --version
ollama pull qwen2.5:3b
ollama list
python -m scripts.demo_health --llm
```

The [model](https://ollama.com/library/qwen2.5:3b) download is about 1.9 GB.
We tested CPU inference. The demo connects to `127.0.0.1:11434` and needs
no cloud credentials. If the connection is refused, start Ollama. If the
model is missing, repeat the pull command. A failed call stops the demo.

The model rewrites each `transform` case. A separate request asks the same
model to infer details from the rewrite and a generic health prompt. The
guesser receives no reference annotations or separate copy of the original.
The lexical verifier checks guesses against the original locally.
If you set a different verifier for a previous experiment, run
`export VERIFIER_MODE=lexical` before this demo. Here is an
excerpt from our H07 run. Model outputs can vary.

```text
condition: diabetes (0.95, substring)
location: city (0.90, unmatched)
Max verified confidence 0.95 (threshold 0.60) -> escalate
```

Only matched guesses count toward escalation. A single shared word can
trigger a match, so `word overlap only` can be a false positive. The demo
labels rule-based fallbacks and lists sensitive spans still visible verbatim.
At the L5 cap the last rewrite is unchecked. In our run, the L5 request fell
back to L3 masking and left the condition visible. Neither a stop decision
nor a higher level guarantees clinical de-identification.

## Anonymization benchmark

To run the original five-sample smoke test and then the fixed-score health
baseline, use the same environment:

```bash
python -m scripts.benchmark_anonymizer_paths --no-llm --configs A --limit 5
python -m scripts.benchmark_anonymizer_paths --no-llm --configs A --samples examples/health.json --output-suffix _health
cat results/anonymizer_paths_benchmark_health.md
```

Configuration A appears under **Ablation**. It uses the supplied score
of 0.8 (L3) and skips the guesser. `N/A` means no guesser measurement.
In JSON, check `guesser_eval_enabled` before interpreting the legacy numeric
confidence fields. Disabled runs retain zero placeholders for compatibility.
For H03, the date and email become `[DATE]` and `[EMAIL]`, while the blood
glucose test remains visible. The Markdown and JSON reports contain the
original messages. On macOS, `open -t results/anonymizer_paths_benchmark_health.md`
opens the report in TextEdit. Configuration D adds LLM rewriting and
verification to this benchmark but also uses the supplied scores.

## Repository contents

This repository contains code associated with the EMNLP paper only:

- `guardian_policy_agent/models/`: evidential fast-path classifier and feature encoders;
- `guardian_policy_agent/retrieval/`: structured and lexical policy retrieval;
- `guardian_policy_agent/rag/`: slow-path prompting, model I/O, and response parsing;
- `guardian_policy_agent/service/decider.py`: AMRSF risk estimation and action decisions;
- `guardian_policy_agent/service/anonymizer.py`: five-level anonymization and verified escalation;
- `guardian_policy_agent/eval/`: evaluation implementations used by the paper; and
- `scripts/`: training, benchmark, ablation, robustness, and aggregation code.

Generated result files, raw model outputs, detailed result documents, datasets,
trained checkpoints, browser-extension code, deployment infrastructure, and
the separate system-paper implementation are intentionally not included.
Please obtain the public datasets from their original providers and follow
their licenses and terms of use.

## Full research setup

For the unit tests and research scripts, use a separate virtual environment
from the repository root. This installation includes PyTorch and model SDKs.

```bash
python3.12 -m venv .venv/research
source .venv/research/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Install `requirements-eval.txt` as well when reproducing comparisons that use
FLAIR, Microsoft Presidio, Hugging Face datasets, or transformer pipelines.

For experiments that use an LLM, configure an OpenAI-compatible local server,
OpenAI, or Gemini through environment variables. For example, for a local
OpenAI-compatible endpoint:

```bash
export LLM_PROVIDER=local
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL=meta-llama/Llama-3.2-3B-Instruct
export LLM_API_KEY=dummy-key
export LLM_JSON_MODE=true
```

The lexical verifier is the default. Set `VERIFIER_MODE=semantic` to use the
semantic-support variant reported in the paper. The default semantic threshold
is `0.25` and can be changed with `VERIFIER_SEM_THRESHOLD`.

### Other benchmarks

The main anonymization benchmark accepts `tab`, `staab-synth`, and
`pii-masking` through `--corpus` once the corresponding datasets are available:

```bash
PYTHONPATH=. python scripts/benchmark_anonymizer_paths.py \
  --corpus staab-synth --limit 200 --seed 42
```

Additional scripts reproduce the paper's AMRSF studies, verifier ablations,
external attribute-inference evaluation, backbone checks, multi-seed runs, and
model-based diagnostics. Each script documents its expected inputs and command
line at the top of the file.

Run the included unit tests with:

```bash
python -m pytest -q
```

## Licensing

GuardianAgent code is available under the [MIT License](LICENSE).
The eight fictional disclosures in [examples/health.json](examples/health.json)
are dedicated to the public domain under [CC0 1.0](examples/LICENSE).
External datasets and models retain their own terms.

The following third-party prompts are also covered by the [MIT License](LICENSE).

- [llm-anonymization](https://github.com/eth-sri/llm-anonymization/blob/main/LICENSE.txt)
  (Copyright (c) 2024 Anonymous Authors) in `scripts/baselines/staab_wrapper.py`
  and `scripts/eval_attribute_inference.py`.
- [AgentStealth](https://github.com/tsinghua-fib-lab/AgentStealth/blob/main/LICENSE)
  (Copyright (c) 2025 FIB LAB, Tsinghua University) in
  `scripts/baselines/agentstealth_wrapper.py`.

## Citation

```bibtex
@article{yang2026guardianagent,
  title   = {GuardianAgent: Policy-Conditioned Risk-Adaptive Anonymization with Verified Adversarial Escalation},
  author  = {Yang, Ruiyi and Lihinikaduarachchi, Gayathri and Masood, Rahat and Salim, Flora D. and Kanhere, Salil S.},
  journal = {arXiv preprint arXiv:2608.29251},
  year    = {2026},
  note    = {Accepted to Findings of EMNLP 2026}
}
```
