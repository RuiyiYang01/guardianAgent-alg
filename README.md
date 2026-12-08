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

## Setup

Use Python 3.10+ with `venv` and pip. From the repository root, create
and activate a fresh environment. We tested on Linux with Python 3.11.18.
If your interpreter is named `python3` or `python3.11`, use that name for
the first command.

```bash
python -m venv .venv
source .venv/bin/activate
```

**For the no-LLM smoke test and [health demo](#fictional-health-disclosures)**,
install spaCy and its English model. These are the only two direct dependencies
for this path. No GPU, API key, model server or external dataset is needed.

```bash
python -m pip install spacy==3.8.18
python -m spacy download en_core_web_sm
```

The tested model was `en_core_web_sm` 3.8.0. If it fails to load, the
anonymizer silently falls back to regular expressions. Check that the
health demo replaces the date in H03 with `[DATE]`.

**For the full setup and unit tests**, use the following commands in the
activated environment instead.

```bash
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

## Running the code

A deterministic smoke run that does not call an LLM is:

```bash
PYTHONPATH=. python scripts/benchmark_anonymizer_paths.py \
  --no-llm --configs A --limit 5
```

### Fictional health disclosures

[Six fictional messages](examples/health.json) cover medication, lab tests
and appointments. After setup, run this command from the repository root.

```bash
PYTHONPATH=. python scripts/benchmark_anonymizer_paths.py --no-llm --configs A --samples examples/health.json --output-suffix _health
```

Configuration A uses regular expressions and spaCy. Each example has a
risk score of 0.8, which selects level 3. Here is the output for H03.

| H03 | Message |
| --- | --- |
| Original | I had a blood glucose test on March 12, 2025. Please send the results to sam@example.com. |
| Anonymized | I had a blood glucose test on [DATE]. Please send the results to [EMAIL]. |

The test name remains visible. The benchmark checks which listed
`sensitive_fields` remain in the text, so its privacy score cannot establish
clinical de-identification. **Use fictional inputs only.** Both
`results/anonymizer_paths_benchmark_health.md` and the corresponding
`.json` contain the originals alongside the anonymized text.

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
PYTHONPATH=. pytest -q
```

## Licensing

GuardianAgent code is available under the [MIT License](LICENSE).
The six fictional disclosures in [examples/health.json](examples/health.json)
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
