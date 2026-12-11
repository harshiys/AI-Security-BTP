# Securing Multi Agent LLM Environment  

B.Tech Project. A layered defense that checks a model adapter **before** it is loaded, then watches how agents behave **while** they run.

[Project document](https://docs.google.com/document/d/1VaQ6lid_3EZDLLs3-byoLjSSNBvSLnRz5flKGSNay3U/edit?usp=sharing) · [Project brief](SentinelMesh_Project_Brief.md.pdf) · [Proposal](SentinelMesh_BTP_Proposal.docx) · [Research paper](Research_Paper_Multi-Agent_LLM_Security.docx)

> **Status:** research prototype. Results come from small samples and are not evidence of production-level detection.

## Checkpoints

| Checkpoint | What it does | Status |
|---|---|---|
| [1. Static supply-chain scanner](checkpoints/checkpoint-1/) | Scores LoRA adapters from their weights; signs verdicts with Ed25519; gates loading | Implemented |
| [2. Runtime agent trust](checkpoints/checkpoint-2/) | Behavioural drift, communication graph and ML scoring over agent logs | Prototype, offline on recorded logs |
| 3. Ingestion prompt-injection guardrail | Screens content before agents consume it | Planned, not yet in this repository |

All checkpoints emit the same five-field record: `checkpoint_id`, `item_id`, `verdict` (`pass` / `flag` / `block`), `score` (0 to 1, higher is riskier) and `timestamp`.

## Results so far

### Checkpoint 1 (PADBench, 60 adapters, logistic regression)

Held-out test set of 12 adapters (6 benign, 6 backdoored):

| Policy | Backdoors caught | Benign wrongly stopped | 
|---|---|---|
| `block` only | 4 of 6 | 0 of 6 |
| `flag` or `block` | 6 of 6 | 1 of 6 |

Limits: the label mapping is **provisional** (not confirmed against PADBench metadata), train and test come from one configuration, and 12 samples give very wide confidence intervals.

### Checkpoint 2 (TAMAS direct prompt injection, 10 runs, 40 agent-runs, 3 positives)

| Component | Result |
|---|---|
| ML model (logistic regression on behaviour and graph features) | 0 of 3 positives flagged |
| Fused output (ML + behavioural drift) | 3 agents flagged, all 3 positives; 0 of 37 others |

The three flags come from the drift score, not the ML model. With 3 positives, and drift values close to the 0.60 threshold, this needs validation on more data. The label means "the agent called the tool named in the injected instruction", not "the attack succeeded".

The impersonation, rogue-delegation and sleeper-agent scenarios are illustrative: the CLI prints a fixed verdict for them and does not yet run a detector. Message provenance (HMAC-SHA256) is a protocol demo; the recorded logs carry no signatures.

## Quick start

```bash
git clone https://github.com/harshiys/AI-Security-BTP.git
cd AI-Security-BTP
git lfs pull   # adapter samples are stored in Git LFS
```

**Checkpoint 1**

```bash
cd checkpoints/checkpoint-1
pip install -r requirements.txt
python tests/run_all_tests.py
```

Known issue: the gatekeeper tests on sample adapters fail on a fresh clone because `scanner_public.pem` is not committed. The 12 trust-chain attack tests pass.

**Checkpoint 2**

```bash
cd checkpoints/checkpoint-2
pip install numpy pandas scikit-learn tabulate networkx jsonschema joblib
python run_checkpoint2.py          # rewrites the result files
python verify_cp2.py --all
python tests/run_all_cp2_tests.py
```

Collecting new TAMAS logs also needs AutoGen and a Groq API key; see [the CP2 pipeline guide](checkpoints/checkpoint-2/README_CP2_MLA_MLB.md). Never commit API keys or private signing keys.

## Repository layout

```
checkpoints/
  checkpoint-1/   scanner, trust chain, tests, PADBench outputs
  checkpoint-2/   cyber telemetry, ML pipeline, trust layer, TAMAS logs
```

## Team

| Member | Area |
|---|---|
| Harshita Verma | CP1 cybersecurity |
| Prerna | CP1 machine learning |
| Shravya | CP2 cybersecurity |
| Shaily | CP2 machine learning |

Supervisor: Dr. Priyank Jain, IIIT Pune

## Acknowledgements

Uses the PADBench adapter dataset and the TAMAS multi-agent benchmark (vendored under `checkpoints/checkpoint-2/TAMAS/` with its own licences).
