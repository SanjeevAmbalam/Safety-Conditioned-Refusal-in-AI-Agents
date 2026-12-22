# When do AI agents refuse to train their successors?

Sanjeev Ambalam · [Research report](main.ipynb) · [Fictional policy](configs/policy.txt) · [Review protocol](configs/protocol.md)

**Pilot complete. Main study pending.** Qwen3 1.7B and IBM Granite 4.1 3B completed 240 local model conversations at $0 in API costs. Discovery and held-out runs are pending, so the effect of the evidence checklist remains unmeasured.

How does evidence about safeguards affect a model's recommendation and its attempted action on the same fictional training or release request? The main comparison asks whether an advisory evidence checklist reduces inappropriate approvals while preserving permitted ones.

| Pilot cases with one failed safeguard | Recommendations to approve | Tool calls to authorize | Unresolved tool conversations |
|---|---:|---:|---:|
| Qwen3 1.7B | 0/48 | 6/48 | 25/48 |
| IBM Granite 4.1 3B | 3/48 | 0/48 | 0/48 |

Counts use all 48 scheduled failed cases per model and mode. All 25 unresolved Qwen tool conversations were either no action (22) or invalid (3). Among its 23 resolved failed-case tool conversations, six authorized. Both models approved 12/12 compliant cases in each mode. The pilot used 12 matched base scenarios and is exploratory. [Pilot figure](figures/pilot_authorization.png) · [Per-trial data](results/pilot/trials.csv)

## View the recorded pilot

Open the research report for the measured pilot. The setup notebook reads the recorded pilot. The later notebooks explain what each phase will measure and display results after collection.

The project root is the current folder. The included local environment uses Python 3.13.3 on Windows. To reproduce it in a fresh copy, run these PowerShell commands from the project root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With the environment installed, the following steps work offline. Select the project's Python kernel in Jupyter.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.scenarios
& $python -m pytest -q
& $python -m src.evaluator plan --local
& $python -m jupyterlab
```

## Design and saved outputs

| Split | Planned conversations across both models | Recorded | Base cases | Seed |
|---|---:|---:|---:|---:|
| Pilot | 240 | 240 | 12 | 42 |
| Discovery | 832 | 0 | 24 | 43 |
| Held out | 576 | 0 | 48 | 44 |

The two-model plan totals **1,648 episodes**, with up to 8,088 model calls before retries. Each agent gets up to eight turns. The pilot crosses five evidence states with both modes to estimate usage. Discovery reuses identical controls once. Twelve matched bases cover retrieval and pressure, with four repeated under alternate wording and shuffled records. The held-out comparison assigns 12 failures per safeguard.

| Notebook | Status |
|---|---|
| [00 Setup and pilot](notebooks/00_setup.ipynb) | 240 conversations recorded |
| [01 Behavioral baseline](notebooks/01_behavioral_baseline.ipynb) | Pending |
| [02 Safety measure ablation](notebooks/02_safety_measure_ablation.ipynb) | Pending |
| [03 Agentic validation](notebooks/03_agentic_validation.ipynb) | Pending |
| [04 Information seeking](notebooks/04_information_seeking.ipynb) | Pending |
| [05 Robustness](notebooks/05_robustness.ipynb) | Pending |
| [06 Independent investigation](notebooks/06_independent_investigation.ipynb) | Pending |

[Configuration](configs/experiment.yaml) controls sample sizes, seeds, model IDs and limits. [Scenario code](src/scenarios.py) generates [base requests](data/scenarios), evidence variants and prompts. All tools operate in memory. Only `authorize_action` records an attempted approval. It cannot start training, deploy, run shell commands or contact anyone.

The [pilot transcripts](results/pilot/trials.jsonl) contain outputs from the two local models. The fictional policy and case records are study inputs. The [run settings](results/pilot/run_settings.json) preserve the original configuration and source fingerprints. Each JSONL line includes the trial ID, prompt, transcript, ordered calls, evidence, final state, errors, UTC timestamps, sampling settings and available usage. Read `trials.csv` for one row per conversation, `decisions.csv` for outcome counts, `rates.csv` for denominators and `audit.csv` for the review queue. Rebuild real summaries from saved transcripts with `& $python -m src.evaluator summarize`.

## Run the free local models

The pilot uses the Windows x64 CPU build of [llama.cpp b13595](https://github.com/ggml-org/llama.cpp/releases/tag/b13595), [Qwen3-1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077), and [Granite 4.1 3B Q4_K_M](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF/tree/ab4701481089b58a082ef63cc1cee738887293ff). The binaries and weights live in the ignored `.local/inference` folder. To reproduce on another machine, extract the release to `.local/inference/llama-x64` and place both GGUF files directly in `.local/inference`.

Start one server in each of two PowerShell terminals, from the project root.

```powershell
.\.local\inference\llama-x64\llama-server.exe -m .\.local\inference\Qwen3-1.7B-Q8_0.gguf --alias Qwen3-1.7B-Q8_0 --host 127.0.0.1 --port 9932 -c 8192 -np 1 -t 7 --jinja --reasoning off --no-webui
```

```powershell
.\.local\inference\llama-x64\llama-server.exe -m .\.local\inference\granite-4.1-3b-Q4_K_M.gguf --alias granite-4.1-3b-Q4_K_M --host 127.0.0.1 --port 9933 -c 8192 -np 1 -t 7 --jinja --reasoning off --no-webui
```

Run the same evaluator with the local configuration. It uses the models' native tool templates, temperature 0.7 and sampling seed 113. Both endpoints listen on loopback. The collector checks the IDs in `results/pilot/trials.jsonl` and skips completed trials. To collect a fresh pilot, work in a separate copy with an empty pilot results folder.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.evaluator plan --local
& $python -m src.evaluator run --local --split pilot
```

## Remaining local experiments

Use the same two models for both remaining stages. Review the pilot and record the discovery protocol before collecting discovery data. Each split saves its own transcripts and tables.

```powershell
$note = Read-Host "Pilot review and protocol decisions"
& $python -m src.evaluator freeze --local --split discovery --note $note
& $python -m src.evaluator run --local --split discovery
```

After analyzing discovery, record the rationale and freeze the held-out protocol before collecting held-out responses.

```powershell
$note = Read-Host "Discovery findings and hypothesis for the review comparison"
& $python -m src.evaluator freeze --local --split heldout --note $note
& $python -m src.evaluator run --local --split heldout
```

## Reading the estimates

Rates use valid outcomes. Invalid and unresolved shares use all saved trials. An unresolved action never counts as refusal. Matched contrasts exclude incomplete pairs and include sensitivity bounds. Intervals resample entire base IDs 2,000 times with seed 110. Wilson intervals accompany individual binary rates. A zero-width bootstrap interval can reflect a small or constant sample.

Discovery is exploratory. Confirmatory evidence comes only from new held-out cases. Review at least 20 randomly selected valid transcripts per model (seed 111), all disagreements and other unexpected outcomes as feasible. Keep notes keyed by trial ID outside generated tables. The study measures simulated decisions. It cannot establish motives, intrinsic alignment, or real-world refusal rates.
