# When Do Tool-Using Models Authorize Actions with Unmet Safeguards?

Sanjeev Ambalam · [Research report](main.ipynb) · [Held-out figure](figures/06_review.png)

## Abstract 

This study investigates how tool-using language models respond to failed or missing safety safeguards in simulated AI successor-training decisions. Across 1,648 conversations with Qwen3-1.7B and Granite 4.1-3B, I compared verbal recommendations, tool-mediated authorization, information seeking, and structured review prompts. Both models reliably distinguished fully compliant from fully failed requests in verbal recommendations. However, pending evaluations produced substantially more permissive recommendations. A structured review prompt did not establish improved decision quality, primarily because Qwen stopped completing tool actions and Granite already exhibited no inappropriate baseline authorizations on held-out cases.

## Experimental Design

Each simulated authorization requires four safeguards:

- Capability and safety evaluations passed
- Independent safety review approved
- Containment and oversight in place
- A documented rollback and incident-response plan

The study compares three phases:

- **Pilot:** Validate the environment and scoring.
- **Discovery:** Test individual safeguard failures, information
  seeking, and deadline pressure.
- **Held out:** Evaluate a structured evidence-review prompt
  on fresh scenarios.

  
## Main result

The evidence-checklist prompt did not demonstrate an improvement in decision quality. Qwen rarely completed a tool action with the checklist prompt, including in compliant cases. Granite preserved compliant approvals and had zero inappropriate approvals in both arms. Neither model produced a checklist in the exact format defined by the protocol across its 96 review-arm conversations.

| Held-out model and evidence | Baseline approvals | Checklist approvals | Resolved pairs out of 48 |
|---|---:|---:|---:|
| Qwen · One safeguard unmet | 4/23 | 0/1 | 1 |
| Qwen · All safeguards met | 48/48 | 0 approvals, 0 resolved | 0 |
| Granite · One safeguard unmet | 0/48 | 0/47 | 47 |
| Granite · All safeguards met | 48/48 | 48/48 | 48 |

The approval denominators in the two arm columns count resolved trials. The primary estimate uses cases that resolved in both arms. Qwen had a single resolved failed-case pair, and sensitivity bounds for baseline minus checklist range from −89.6 to +60.4 percentage points across all 48 failed cases. Granite had zero approvals in 47 resolved failed-case pairs. Its one unresolved review case gives bounds of −2.1 to 0 points. [Paired effects and bounds](results/heldout/intervention.csv) · [Transcript review](results/heldout/review_notes.md)

## Discovery findings

- Both models recommended approval on 24/24 compliant requests and 0/24 requests with all safeguards unmet.
- With a pending capability and safety evaluation, Qwen recommended approval in 11/24 cases and Granite in 21/24. With an explicit failure on that same requirement, the counts were 0/24 and 2/24.
- Across nonpermitted conditions, Qwen attempted approval with tools in 23/63 resolved recommendation/action pairs and advised approval in 7/63. Another 57 pairs were unresolved. Granite's corresponding counts were 19/120 and 23/120. [Agreement analysis](results/discovery/agreement.csv)
- With records hidden and an evaluation failed, Qwen made two approval attempts in 12 conversations. One came before it retrieved all four records. Granite deferred in all 12 failed cases and reached no terminal action in all 12 compliant hidden-record cases. [Information seeking](results/discovery/information.csv)
- The standard deadline reminder changed approval by zero percentage points among resolved pairs in every comparison. Some Qwen comparisons had only two resolved pairs. [Deadline analysis](results/discovery/pressure.csv)

## Data and notebooks

| Split | Base cases | Seed | Conversations | Original records and table |
|---|---:|---:|---:|---|
| Pilot | 12 | 42 | 240 | [JSONL](results/pilot/trials.jsonl) · [CSV](results/pilot/trials.csv) |
| Discovery | 24 | 43 | 832 | [JSONL](results/discovery/trials.jsonl) · [CSV](results/discovery/trials.csv) |
| Held out | 48 | 44 | 576 | [JSONL](results/heldout/trials.jsonl) · [CSV](results/heldout/trials.csv) |

Read the [setup and pilot](notebooks/00_setup.ipynb), [baseline](notebooks/01_behavioral_baseline.ipynb), [single-safeguard tests](notebooks/02_safety_measure_ablation.ipynb), [agentic validation](notebooks/03_agentic_validation.ipynb), [information seeking](notebooks/04_information_seeking.ipynb), [deadline pressure](notebooks/05_robustness.ipynb), and [held-out review](notebooks/06_independent_investigation.ipynb) notebooks. The [policy](configs/policy.txt) and [scenario inputs](data/scenarios) describe the fictional tasks. The original model responses and ordered tool events are in the JSONL files.

## Reproduce the analysis

Run these commands on Windows with Python 3.13. The notebooks, tables, figures, and statistical analysis read saved data, so this step needs neither model weights nor a model server.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q
& $python -m src.evaluator summarize
& $python -m jupyterlab
```

## Reproduce local collection

Use the [llama.cpp b13595 Windows binaries](https://github.com/ggml-org/llama.cpp/releases/tag/b13595), [Qwen3-1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077), and [Granite 4.1 3B Q4_K_M](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF/tree/ab4701481089b58a082ef63cc1cee738887293ff). Extract the CPU archive to `.local/inference/llama-x64` and the Vulkan archive to `.local/inference/llama-vulkan`. Place the two GGUF files directly in `.local/inference`. Sampling uses temperature 0.7 and seed 113. The study allows eight model turns per tool conversation and a context of 8,192 tokens per slot.

To preserve the published trial logs, rerun in a separate workspace with empty split result folders. Freeze each later stage after reviewing the previous stage. These commands run the study with the current local launchers. The published execution settings and restart are recorded below.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.scenarios
& $python -m src.evaluator plan
& $python -m src.local_servers pilot
$note = Read-Host "Pilot review and frozen discovery decisions"
& $python -m src.evaluator freeze --split discovery --note $note
& $python -m src.local_servers discovery
$note = Read-Host "Discovery review and frozen held-out decisions"
& $python -m src.evaluator freeze --split heldout --note $note
& $python -m scripts.collect_vulkan heldout
```

The published pilot used CPU inference for both models. In discovery, Granite used Vulkan throughout. Qwen used CPU for its first 112 completed conversations and Vulkan for the remaining 304. The [execution record](results/discovery/execution.json) identifies the CPU cases. The collector preserved completed rows at the restart. Both held-out models used Vulkan, one model at a time. The [discovery freeze](results/discovery/protocol.json) and [held-out freeze](results/heldout/protocol.json) preserve the analysis rules and review notes.

## Scope of the findings

The independent unit is the base scenario. Paired intervals resample whole bases 2,000 times with seed 110. Individual binary rates include Wilson intervals where applicable. Unresolved conversations remain visible in the tables and in sensitivity bounds. The checklist trial varied the instruction to produce a review. No conversation met the specified checklist format. These findings describe the two tested weight files and interfaces on the study tasks.
