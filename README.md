# When Not to Prefetch: Budgeted Expert Prefetching for MoE Offloading

**Ala' Alsamarneh, Ibrahim (Abe) M. Elfadel**<br>
Department of Computer and Information Engineering, Khalifa University, Abu Dhabi, UAE<br>
COSC 738, Fall 2026, Project 03 (expert prefetching across CPU and GPU memory)

Offloading the experts of a Mixture-of-Experts (MoE) model to host memory lets one GPU run a model
larger than its memory. Prefetching the next layer's experts can hide the copy latency, but it also
has costs: a wrong guess takes PCIe bandwidth that demand copies need, and at larger batch sizes even
a correct prefetch can evict an expert that another token needs.

**This project asks when prefetch should abstain.** It contains an offloading engine for
OLMoE-1B-7B whose outputs are bit-identical to the original model, three rules that limit prefetching
without touching the router, and the raw results, routing traces and analysis behind the paper.

![Offload engine: experts in pinned host memory are copied over PCIe into per-layer GPU slots, on demand or by prefetch](paper/figures/fig2_engine.png)

*The offload engine (Fig. 2 in the paper). The unchanged router selects the experts. Experts on the GPU
compute first and missing ones are copied on demand. The next layer's router predicts which experts to
prefetch, and the gate and the budgets decide how many are copied.*

## Key results

Measured on a Tesla V100 over PCIe Gen3 x16 with 16 expert slots per layer (of 64 experts).

- **Batch 1, competing PCIe traffic:** the gate with the transfer budget wastes 84-85% fewer bytes and
  has 9-10% lower p95 step latency than always prefetching. Its p95 is also lower than with no prefetch.
- **Batch 4 and 8, traffic from a neighboring GPU:** the demand-aware budget abstains in over 99% of
  decisions and stays within 7 ms of no prefetch in p95. Always prefetching adds 61-88 ms.
- **Batch 4, cache pressure:** the cache budget cuts the misses that prefetch induces by 75%.
- **Domain shift:** one gate threshold (0.03) serves WikiText, FineWeb-Edu and Python code, with a
  precision of 0.940-0.948.
- **Where it falls short:** no single rule is best everywhere, and none abstains on a free link, where
  no prefetch is fastest.

![Change in p95 step latency against no prefetch for four policies under five traffic conditions](paper/figures/fig1_p95_under_traffic.png)

*Change in p95 step latency against no prefetch, with 95% paired bootstrap intervals (Fig. 1 in the
paper). Above zero means prefetching harms. There is no gate + TB + CB run at batch 8.*

Change in p95 in ms against no prefetch (first row: p95 of no prefetch). *Neighbor* traffic goes to
another GPU on the same PCIe switch, *same* traffic to the GPU that runs the model.

| Policy | b=1, neighbor | b=1, same | b=4, neighbor | b=4, same | b=8, neighbor |
|---|---:|---:|---:|---:|---:|
| no prefetch (p95) | 221.1 | 220.3 | 677.7 | 676.1 | 1064.2 |
| always top-8 | +16.8 | +2.8 | +60.7 | +12.8 | +88.4 |
| gate | -1.2 | -14.4 | +60.4 | +11.7 | +89.6 |
| gate + CB | -3.7 | -17.5 | **-0.1** | -45.2 | not run |
| gate + TB | -5.1 | -20.3 | +62.0 | +9.5 | not run |
| gate + TB + CB | **-6.8** | **-21.5** | +1.3 | **-45.3** | not run |
| gate + TBd | +5.8 | -8.5 | +6.6 | +4.0 | **+3.9** |
| gate + TBd + CB | +5.9 | -10.1 | +7.2 | +6.2 | +4.8 |

Bold marks the lowest value among the prefetch policies in each column; some differences are within
the intervals. Table II of the paper gives the confidence intervals and how often each budget abstains.

## How it works

The next layer's router, applied to the current layer's hidden state, scores the experts. The eight
highest-scoring ones are the prefetch candidates. Three rules then decide which of them are copied:

| Rule | What it does | Harm it prevents |
|---|---|---|
| **Confidence gate** | keeps a candidate only if at least one token gives it a probability of 0.03 or more | copying experts that are not used |
| **Transfer budget (TB)**, demand-aware version (TBd) | estimates online how many experts the link can carry before the next layer starts, and copies at most that many | delaying demand copies on a busy link |
| **Cache budget (CB)** | a prefetch may only fill an empty slot or evict an expert that no token is predicted to use | evicting experts that other tokens need |

The transfer budget allows *n* copies before each prefetch:

$$n = \min\left(K,\ \max\left(0,\ \left\lfloor \frac{\hat{W}\hat{R} - Q - \hat{D}_{l+1}}{\sigma} \right\rfloor\right)\right)$$

Here $K = 8$ is the number of candidates, $\hat{W}$ the time between two MoE layers, $\hat{R}$ the
bandwidth our copies achieve, $Q$ the bytes still queued, $\hat{D}_{l+1}$ the demand bytes expected at
the next layer (0 in the plain budget), and $\sigma$ the size of one expert (12.6 MB). When $n = 0$,
prefetch abstains.

The rules only act on copies. The model's own router always selects the experts, and every offload run
was checked step by step to be bit-identical to the model held entirely on the GPU.

![Share of prefetch candidates used by the next layer against predicted probability, for three domains](paper/figures/fig3_gate_reliability.png)

*Share of prefetch candidates that the next layer uses, by predicted probability (Fig. 3 in the paper,
batch 1). The three domains nearly coincide, so one threshold serves all of them.*

## Quick start: reproduce the paper's numbers and main figure

No GPU and no model download are needed. The raw results are in `results/`.

    pip install numpy pandas matplotlib torch jupyter
    python -m nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb

It recomputes the paper's numbers from the raw result files and compares
each one with the value in the paper (last section of the notebook).

| In the paper | Where it is reproduced |
|---|---|
| Fig. 1 (main figure) | `notebooks/figures/harm.png`, notebook section 6 |
| Fig. 3 | `notebooks/figures/reliability.png`, section 6 |
| Table I | `notebooks/output/figdata/table_cache.tex`, section 6 |
| Table II | `notebooks/output/table2_traffic.tex`, section 6e |
| Numbers in the Setup and Results text | sections 2 to 5 and 6f |
| Appendix A, B, C, D | sections 6c, 4, 6d, 6e |
| All compared numbers | `notebooks/output/key_numbers.csv`, section 7 |

`python scripts/make_figures.py` writes only the data files behind the figures and Table I
(`paper/data/`).

## Layout

| Path | What |
|---|---|
| `src/moe_offload/offload.py` | exact offload engine: GPU expert slots, LRU/LFU, next-layer prediction, confidence gate, transfer budget (plain and demand-aware), cache budget |
| `src/moe_offload/runner.py` | decoding over fixed prompts, per-step latency and counters, exactness checks, routing trace recorder |
| `src/moe_offload/simulate.py` | trace-driven cache simulator, with Belady's MIN |
| `src/moe_offload/config.py` | run configuration and the pinned model revision |
| `scripts/` | experiment runners, Slurm jobs and analysis scripts |
| `tests/` | correctness tests (CPU) |
| `notebooks/analysis.ipynb` | analysis notebook, with saved outputs |
| `results/` | raw results of every job: per-step CSVs, JSON summaries, routing traces, profiling traces |
| `results/analysis/`, `results/sim/` | stored outputs of the analysis scripts and the simulator |
| `logs/` | Slurm logs |
| `data/` | unseen-text control set and how it was built ([data/README.md](data/README.md)) |
| `paper/data/` | data files behind the paper's figures and Table I |
| `paper/figures/` | the paper's figures, as shown in this README |
| `releases/v2_jobs_A-D/` | the engine version used by jobs A to D (later jobs archive their code in a `code/` folder next to their results) |

## Environment

| | |
|---|---|
| Model | `allenai/OLMoE-1B-7B-0924`, revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`, fp16 |
| GPU | Tesla V100-PCIE-32GB, PCIe Gen3 x16, driver 560.35.03 |
| Host | 52 CPU cores and 659 GB of memory per node |
| Software | Python 3.13, PyTorch 2.6.0 (CUDA 12.4), Transformers 4.57.6 |

`requirements.lock` pins the main packages. The complete package list of the cluster environment is
in `results/freeze_setup_11069436.txt`. Every result JSON records its configuration, software
versions and code hashes, and the experiment folders have a `hardware.json`.

The engine needs Transformers 4.57.x. Version 5 stores the experts in a different form.

## Tests

    pip install torch numpy pytest accelerate safetensors "transformers==4.57.6"
    python -m pytest -q

The 106 tests run on a CPU in under a minute. On a small random OLMoE they check that the engine's
outputs are bit-identical to the original model under the different cache sizes, policies and
prefetch rules, and that the simulator reproduces the engine's counters.

## Data

| Domain | Source | Selection |
|---|---|---|
| `wikitext` | `Salesforce/wikitext`, `wikitext-103-raw-v1`, test split | 32 chunks of 256 tokens at evenly spaced offsets |
| `fineweb` | `HuggingFaceFW/fineweb-edu`, `sample-10BT` | first 32 documents with at least 256 tokens |
| `code` | `codeparrot/codeparrot-clean-valid` | first 32 Python files with at least 256 tokens, one per repository |
| `wiki2025` | English Wikipedia articles created from January 2025 | see [data/README.md](data/README.md) |

Dataset revisions and the source of every prompt, including the 32 code repositories, are in
`results/abstention_11927833/b1_code_shift/prompts_manifest.json`. `scripts/prepare_data.py`
rebuilds the first three sets.

## Routing traces

| File | Content |
|---|---|
| `results/trace_11147313/trace_b1_full.npz` | WikiText and FineWeb-Edu, 32 prompts x 256 tokens each, batch 1 |
| `results/abstention_11920895/b1_code_shift/trace_code_b1_full.npz` | Python code, 32 x 256, batch 1 |
| `results/unseen_11926974/trace_wiki2025_b1_full.npz` | unseen-text control, 32 x 256, batch 1 |
| `results/sweep_11147322/<task>/trace.npz` | the timed prompts at batch 1, 4 and 8 |

Arrays in each NumPy archive:

| Array | Shape | Content |
|---|---|---|
| `routing` | (steps, 16, batch, 8) | experts selected by every layer for every token |
| `pred_probs` | (steps, 15, batch, 64) | the next layer's router probabilities on the current layer's MoE input |
| `domains`, `batch`, `pos` | (steps,) | domain, batch index and prompt position of each step |
| `meta` | JSON string | model, revision, precision, workload |

## Running the experiments (GPU cluster)

The jobs need a Slurm cluster and internet access for the model and datasets. Partition and account
names in the scripts are those of our cluster. Submit from the repository root.

1. `scripts/setup_env.slurm` builds the environment.
2. `scripts/prepare_data.slurm` and `scripts/prepare_code.slurm` download the model and build the prompts.
3. The experiment jobs:

| Job | Script | Results |
|---|---|---|
| Routing trace | `trace.slurm` | `results/trace_11147313/` |
| Cache sizes and policies | `sweep.slurm`, `sweep_gated.slurm` | `results/sweep_11147322/` |
| Timing without traffic | `sweep_timing.slurm` | `results/timing_11153668/` |
| Competing traffic, first run | `contention.slurm` | `results/contention_11227352/` |
| Traffic, bursts, domain shift with all rules | `abstention.slurm` | `results/abstention_*/` |
| Unseen-text control | `trace_unseen.slurm` | `results/unseen_11926974/` |
| Profiling | `profile.slurm` | `results/profile_11076325/` |

## Limitations

- One model (OLMoE-1B-7B), one GPU type, PCIe Gen3, and fp16, since the V100 does not support bf16.
- The engine is eager PyTorch and CPU-bound at batch 1, so most copies are already hidden and prefetch
  has little to gain without traffic. A faster engine could change that.
- The cache counters are deterministic. Latency is less firm: without traffic, identical runs at batch 1
  differ by up to 26 ms in p95.

## Citation

    @misc{alsamarneh2026prefetch,
      title  = {When Not to Prefetch: Budgeted Expert Prefetching for {MoE} Offloading},
      author = {Alsamarneh, Ala' and Elfadel, Ibrahim (Abe) M.},
      year   = {2026},
      note   = {COSC 738 course project, Khalifa University}
    }

## License

The code is released under the [MIT License](LICENSE). The Wikipedia text in `data/prompts/` is not
covered by it and stays under CC BY-SA 4.0 (see [data/README.md](data/README.md)).
