# Parcae Exact-ZOH Full-Matrix Control

This fork changes Parcae's diagonal injection so the full-matrix input write uses the exact zero-order-hold input gain instead of the current Euler input gain.

The implementation is in [`parcae_lm/modules/injection.py`](parcae_lm/modules/injection.py). The motivation, derivation, and experiment discussion are in the release note: [Exact Input Writes Improve Stable Looped Language Models](https://huskydoge.github.io/husky-blog/posts/recursive_models/improve-parcae/).

## Reproduce Checks

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_exact_zoh_injection.py -q
```

The focused tests cover the Exact-ZOH gain, its boundedness relative to the Euler step, and the full-matrix row-rescaling equivalence used in the blog discussion.

## Train and Evaluate

This fork makes the standard Parcae configs train the Exact-ZOH variant.

```bash
python -m pip install -e '.[dev]'
python scripts/download_data.py fineweb-100bt

bash runs/run_training.sh launch_configs/parcae-small-140m.yaml parcae-zoh-small-140m 8

bash runs/run_eval.sh outputs/parcae-zoh-small-140m eval_configs/eval-val-loss.yaml 8
bash runs/run_eval.sh outputs/parcae-zoh-small-140m eval_configs/eval-core.yaml 8
bash runs/run_eval.sh outputs/parcae-zoh-small-140m eval_configs/eval-core-extended.yaml 8
```

For a matched comparison, run upstream Parcae and this fork with the same config, data stream, recurrence contract, optimizer recipe, and token budget.

## Reference Results

Matched 140M Parcae Euler full-matrix and Exact-ZOH full-matrix validation comparisons:

| Setting | Tokens | Recipe | Euler val | ZOH val | Delta val |
|:---|---:|:---|---:|---:|---:|
| Fixed no-SD probe | 0.2B | tuned fixed recurrence, no stochastic depth | 4.1022 | 4.0859 | -0.0163 |
| Fixed no-SD probe | 0.5B | tuned fixed recurrence, no stochastic depth | 3.6761 | 3.6710 | -0.0051 |
| Paper-style probe | 0.2B | stochastic recurrence contract | 4.2940 | 4.2750 | -0.0190 |
| Paper-style probe | 0.5B | stochastic recurrence contract | 3.6357 | 3.6233 | -0.0124 |
| Paper-style long run | 11.2B | stochastic recurrence contract | 2.9291 | 2.9140 | -0.0151 |

Downstream readout for the completed 11.2B paper-style pair:

| Input write | Validation loss | CORE | CORE Extended |
|:---|---:|---:|---:|
| Euler full-matrix | 2.9291 | 0.1353 +/- 0.0008 | 0.0876 +/- 0.0006 |
| Exact-ZOH full-matrix | 2.9140 | 0.1313 +/- 0.0025 | 0.0911 +/- 0.0010 |
| Delta ZOH - Euler | -0.0151 | -0.0040 | +0.0035 |

Machine-readable results are in [`results/exact_zoh_full_matrix_results.csv`](results/exact_zoh_full_matrix_results.csv).

## Links

- Upstream Parcae repo: <https://github.com/sandyresearch/parcae>
- Parcae paper: <https://arxiv.org/abs/2604.12946>
- Release note: <https://huskydoge.github.io/husky-blog/posts/recursive_models/improve-parcae/>

## Citation

```bibtex
@misc{prairie2026parcaescalinglawsstable,
  title={Parcae: Scaling Laws For Stable Looped Language Models},
  author={Hayden Prairie and Zachary Novack and Taylor Berg-Kirkpatrick and Daniel Y. Fu},
  year={2026},
  eprint={2604.12946},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2604.12946}
}

@article{huang2026exactinputwrites,
  title={Exact Input Writes Improve Stable Looped Language Models},
  author={Benhao Huang},
  journal={Husky's Log},
  year={2026},
  month={Apr},
  url={https://huskydoge.github.io/husky-blog/posts/recursive_models/improve-parcae/}
}
```
