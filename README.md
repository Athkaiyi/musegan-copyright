# MuseGAN Copyright Protection

Group 1's experiments study how bounded note perturbations in training MIDI affect MuseGAN generations, musical quality, and style classification.

## Code and results

| Path | Contents |
| --- | --- |
| [src](src) | MIDI perturbation, training data collection, MuseGAN training and inference, and MIDI quality metrics |
| [scripts](scripts) | Dataset preparation, experiment launchers, MusicBERT fine-tuning, and style scoring |
| [third_party/muzic/musicbert](third_party/muzic/musicbert) | Pinned MusicBERT source used for MASD genre classification |
| [style_classifier](style_classifier) | CNN used for the earlier style-classification pilot |
| [exp](exp) | Training and inference configurations for the dose, track correction, and protection experiments |
| [Step 2](step2_generation_eval) · [track correction](step2_trackfix_eval) · [dose pilot](step2_dose_pilot_eval) | Generation evaluation, result tables, and figures |
| [Step 3](step3_protected_eval) · [track correction](step3_trackfix_eval) | Protected-set similarity and quality evaluation |
| [results](results) | Style and protection experiment summaries |

## Setup

- For MuseGAN, use the [recorded Conda environment](musegan_env_backup.yaml) and [package versions](musegan_env_pip_freeze.txt). The [upstream requirements](requirements.txt) describe the original MuseGAN environment. [Upstream MuseGAN setup](https://github.com/salu133445/musegan)
- For MusicBERT, use the separate Python 3.8 environment in [setup_musicbert_env.sh](scripts/setup_musicbert_env.sh). The [MusicBERT instructions](third_party/muzic/musicbert/README.md) link to the genre mapping, pretrained models, and dataset sources.
- Put the Lakh MIDI archive and MASD genre mapping at `data/musicbert/lmd_full.tar.gz` and `data/musicbert/midi_genre_map.json`. Put the MusicBERT small pretrained checkpoint at `third_party/muzic/musicbert/checkpoints/checkpoint_last_musicbert_small.pt`.
- The SLURM launchers and several historical evaluation scripts use paths, partitions, and environment names from the original cluster. Set those to match your checkout and compute environment. The saved run configs also record the original training inputs.

## Experiment entry points

Run the following commands from the repository root with the MuseGAN environment active.

```sh
python src/poison_data.py batch --input_dir clean_midi --output_dir perturbed_midi --ratio 0.10 --seed 0
python src/evaluation.py --ref_dir reference_midi --gen_dir generated_midi --output_dir results/midi_quality
```

- [run_protect_experiment.sh](scripts/run_protect_experiment.sh) prepares MIDI, compares perturbation ratios of 0%, 5%, 10%, and 20%, trains MuseGAN, generates samples, and scores them. [train_protect.slurm](scripts/train_protect.slurm) is the associated SLURM entry point. Set `PROTECT_SEED` to choose the training seed.
- [run_musicbert_masd_job.sh](scripts/run_musicbert_masd_job.sh) fine-tunes and evaluates MusicBERT on five MASD folds. The style scoring scripts default to the last checkpoint from fold 2 in `results/musicbert_masd/`. [score_protect_generations.py](scripts/score_protect_generations.py)
- [Step 2 report](step2_generation_eval/STEP2_REPORT.md) describes the generation-quality results. [Step 3 report](step3_protected_eval/STEP3_REPORT.md) documents the protected-set evaluation. Use the saved configurations and regenerate the corresponding MIDI and checkpoints to rerun the full pipelines.

MuseGAN and MusicBERT retain their upstream attribution and license notices. [MuseGAN license](LICENSE) · [MusicBERT source and revision](third_party/muzic/UPSTREAM.txt) · [MusicBERT license](third_party/muzic/LICENSE)
