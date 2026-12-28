# AutoCaLC: A Causally-Aligned Framework for Automated Curriculum Design

Kausar Patherya, Batuhan Altundas, Matthew Gombolay. Georgia Institute of Technology.

AutoCaLC is a meta-learning framework that designs curricula for robotic
manipulation in the [CausalWorld](https://github.com/rr-learning/CausalWorld)
simulator. A tabular Q-learning teacher picks which environment intervention
(goal, physics, visual or initial-state change) a PPO student trains on next.
The teacher's reward is the change in the student's validation performance
(learning progress), so it learns which intervention sequences help the
student generalize to out-of-distribution settings.

<p align="center">
  <img src="images/meta-structure.png" alt="AutoCaLC meta-learning architecture" width="700"/>
</p>

## Method

Each meta-episode:

1. The teacher selects an intervention from its Q-table with an Upper
   Confidence Bound (UCB) exploration bonus. The state is the last
   intervention used.
2. The student (PPO, initialized from a pretrained model) trains on that
   intervention for K timesteps.
3. The student is evaluated on fixed validation environments (`envs/<task>/`).
4. The meta-reward is the change in validation reward.
5. The Q-table is updated with the Bellman equation.

Unlike the greedy and causal-mismatch baselines, the teacher does not
re-evaluate every intervention each meta-episode; it keeps past outcomes in
its Q-values.

<p align="center">
  <img src="images/qtable_evolution.gif" alt="Q-table evolution over 50 meta-episodes" width="600"/>
</p>

The animation shows the Q-table over 50 meta-episodes. Each cell is the
expected learning progress for a transition between two interventions.

Baselines in `baselines.py`:

- Intervention curricula: greedy (highest immediate test reward), causal
  mismatch (ensemble model disagreement), random, none (no interventions).
- Intrinsic motivation: RND, count-based, learning progress motivation
  (LPM), information gain.

Tasks: pushing, reaching, picking, pick_and_place, stacking2. Each is
evaluated on CausalWorld's 12 out-of-distribution protocols.

## Install

Verified on Linux with Python 3.8 (CPU). The saved models record Python
3.7.16, which is no longer distributed by most tools; 3.8 works for the
AutoCaLC script (see "Known issues" for the baselines).

```bash
python3.8 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `numpy==1.21.6`. causal-world 1.2 uses `np.bool`,
which numpy 1.24 removed.

The original conda environment (Python 3.7.4) is exported in
`archive/clean_env.yml` (`conda env create -f archive/clean_env.yml`). It was
not tested here.

### Pretrained student models

Every entry point loads a pretrained PPO student from
`models/ppo_<task>_sb3/final_model.zip`. These zips were removed from the
working tree (see [docs/ARTIFACT_STORAGE.md](docs/ARTIFACT_STORAGE.md)) and
are not yet published elsewhere. Until they are, restore them from git
history (requires a full clone, not `--depth 1`):

```bash
for t in pushing reaching picking pick_and_place stacking2; do
  git show 423f392^:models/ppo_${t}_sb3/final_model.zip > models/ppo_${t}_sb3/final_model.zip
done
```

`*.zip` is in `.gitignore`, so the restored files are not re-committed.

## Minimal run

AutoCaLC on the pushing task, two meta-episodes of 1000 student steps, two
validation episodes per environment, no wandb:

```bash
WANDB_MODE=disabled python meta_teacher_student_qtable.py --task pushing \
    --meta_episodes 2 --student_train_steps 1000 --validation_episodes 2 \
    --log_dir logs/smoke
```

On a 4-core CPU the initial validation took about 5 minutes and the first
meta-episode about 20 minutes; the run was stopped during the second
meta-episode. Expect log lines such as
`[VALIDATION] Overall: reward=..., success=...` and `Meta-reward: ...`, and
`validation_log.csv`, `training_log.csv` and `qtable_snapshots/` in the log
directory.

## Reproducing results

Full AutoCaLC run (50 meta-episodes, as in the paper figures):

```bash
python meta_teacher_student_qtable.py --task pushing --meta_episodes 50 \
    --student_train_steps 50000 --alpha 0.1 --beta 1.0 --gamma 0.9 --eval --use_wandb
```

Baselines, for example:

```bash
python baselines.py --train --eval --curriculum_mode none --task pushing \
    --meta_episodes 50 --timesteps 50000
python baselines.py --train --eval --curriculum_mode greedy --task pushing \
    --meta_episodes 50 --timesteps 50000 --replacement
python baselines.py --train --eval --curriculum_mode rnd --task pushing \
    --meta_episodes 50 --timesteps 50000 --rnd_beta 0.01
```

The header of `baselines.py` lists the commands for every baseline and task.
Other tools:

- `python meta_teacher_student_qtable.py --heatmap --log_dir <log_dir>`
  renders the Q-table animation from a finished run.
- `python visualize_baselines.py --log_dir <dir> --output_dir <dir>` makes
  the comparison plots in `paper_visualizations/`.
- `python create_validation_envs.py` regenerates `envs/<task>/val_env_*.pkl`.
  It takes no arguments and overwrites the committed files.

Seeds: `--student_seed` (default 42) and `--teacher_seed` (default 123).
`--use_wandb` needs a Weights & Biases account. A CUDA GPU is used when
available (in `baselines.py`, `--device_id` picks it, default 6); CPU works
but is slow.

Not verified: full-length runs, `--eval`, any `baselines.py` training run
(see below), the plotting scripts on real logs, and the numbers in
`paper_visualizations/`.

### Known issues

- `baselines.py` loads the pretrained model with `PPO.load(path)` and no
  overrides. On Python 3.8 the saved learning-rate and clip-range schedules
  (pickled under Python 3.7) cannot be deserialized and loading fails with
  an `AssertionError` in `get_schedule_fn`. It needs Python 3.7 or
  `custom_objects` for those two entries.
- If a validation environment fails to load, the error is logged and the
  validation reward becomes `nan` instead of stopping the run.

## Repository layout

```
meta_teacher_student_qtable.py   AutoCaLC with the tabular Q-learning teacher
baselines.py                     baseline curricula and intrinsic-motivation methods
validation_actor.py              intervention actor for validation environments
create_validation_envs.py        builds envs/<task>/val_env_*.pkl
visualize_baselines.py           plots and summary tables
envs/                            saved validation environments per task
models/                          training logs of the pretrained PPO students
paper_visualizations/            figures and summary table
images/                          README figures
src/                             log loading and plotting helpers
docs/                            artifact storage policy, running notes
archive/                         earlier experiments
```

`src/CausalWorld` and `sp25` are recorded as git submodules without a
`.gitmodules` file, so they are empty in a fresh clone. The code uses the
`causal-world` package from PyPI and does not need them.

## Citation

```bibtex
@misc{patherya2025autocalc,
  title={AutoCaLC: Automated Curriculum Learning via Causal Alignment},
  author={Patherya, Kausar and Altundas, Batuhan and Gombolay, Matthew},
  year={2025},
  institution={Georgia Institute of Technology}
}
```

Software metadata: [CITATION.cff](CITATION.cff). Contribution notes:
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

Built on the CausalWorld simulator. Developed in the CORE Robotics Lab at
Georgia Tech under Dr. Matthew Gombolay.
