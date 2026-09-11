# Contributing to AutoCaLC

Thanks for contributing to AutoCaLC.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Validation

Run a syntax pass before opening a pull request:

```bash
python -m py_compile meta_teacher_student_qtable.py baselines.py validation_actor.py create_validation_envs.py visualize_baselines.py
```

## Contribution Rules

- Keep pull requests focused to one objective.
- Include the exact command used for any reported benchmark or plot.
- Do not commit large binary artifacts (zip checkpoints, raw dumps) to Git.
- Update `docs/ARTIFACT_STORAGE.md` when artifact retention policy changes.
