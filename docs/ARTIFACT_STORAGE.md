# Artifact Storage Policy

This repository tracks source code, analysis scripts, and lightweight metadata.
Large binary archives (for example `*.zip` checkpoints and run dumps) are not
kept in Git.

## What Stays in Git

- source code and configuration
- reproducibility notes and experiment commands
- small summary tables and figures used in documentation

## What Stays Out of Git

- model checkpoint zips
- full per-step training archives
- raw private data exports

## Where Large Artifacts Go

Use one of the following:

- GitHub Releases (for immutable milestone artifacts)
- cloud object storage (S3, R2, GCS, or lab-managed storage)

For every external artifact set, document:

- storage location or release tag
- commit SHA used to generate it
- command line used
- dataset/task and key hyperparameters
