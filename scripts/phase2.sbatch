#!/usr/bin/env bash
# SLURM job for the full Phase 2 run. Check partition / GPU names on your cluster with `sinfo`
# and adjust the lines below. Submit from the repo root:
#   sbatch scripts/phase2.sbatch                 # full run
#   sbatch --export=ALL,LIMIT=5 scripts/phase2.sbatch   # pilot
# If the job hits its time limit, submit it again: every stage resumes.
#SBATCH --job-name=promptcraft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/phase2-%j.out

set -euo pipefail
mkdir -p logs
# module load cuda/12.1          # if your cluster uses environment modules
# source ~/envs/promptcraft/bin/activate
export HF_HOME=${HF_HOME:-$HOME/scratch/hf}   # model downloads (~40 GB); keep them off the home quota
nvidia-smi
bash scripts/run_phase2.sh
