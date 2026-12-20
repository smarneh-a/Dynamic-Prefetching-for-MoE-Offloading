#!/bin/bash
# Read-only survey: GPU model, PCIe link, node layout, and queue limits.
# Installs nothing and needs no Python environment. Output: logs/clusterinfo-<jobid>.out
#
# Submit from the repository root:
#   mkdir -p logs
#   sbatch scripts/cluster_info.slurm

#SBATCH --job-name=cosc738-info
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/clusterinfo-%j.out
#SBATCH --error=logs/clusterinfo-%j.err

set -uo pipefail   # no -e: every section should run and report

section() { echo; echo "===== $1 ====="; }

section "job"
echo "node: $(hostname)  job: ${SLURM_JOB_ID}  user: ${USER}"

section "partitions: name, time limit, nodes, CPUs, memory (MB), GRES, state"
sinfo -o "%P %l %D %c %m %G %t" 2>&1

section "GPU partition: node types and GPU GRES per node"
sinfo -p gpu -N -o "%N %c %m %G %f %t" 2>&1 | sort -u

section "GPU partition: limits (MaxTime, MaxNodes, QOS, defaults)"
scontrol show partition gpu 2>&1

section "devel partition: limits (is it CPU-only?)"
scontrol show partition devel 2>&1

section "this node"
scontrol show node "$(hostname -s)" 2>&1

section "account and user limits"
sacctmgr -n -P show assoc user="${USER}" \
    format=Account,Partition,QOS,GrpTRES,MaxTRES,MaxJobs,MaxSubmit,MaxWall 2>&1
sacctmgr -n -P show qos \
    format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU,Priority 2>&1

section "GPU model, memory, driver"
nvidia-smi -L 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv 2>&1

section "PCIe link (max and current gen/width)"
nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv 2>&1

section "GPU-CPU topology and NUMA affinity"
nvidia-smi topo -m 2>&1

section "CPU and host memory"
lscpu | grep -E "Model name|Socket|Core|Thread|NUMA" 2>&1
free -g 2>&1

section "available modules (cuda, python)"
module avail cuda python 2>&1 | tail -n 20

echo; echo "cluster info finished"
