#!/bin/bash
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-07:00:00
#SBATCH --mem=32G
#SBATCH --output=out/%N-format_Structured3D_multinode-%j.out
#SBATCH --mail-user=christopher.indris@torontomu.ca
#SBATCH --mail-type=ALL

set -e
set -o pipefail

# Detect cluster based on terminal prompt or hostname
if [[ "$PS1" == *"rorqual"* ]] || [[ "$HOSTNAME" == *"rorqual"* ]] || [[ "$PS1" == *"rc"* ]] || [[ "$HOSTNAME" == *"rc"* ]]; then
    CLUSTER="RORQUAL"
elif [[ "$PS1" == *"tri"* ]] || [[ "$HOSTNAME" == *"tri"* ]]; then
    CLUSTER="TRILLIUM"
elif [[ "$PS1" == *"klogin"* ]] || [[ "$HOSTNAME" == *"klogin"* ]] || [[ "$PS1" == *"kn"* ]] || [[ "$HOSTNAME" == *"kn"* ]]; then
    CLUSTER="KILLARNEY"
elif [[ "$PS1" == *"narval"* ]] || [[ "$HOSTNAME" == *"narval"* ]] || [[ "$PS1" == *"nc"* ]] || [[ "$HOSTNAME" == *"nc"* ]]; then
    CLUSTER="NARVAL"
else
    echo "Warning: Could not detect cluster from PS1 or HOSTNAME. Defaulting to RORQUAL."
    CLUSTER="RORQUAL"
fi
echo "Detected cluster: $CLUSTER"

INPUT_TAR_GZ="/scratch/indrisch/Structured3D.tar.gz"

if [[ "$CLUSTER" == "NARVAL" ]]; then
	BASE_PATH="/project/def-wangcs/indrisch/Structured3D/scripts/"
else
	BASE_PATH="/scratch/indrisch/Structured3D/scripts/"
fi

srun \
	--ntasks="${SLURM_NNODES:-1}" \
	--ntasks-per-node=1 \
	--cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
	env SPAR7M_SKIP_FINAL_PACKAGING=0 \
	${BASE_PATH}/format_Structured3D_multinode.sh \
	--input-tar-gz "${INPUT_TAR_GZ}" \
	--strip-loose-files

FINAL_DATASET_DIR="/scratch/indrisch/Structured3D_data_combined_h5_multinode"
FINAL_DATASET_TAR_GZ="/scratch/indrisch/Structured3D_data_combined_h5_multinode.tar.gz"
if [[ -e "${FINAL_DATASET_TAR_GZ}" ]]; then
	echo "Error: Final tar archive already exists: ${FINAL_DATASET_TAR_GZ}" >&2
	echo "Remove or rename it before rerunning to avoid overwriting a completed run." >&2
fi

echo "file count in FINAL_DATASET_DIR: $(find "${FINAL_DATASET_DIR}" -type f | wc -l)"
echo "disk usage of FINAL_DATASET_DIR: $(du -sh "${FINAL_DATASET_DIR}")"
