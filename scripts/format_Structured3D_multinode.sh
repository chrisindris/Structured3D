#!/bin/bash

set -e
set -o pipefail

# ---===--- 1. Set up the Python environment ---===---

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

NODE_COUNT="${SLURM_NNODES:-1}"
NODE_INDEX="${SLURM_PROCID:-0}"
INPUT_TAR_GZ=""
FINAL_DATASET_DIR="/scratch/indrisch/Structured3D_data_combined_h5_multinode"
STRIP_LOOSE_FILES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-tar-gz)
            INPUT_TAR_GZ="$2"
            shift 2
            ;;
        --final-dataset-dir)
            FINAL_DATASET_DIR="$2"
            shift 2
            ;;
        --strip-loose-files)
            STRIP_LOOSE_FILES=1
            shift
            ;;
        *)
            echo "Error: Unknown argument '$1'"
            exit 1
            ;;
    esac
done

if [[ -z "$INPUT_TAR_GZ" ]]; then
    echo "Error: --input-tar-gz is required."
    exit 1
fi

if [[ "$PWD" == *Structured3D* ]]; then
    PROJECT_DIR="${PWD%%Structured3D*}/Structured3D"
else
    echo "Error: Could not find 'Structured3D' in the current path."
    exit 1
fi
SYSCONFIG_DIR_PATH="$PROJECT_DIR/scripts"
export PYTHONPATH="$PYTHONPATH:$SYSCONFIG_DIR_PATH"

# Load modules
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5
module load python/3.12 cuda/12.6 opencv/4.12.0
module load arrow

if [[ "$CLUSTER" == "TRILLIUM" ]]; then
    export VENV_SPAR7M="/home/indrisch/venv_spar7m/"
    source ${VENV_SPAR7M}/bin/activate
else
    if [[ -z "$SLURM_TMPDIR" ]]; then
        export VENV_SPAR7M="/scratch/indrisch/venv_spar7m/" 
        source ${VENV_SPAR7M}/bin/activate
    else
        export VENV_SPAR7M="${SLURM_TMPDIR}/venv_spar7m/" 
        virtualenv --no-download ${VENV_SPAR7M}
        source ${VENV_SPAR7M}/bin/activate
        pip install --no-index --upgrade pip setuptools wheel
        pip install --no-index numpy torch pyarrow h5py opencv-python huggingface_hub tqdm
    fi
fi
echo "Venv path: ${VENV_SPAR7M}"

# ---===--- 2. Extract and assign ZIP files ---===---

if [[ -z "$SLURM_TMPDIR" ]]; then
    export WORKDIR="/scratch/indrisch/Structured3D_workdir/node_${NODE_INDEX}/"
    export COMBINED_DATASET_DIR="/scratch/indrisch/Structured3D_data_combined_h5_multinode_temp/"
else
    export WORKDIR="${SLURM_TMPDIR}/Structured3D_workdir/node_${NODE_INDEX}/"
    export COMBINED_DATASET_DIR="${SLURM_TMPDIR}/Structured3D_data_combined_h5_multinode_temp/"
fi
mkdir -p "${WORKDIR}"
mkdir -p "${COMBINED_DATASET_DIR}"
echo "WORKDIR: ${WORKDIR}"

# Do not copy the large tarball to SLURM_TMPDIR. Read directly from the source.
TAR_GZ_LOCAL="${INPUT_TAR_GZ}"

echo "Listing contents of ${TAR_GZ_LOCAL} to find zip/7z files..."
# Find all zip/7z files directly from the tarball; however, if we have a file available that simply lists them, use that.
if [[ -f "/project/def-wangcs/indrisch/Structured3D/secrets/Structured3D_tar_gz_contents.txt" ]]; then
    ZIP_FILES=($(tail -n +2 "/project/def-wangcs/indrisch/Structured3D/secrets/Structured3D_tar_gz_contents.txt" | sort))
else 
    ZIP_FILES=($(tar -tf "${TAR_GZ_LOCAL}" | grep -iE '\.(zip|7z)$' | sort))
fi

# Assign to current node
ASSIGNED_ZIPS=()
for i in "${!ZIP_FILES[@]}"; do
    if (( i % NODE_COUNT == NODE_INDEX )); then
        ASSIGNED_ZIPS+=("${ZIP_FILES[$i]}")
    fi
done

echo "Node $NODE_INDEX assigned ${#ASSIGNED_ZIPS[@]} zip files out of ${#ZIP_FILES[@]} total."

echo "Extracting assigned files from ${TAR_GZ_LOCAL} to ${WORKDIR}/zips"
mkdir -p "${WORKDIR}/zips"
if [ ${#ASSIGNED_ZIPS[@]} -gt 0 ]; then
    tar -xf "${TAR_GZ_LOCAL}" -C "${WORKDIR}/zips" "${ASSIGNED_ZIPS[@]}"
fi

EXTRACT_ROOT="${WORKDIR}/extracted"
mkdir -p "${EXTRACT_ROOT}"

# Find all zip/7z files that were just extracted
shopt -s nullglob
EXTRACTED_ZIPS=($(find "${WORKDIR}/zips" -type f \( -name "*.zip" -o -name "*.7z" \) | sort))

# Extract assigned zip/7z files.
# Some Structured3D archives contain corrupt members (CRC Failed / Headers Error /
# Data Error). Continue extraction, delete any partial corrupt outputs, and do not
# fail the job so remaining good files can still be packed.
if [[ ! -f ~/7zz ]]; then
    echo "Error: ~/7zz not found. Please install 7-zip."
    exit 1
fi

TOTAL_CORRUPT_ENTRIES=0
for zf in "${EXTRACTED_ZIPS[@]}"; do
    echo "Extracting $zf..."
    EXTRACT_LOG="$(mktemp)"
    set +e
    ~/7zz x "$zf" -o"${EXTRACT_ROOT}" -y >"${EXTRACT_LOG}" 2>&1
    EXTRACT_RC=$?
    set -e

    # Collect corrupt member paths reported by 7zz and remove partial extracts.
    CORRUPT_COUNT=0
    while IFS= read -r err_line; do
        # Formats: "ERROR: CRC Failed : path", "ERROR: Headers Error : path", "ERROR: Data Error : path"
        corrupt_rel="${err_line#* : }"
        if [[ -z "${corrupt_rel}" || "${corrupt_rel}" == "${err_line}" ]]; then
            continue
        fi
        # Only remove files (not directories) so valid siblings under a failed tree stay.
        for candidate in \
            "${EXTRACT_ROOT}/${corrupt_rel}" \
            "${EXTRACT_ROOT}/$(basename "${corrupt_rel}")"; do
            if [[ -f "${candidate}" ]]; then
                rm -f "${candidate}"
            fi
        done
        CORRUPT_COUNT=$((CORRUPT_COUNT + 1))
    done < <(grep -E 'ERROR: (CRC Failed|Headers Error|Data Error)' "${EXTRACT_LOG}" || true)

    if [[ "${CORRUPT_COUNT}" -gt 0 ]]; then
        TOTAL_CORRUPT_ENTRIES=$((TOTAL_CORRUPT_ENTRIES + CORRUPT_COUNT))
        echo "Warning: skipped ${CORRUPT_COUNT} corrupt archive member(s) from $(basename "${zf}") (7zz exit ${EXTRACT_RC})."
    elif [[ "${EXTRACT_RC}" -ne 0 ]]; then
        # Unexpected non-corruption failure: surface the log but keep going.
        echo "Warning: 7zz returned exit code ${EXTRACT_RC} for $(basename "${zf}"); continuing."
        # Show a short snippet so the issue is still diagnosable.
        tail -n 20 "${EXTRACT_LOG}" || true
    fi

    rm -f "${EXTRACT_LOG}"
    rm -f "$zf"
done

if [[ "${TOTAL_CORRUPT_ENTRIES}" -gt 0 ]]; then
    echo "Extraction complete with ${TOTAL_CORRUPT_ENTRIES} corrupt member(s) excluded."
else
    echo "Extraction complete."
fi

# ---===--- 3. Run Python formatter ---===---

python format_Structured3D_multinode.py \
    --combined-dataset "${COMBINED_DATASET_DIR}" \
    --extract-root "${EXTRACT_ROOT}"

# ---===--- 4. Strip loose files (optional) ---===---

if [[ "${STRIP_LOOSE_FILES}" == "1" ]]; then
    echo "Node ${NODE_INDEX}: stripping loose *.png, *.jpg, *.txt from ${COMBINED_DATASET_DIR}"
    STRIP_COUNT=$(find "${COMBINED_DATASET_DIR}" -type f \( -name '*.png' -o -name '*.jpg' -o -name '*.txt' \) | wc -l)
    find "${COMBINED_DATASET_DIR}" -type f \( -name '*.png' -o -name '*.jpg' -o -name '*.txt' \) -delete
    echo "Node ${NODE_INDEX}: removed ${STRIP_COUNT} loose file(s)."
fi

# ---===--- 5. Rsync to final destination ---===---

if [[ "${SPAR7M_SKIP_FINAL_PACKAGING:-0}" == "1" ]]; then
    echo "Skipping final packaging in worker step."
else
    echo "Node ${NODE_INDEX}: rsyncing ${COMBINED_DATASET_DIR} to permanent storage ${FINAL_DATASET_DIR}"
    mkdir -p "${FINAL_DATASET_DIR}"
    rsync -auzh --no-p --no-g "${COMBINED_DATASET_DIR%/}/" "${FINAL_DATASET_DIR}/"
    echo "Node ${NODE_INDEX}: rsync complete."
fi
