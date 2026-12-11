#!/usr/bin/env bash
# Gate 4 Clean-Room Spot GCE Provisioning & Lifecycle Orchestrator (Blackwell RTX PRO 6000 + Local NVMe RAID-0).
#
# Usage:
#   ./deploy/spot.sh stage [--dry-run] [--zone us-central1-b]
#   ./deploy/spot.sh train <target> [--dry-run] [--zone us-central1-b] [--steps N] [--batch-size B]
#   ./deploy/spot.sh status [--dry-run]
#   ./deploy/spot.sh stop <vm-name> [--dry-run] [--zone us-central1-b]
#
# Targets:
#   1x Blackwell RTX PRO 6000 (g4-standard-48):   speaker, beat, skey, dereverb, debleed
#   2x Blackwell RTX PRO 6000 (g4-standard-96):   drum_kit, muscriptor
#   4x Blackwell RTX PRO 6000 (g4-standard-192):  6stem, livesynth
#   CPU Spot Staging (n2d-standard-32):           stage
#
# Safety guarantees:
#   - Strictly scoped to GCP project gen-lang-client-0035632562 and bucket rawchunks-acestep-us-central1
#   - Uses --no-address (complies with org policy constraints/compute.vmExternalIpAccess)
#   - Every VM is tagged managed-by=rawchunks-spot-retrain; `stop` refuses any VM lacking that label
#   - NEVER touches Cloud Run Jobs (hsvc-pretrain-g74kl), Cloud Run services (acestep), or GKE cluster nodes
set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-gen-lang-client-0035632562}"
REGION="${GCP_REGION:-us-central1}"
DEFAULT_ZONES=("us-central1-f" "us-central1-b" "us-central1-c")
BUCKET="${ACESTEP_GCS_BUCKET:-rawchunks-acestep-us-central1}"
IMAGE="${RETRAIN_IMAGE:-us-central1-docker.pkg.dev/${PROJECT_ID}/rawchunks/clean-retrain:latest}"
MANAGED_LABEL_KEY="managed-by"
MANAGED_LABEL_VAL="rawchunks-spot-retrain"

GPU_IMAGE_PROJECT="deeplearning-platform-release"
GPU_IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
CPU_IMAGE_PROJECT="ubuntu-os-cloud"
CPU_IMAGE_FAMILY="ubuntu-2404-lts-amd64"

DRY_RUN=0
ZONE_OVERRIDE=""
STEPS_OVERRIDE=""
BATCH_OVERRIDE=""
CMD=""
POSITIONAL=()

usage() {
  cat <<'EOF'
Usage:
  spot.sh stage [--dry-run] [--zone <zone>]
  spot.sh inject-mdc <vm-name> [--dry-run] [--zone <zone>]
  spot.sh train <target> [--dry-run] [--zone <zone>] [--steps <N>] [--batch-size <B>]
  spot.sh status [--dry-run]
  spot.sh stop <vm-name> [--dry-run] [--zone <zone>]

Targets:
  6stem | drum_kit | dereverb | debleed | speaker | beat | skey | muscriptor | livesynth
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --zone)
      ZONE_OVERRIDE="${2:?--zone requires a value}"
      shift 2
      ;;
    --steps)
      STEPS_OVERRIDE="${2:?--steps requires a value}"
      shift 2
      ;;
    --batch-size)
      BATCH_OVERRIDE="${2:?--batch-size requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${CMD}" ]]; then
        CMD="$1"
      else
        POSITIONAL+=("$1")
      fi
      shift
      ;;
  esac
done

case "${CMD}" in
  stage|inject-mdc|train|status|stop)
    ;;
  *)
    echo "ERROR: Missing or unknown command '${CMD}'" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ "${PROJECT_ID}" != "gen-lang-client-0035632562" ]]; then
  echo "ERROR: Refusing to operate outside approved GCP project gen-lang-client-0035632562 (got ${PROJECT_ID})" >&2
  exit 2
fi

resolve_target_spec() {
  local target="$1"
  NEEDS_NSYNTH=0
  NEEDS_SPDMX=0
  case "${target}" in
    speaker)
      MACHINE_TYPE="g4-standard-48"
      NPROC=1
      DATA_DISK_GB=500
      DATA_IOPS=12000
      DATA_MBPS=1200
      TRAIN_ENTRY="/app/speaker.py"
      TRAIN_FLAGS=""
      GCS_DATA_SUBDIR="cleanroom/speaker/prepared"
      EXTRA_GCS_SYNC="hsvc-clean/prepared"
      ;;
    beat)
      MACHINE_TYPE="g4-standard-48"
      NPROC=1
      DATA_DISK_GB=1000
      DATA_IOPS=12000
      DATA_MBPS=1200
      TRAIN_ENTRY="/app/beat.py"
      TRAIN_FLAGS=""
      GCS_DATA_SUBDIR="cleanroom/beat-this-live/prepared"
      EXTRA_GCS_SYNC=""
      NEEDS_SPDMX=1
      ;;
    skey)
      MACHINE_TYPE="g4-standard-48"
      NPROC=1
      DATA_DISK_GB=1000
      DATA_IOPS=12000
      DATA_MBPS=1200
      TRAIN_ENTRY="/app/skey.py"
      TRAIN_FLAGS=""
      GCS_DATA_SUBDIR="cleanroom/skey/prepared"
      EXTRA_GCS_SYNC=""
      NEEDS_SPDMX=1
      ;;
    dereverb)
      MACHINE_TYPE="g4-standard-48"
      NPROC=1
      DATA_DISK_GB=500
      DATA_IOPS=12000
      DATA_MBPS=1200
      TRAIN_ENTRY="/app/msst.py"
      TRAIN_FLAGS="--mode dereverb"
      GCS_DATA_SUBDIR="cleanroom/msst/dereverb/prepared"
      EXTRA_GCS_SYNC="hsvc-clean/prepared"
      ;;
    debleed)
      MACHINE_TYPE="g4-standard-48"
      NPROC=1
      DATA_DISK_GB=500
      DATA_IOPS=12000
      DATA_MBPS=1200
      TRAIN_ENTRY="/app/msst.py"
      TRAIN_FLAGS="--mode debleed"
      GCS_DATA_SUBDIR="cleanroom/msst/debleed/prepared"
      EXTRA_GCS_SYNC="hsvc-clean/prepared"
      ;;
    drum_kit)
      MACHINE_TYPE="g4-standard-96"
      NPROC=2
      DATA_DISK_GB=1500
      DATA_IOPS=14000
      DATA_MBPS=1400
      TRAIN_ENTRY="/app/msst.py"
      TRAIN_FLAGS="--mode drum_kit"
      GCS_DATA_SUBDIR="cleanroom/msst/drum_kit/prepared"
      EXTRA_GCS_SYNC=""
      NEEDS_SPDMX=1
      ;;
    muscriptor)
      MACHINE_TYPE="g4-standard-96"
      NPROC=2
      DATA_DISK_GB=1500
      DATA_IOPS=14000
      DATA_MBPS=1400
      TRAIN_ENTRY="/app/muscriptor.py"
      TRAIN_FLAGS=""
      GCS_DATA_SUBDIR="cleanroom/muscriptor/prepared"
      EXTRA_GCS_SYNC=""
      NEEDS_NSYNTH=1
      NEEDS_SPDMX=1
      ;;
    6stem)
      MACHINE_TYPE="g4-standard-192"
      NPROC=4
      DATA_DISK_GB=2500
      DATA_IOPS=16000
      DATA_MBPS=1600
      TRAIN_ENTRY="/app/msst.py"
      TRAIN_FLAGS="--mode 6stem"
      GCS_DATA_SUBDIR="cleanroom/msst/6stem/prepared"
      EXTRA_GCS_SYNC="hsvc-clean/prepared"
      NEEDS_SPDMX=1
      ;;
    livesynth)
      MACHINE_TYPE="g4-standard-192"
      NPROC=4
      DATA_DISK_GB=2500
      DATA_IOPS=16000
      DATA_MBPS=1600
      TRAIN_ENTRY="/app/livesynth.py"
      TRAIN_FLAGS=""
      GCS_DATA_SUBDIR="cleanroom/livesynth/prepared"
      EXTRA_GCS_SYNC=""
      NEEDS_NSYNTH=1
      NEEDS_SPDMX=1
      ;;
    *)
      echo "ERROR: Unsupported clean-room target '${target}'" >&2
      exit 2
      ;;
  esac
}

build_nvme_mount_snippet() {
  cat <<'EOF'
set -euo pipefail
mkdir -p /mnt/nvme
NVME_DEVS=($(ls /dev/disk/by-id/google-local-nvme-ssd-* 2>/dev/null || true))
if [[ ${#NVME_DEVS[@]} -gt 1 ]]; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends mdadm >/dev/null 2>&1 || true
  if [[ ! -b /dev/md0 ]]; then
    mdadm --create /dev/md0 --level=0 --raid-devices="${#NVME_DEVS[@]}" "${NVME_DEVS[@]}"
  fi
  mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/md0
  mount -o discard,defaults,noatime /dev/md0 /mnt/nvme
elif [[ ${#NVME_DEVS[@]} -eq 1 ]]; then
  mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "${NVME_DEVS[0]}"
  mount -o discard,defaults,noatime "${NVME_DEVS[0]}" /mnt/nvme
elif [[ -b /dev/disk/by-id/google-nvme-data ]]; then
  if ! blkid /dev/disk/by-id/google-nvme-data >/dev/null 2>&1; then
    mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/disk/by-id/google-nvme-data
  fi
  mountpoint -q /mnt/nvme || mount -o discard,defaults,noatime /dev/disk/by-id/google-nvme-data /mnt/nvme
fi
chmod 0750 /mnt/nvme
mkdir -p /mnt/nvme/data /mnt/nvme/work
EOF
}

build_stage_startup_script() {
  local expect_mdc="${1:-0}"
  cat <<EOF
#!/usr/bin/env bash
$(build_nvme_mount_snippet)

# Root-only tmpfs secret hygiene: NEVER read MDC_API_KEY from GCE metadata; always wipe /run/mdc.env & halt Spot VM on exit
MDC_ENV_FILE="/run/mdc.env"
cleanup_mdc_env() {
  local rc=\$?
  if [[ -f "\${MDC_ENV_FILE}" ]]; then
    shred -u "\${MDC_ENV_FILE}" 2>/dev/null || rm -f "\${MDC_ENV_FILE}"
  fi
  echo "[spot-stage] Startup script exiting with code \${rc}; self-deleting / halting Spot VM"
  local inst_name inst_zone
  inst_name="\$(curl -s -f -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name 2>/dev/null || true)"
  inst_zone="\$(curl -s -f -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone 2>/dev/null || true)"
  inst_zone="\${inst_zone##*/}"
  if [[ -n "\${inst_name}" && -n "\${inst_zone}" ]]; then
    gcloud compute instances delete "\${inst_name}" --project="${PROJECT_ID}" --zone="\${inst_zone}" --quiet || true
  fi
  shutdown -h now || poweroff -f || true
}
trap cleanup_mdc_env EXIT INT TERM

if ! command -v docker >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends docker.io >/dev/null
  systemctl enable --now docker
fi

gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://us-central1-docker.pkg.dev
docker pull "${IMAGE}"

# Sync ONLY provenance.json + manifest.json from staged hsvc-clean (2 files, ~166 MB -> <3s; zero features/ copy)
mkdir -p /mnt/nvme/data/hsvc-clean/prepared /mnt/nvme/data/cleanroom/datasets/downloads
gcloud storage cp \
  "gs://${BUCKET}/hsvc-clean/prepared/provenance.json" \
  "gs://${BUCKET}/hsvc-clean/prepared/manifest.json" \
  /mnt/nvme/data/hsvc-clean/prepared/

# Reuse any already-staged NSynth / SPDMX archives in GCS downloads/ before hitting upstream mirrors
for cached_arch in \
  nsynth-train.jsonwav.tar.gz \
  nsynth-valid.jsonwav.tar.gz \
  nsynth-test.jsonwav.tar.gz \
  spdmx-part-1-of-2-c4acfe71.tar.gz \
  spdmx-part-2-of-2-af6dfe60.tar.gz; do
  gcloud storage cp \
    "gs://${BUCKET}/cleanroom/datasets/downloads/\${cached_arch}" \
    "/mnt/nvme/data/cleanroom/datasets/downloads/\${cached_arch}" 2>/dev/null || true
done

if [[ "${expect_mdc}" == "1" ]]; then
  echo "[spot-stage] Waiting for root-only tmpfs \${MDC_ENV_FILE} injection via IAP SSH..."
  for _wait_i in \$(seq 1 150); do
    if [[ -s "\${MDC_ENV_FILE}" ]]; then
      break
    fi
    sleep 2
  done
  if [[ ! -s "\${MDC_ENV_FILE}" ]]; then
    echo "ERROR: Timed out waiting for root-only tmpfs \${MDC_ENV_FILE}" >&2
    exit 1
  fi
fi

DOCKER_SECRET_ARGS=()
if [[ -f "\${MDC_ENV_FILE}" ]]; then
  chown root:root "\${MDC_ENV_FILE}"
  chmod 0600 "\${MDC_ENV_FILE}"
  DOCKER_SECRET_ARGS+=(--env-file "\${MDC_ENV_FILE}")
fi

docker run --rm --name clean-retrain-stage \
  -v /mnt/nvme:/mnt/nvme \
  -e ACESTEP_GCS_BUCKET="${BUCKET}" \
  -e ACESTEP_GCS_TRANSPORT="https" \
  -e RETRAIN_CLEAN_ROOM_ENFORCED="true" \
  "\${DOCKER_SECRET_ARGS[@]}" \
  "${IMAGE}" \
  /app/stage.py --stage-root /mnt/nvme/data/cleanroom/datasets --hsvc-prepared /mnt/nvme/data/hsvc-clean/prepared --bucket "${BUCKET}" --upload
EOF
}

build_train_startup_script() {
  local target="$1"
  local container_cmd=""
  local extra_cli=""
  if [[ -n "${STEPS_OVERRIDE}" ]]; then
    extra_cli+=" --steps ${STEPS_OVERRIDE}"
  fi
  if [[ -n "${BATCH_OVERRIDE}" ]]; then
    extra_cli+=" --batch-size ${BATCH_OVERRIDE}"
  fi

  local entry_with_flags="${TRAIN_ENTRY}"
  if [[ -n "${TRAIN_FLAGS}" ]]; then
    entry_with_flags="${TRAIN_ENTRY} ${TRAIN_FLAGS}"
  fi

  if [[ "${NPROC}" -gt 1 ]]; then
    container_cmd="torchrun --standalone --nproc_per_node=${NPROC} ${entry_with_flags} --work-dir /mnt/nvme/work --gcs-mount /mnt/nvme/data --max-wall-sec 0${extra_cli}"
  else
    container_cmd="python3 ${entry_with_flags} --work-dir /mnt/nvme/work --gcs-mount /mnt/nvme/data --max-wall-sec 0${extra_cli}"
  fi

  cat <<EOF
#!/usr/bin/env bash
$(build_nvme_mount_snippet)

WATCHDOG_PID=""
cleanup_and_halt() {
  local rc=\$?
  if [[ -n "\${WATCHDOG_PID}" ]]; then
    kill "\${WATCHDOG_PID}" 2>/dev/null || true
  fi
  echo "[spot-train:${target}] Exiting with code \${rc}; self-deleting / halting Spot VM to prevent idle GPU burn"
  local inst_name inst_zone
  inst_name="\$(curl -s -f -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name 2>/dev/null || true)"
  inst_zone="\$(curl -s -f -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone 2>/dev/null || true)"
  inst_zone="\${inst_zone##*/}"
  if [[ -n "\${inst_name}" && -n "\${inst_zone}" ]]; then
    gcloud compute instances delete "\${inst_name}" --project="${PROJECT_ID}" --zone="\${inst_zone}" --quiet || true
  fi
  shutdown -h now || poweroff -f || true
}
trap cleanup_and_halt EXIT

if ! command -v docker >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends docker.io >/dev/null
fi
if command -v nvidia-ctk >/dev/null 2>&1; then
  nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1 || true
fi
systemctl enable --now docker
systemctl restart docker

gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://us-central1-docker.pkg.dev
docker pull "${IMAGE}"

# Sync target prepared manifest + cleanroom extracted RIRs/GuitarSet onto Local NVMe RAID-0 (https transport)
export CLOUDSDK_STORAGE_THREAD_COUNT=32
mkdir -p "/mnt/nvme/data/${GCS_DATA_SUBDIR}" "/mnt/nvme/data/cleanroom/datasets/extracted" "/mnt/nvme/data/cleanroom/datasets/downloads"
gcloud storage cp -r "gs://${BUCKET}/${GCS_DATA_SUBDIR}/*" "/mnt/nvme/data/${GCS_DATA_SUBDIR}/" || true
for clean_sub in parirset guitarset; do
  gcloud storage cp -r "gs://${BUCKET}/cleanroom/datasets/extracted/\${clean_sub}" "/mnt/nvme/data/cleanroom/datasets/extracted/" 2>/dev/null || true
done
if gcloud storage cp "gs://${BUCKET}/cleanroom/datasets/downloads/rirs_noises.zip" "/mnt/nvme/data/cleanroom/datasets/downloads/rirs_noises.zip" 2>/dev/null; then
  mkdir -p "/mnt/nvme/data/cleanroom/datasets/extracted/openslr28"
  python3 -c '
import pathlib, shutil, zipfile
dest = pathlib.Path("/mnt/nvme/data/cleanroom/datasets/extracted/openslr28").resolve()
with zipfile.ZipFile("/mnt/nvme/data/cleanroom/datasets/downloads/rirs_noises.zip") as zf:
    for i in zf.infolist():
        rel = i.filename.replace("\\\\", "/")
        if rel.startswith("/") or ".." in pathlib.Path(rel).parts or ((i.external_attr >> 16) & 0o170000) == 0o120000:
            raise RuntimeError(f"Unsafe zip path: {i.filename}")
        out = (dest / rel).resolve()
        if not out.is_relative_to(dest):
            raise RuntimeError(f"Zip-Slip path escape: {i.filename}")
        if i.is_dir():
            out.mkdir(parents=True, exist_ok=True)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(i) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
'
  rm -f "/mnt/nvme/data/cleanroom/datasets/downloads/rirs_noises.zip"
fi
if [[ "${NEEDS_NSYNTH}" -eq 1 ]]; then
  mkdir -p "/mnt/nvme/data/cleanroom/datasets/extracted/nsynth"
  for ns_split in train valid test; do
    if [[ ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/nsynth/nsynth-\${ns_split}/examples.json" ]]; then
      ns_arch="/mnt/nvme/data/cleanroom/datasets/downloads/nsynth-\${ns_split}.jsonwav.tar.gz"
      if gcloud storage cp "gs://${BUCKET}/cleanroom/datasets/downloads/nsynth-\${ns_split}.jsonwav.tar.gz" "\${ns_arch}" 2>/dev/null; then
        tar -xzf "\${ns_arch}" -C "/mnt/nvme/data/cleanroom/datasets/extracted/nsynth"
        rm -f "\${ns_arch}"
      fi
    fi
  done
  if grep -Fq '/extracted/nsynth/' "/mnt/nvme/data/${GCS_DATA_SUBDIR}/manifest.json" 2>/dev/null; then
    if [[ ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/nsynth/nsynth-train/examples.json" ]]; then
      echo "ERROR: Target '${target}' manifest requires NSynth but nsynth-train/examples.json is missing after GCS sync" >&2
      exit 1
    fi
  fi
fi
if [[ "${NEEDS_SPDMX}" -eq 1 ]]; then
  mkdir -p "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx"
  if [[ ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/stems.csv" && ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/indexes/stems.csv.gz" ]]; then
    for spdmx_arch_name in spdmx-part-1-of-2-c4acfe71.tar.gz spdmx-part-2-of-2-af6dfe60.tar.gz; do
      spdmx_local="/mnt/nvme/data/cleanroom/datasets/downloads/\${spdmx_arch_name}"
      if gcloud storage cp "gs://${BUCKET}/cleanroom/datasets/downloads/\${spdmx_arch_name}" "\${spdmx_local}" 2>/dev/null; then
        if command -v pigz >/dev/null 2>&1; then
          pigz -dc "\${spdmx_local}" | tar -xf - -C "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx"
        else
          tar -xzf "\${spdmx_local}" -C "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx"
        fi
        rm -f "\${spdmx_local}"
      fi
    done
  fi
  if grep -Fq '/extracted/spdmx/' "/mnt/nvme/data/${GCS_DATA_SUBDIR}/manifest.json" 2>/dev/null; then
    if [[ ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/stems.csv" && ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/indexes/stems.csv.gz" ]]; then
      gcloud storage cp -r "gs://${BUCKET}/cleanroom/datasets/extracted/spdmx/*" "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/" 2>/dev/null || true
    fi
    if [[ ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/stems.csv" && ! -f "/mnt/nvme/data/cleanroom/datasets/extracted/spdmx/indexes/stems.csv.gz" ]]; then
      echo "ERROR: Target '${target}' manifest requires SPDMX but stems.csv is missing after GCS sync" >&2
      exit 1
    fi
  fi
fi
if [[ -n "${EXTRA_GCS_SYNC}" ]]; then
  mkdir -p "/mnt/nvme/data/${EXTRA_GCS_SYNC}/audio"
  # Parallel copy of ONLY approved commercial-clean audio folders (strictly skip dns4_it* and HSVC features/)
  printf '%s\n' \
    aishell3_c01 aishell3_c02 aishell3_c03 aishell3_c04 aishell3_c05 \
    ccmixter dns4_en_en_020 dns4_en_en_021 dns4_en_en_022 dns4_en_en_023 dns4_en_en_024 \
    dns4_ru_ru_000 dns4_ru_ru_001 \
    hifi_tts_c01 hifi_tts_c02 hifi_tts_c03 hifi_tts_c04 hifi_tts_c05 hifi_tts_c06 hifi_tts_c07 \
    hui_german_bernd_ungerer hui_german_eva_k hui_german_friedrich hui_german_hokuspokus hui_german_karlsson hui_german_others \
    jacrc lada_uk lem_singing_en lem_singing_ja mcspeech siwis_fr tts_pt vctk vocalset \
    | xargs -P 8 -I{} bash -c 'CLOUDSDK_STORAGE_PROCESS_COUNT=4 CLOUDSDK_STORAGE_THREAD_COUNT=8 gcloud storage cp -r "gs://'"${BUCKET}"'/'"${EXTRA_GCS_SYNC}"'/audio/{}" "/mnt/nvme/data/'"${EXTRA_GCS_SYNC}"'/audio/" || true'
fi

# 5-second GCP Spot preemption metadata watchdog: forward SIGTERM cleanly so SliceBudget flushes atomic ckpt
(
  while true; do
    PREEMPTED="\$(curl -s -f -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null || echo FALSE)"
    if [[ "\${PREEMPTED}" == "TRUE" ]]; then
      echo "[spot-watchdog] Preemption detected; sending SIGTERM to clean-retrain-${target}"
      docker kill --signal=SIGTERM "clean-retrain-${target}" 2>/dev/null || true
      break
    fi
    sleep 5
  done
) &
WATCHDOG_PID=\$!

set +e
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --name "clean-retrain-${target}" \
  --entrypoint bash \
  -v /mnt/nvme:/mnt/nvme \
  -e ACESTEP_GCS_BUCKET="${BUCKET}" \
  -e ACESTEP_GCS_TRANSPORT="https" \
  -e TORCH_CUDA_ARCH_LIST="12.0" \
  -e ACESTEP_ATTENTION_BACKEND="flash_attn_2" \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e MILESTONE_SYNC_SEC="15" \
  -e PRETRAIN_MAX_WALL_SEC="0" \
  -e RETRAIN_CLEAN_ROOM_ENFORCED="true" \
  "${IMAGE}" \
  -lc "${container_cmd}"
RC=\$?
set -e

kill "\${WATCHDOG_PID}" 2>/dev/null || true
WATCHDOG_PID=""
echo "[spot-train:${target}] Container exited with code \${RC}"
exit "\${RC}"
EOF
}

build_shutdown_script() {
  cat <<'EOF'
#!/usr/bin/env bash
for cname in $(docker ps --format '{{.Names}}' 2>/dev/null | grep '^clean-retrain-' || true); do
  docker kill --signal=SIGTERM "${cname}" 2>/dev/null || true
done
sleep 20
EOF
}

LAUNCHED_ZONE=""

launch_with_zone_fallback() {
  local vm_name="$1"
  local startup_file="$2"
  local primary_machine="$3"
  shift 3
  local base_args=("$@")
  local zones=()
  if [[ -n "${ZONE_OVERRIDE}" ]]; then
    zones=("${ZONE_OVERRIDE}")
  else
    zones=("${DEFAULT_ZONES[@]}")
  fi

  local machines=("${primary_machine}")
  LAUNCHED_ZONE=""

  for mt in "${machines[@]}"; do
    for z in "${zones[@]}"; do
      local cmd=(gcloud compute instances create "${vm_name}" "--project=${PROJECT_ID}" "--zone=${z}" "--machine-type=${mt}" "${base_args[@]}")
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        LAUNCHED_ZONE="${z}"
        printf '[dry-run] %q' "${cmd[0]}"
        for arg in "${cmd[@]:1}"; do
          printf ' %q' "${arg}"
        done
        printf '\n# --- startup-script ---\n'
        cat "${startup_file}"
        return 0
      fi
      echo "[spot.sh] Creating ${vm_name} (${mt}) in ${z}..."
      if "${cmd[@]}"; then
        LAUNCHED_ZONE="${z}"
        echo "[spot.sh] Launched ${vm_name} (${mt}) in ${z}."
        return 0
      fi
      echo "[spot.sh] ${mt} in ${z} unavailable for ${vm_name}; trying next candidate..." >&2
    done
  done
  echo "ERROR: Could not provision ${vm_name} across (${machines[*]}) in (${zones[*]})" >&2
  exit 1
}

inject_mdc_tmpfs() {
  local vm_name="$1"
  local zone="$2"
  if [[ -z "${MDC_API_KEY:-}" ]]; then
    echo "ERROR: MDC_API_KEY is required in local runtime env for tmpfs injection" >&2
    exit 2
  fi
  case "${vm_name}" in
    clean-retrain-stage-*)
      ;;
    *)
      echo "ERROR: Refusing to inject MDC env into non-stage VM '${vm_name}'" >&2
      exit 3
      ;;
  esac
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Inject MDC_API_KEY via IAP SSH stdin -> root-only tmpfs /run/mdc.env (chmod 0600, wiped on exit; NEVER in GCE metadata) on ${vm_name} (${zone})"
    return 0
  fi
  local attempt
  for attempt in $(seq 1 30); do
    if printf 'MDC_API_KEY=%s\n' "${MDC_API_KEY}" | gcloud compute ssh "${vm_name}" \
      "--project=${PROJECT_ID}" \
      "--zone=${zone}" \
      --tunnel-through-iap \
      --quiet \
      --command='sudo install -m 0600 -o root -g root /dev/stdin /run/mdc.env'; then
      echo "[spot.sh] Injected root-only tmpfs /run/mdc.env on ${vm_name} (${zone})."
      return 0
    fi
    sleep 5
  done
  echo "ERROR: Failed to inject /run/mdc.env onto ${vm_name} (${zone}) over IAP SSH" >&2
  exit 1
}

cmd_inject_mdc() {
  if [[ ${#POSITIONAL[@]} -lt 1 ]]; then
    echo "ERROR: inject-mdc requires a <vm-name> argument" >&2
    usage >&2
    exit 2
  fi
  local vm_name="${POSITIONAL[0]}"
  local zone="${ZONE_OVERRIDE:-us-central1-b}"
  inject_mdc_tmpfs "${vm_name}" "${zone}"
}

cmd_stage() {
  local stamp
  stamp="$(date -u +%Y%m%d-%H%M%S)"
  local vm_name="clean-retrain-stage-${stamp}"
  local expect_mdc=0
  if [[ -n "${MDC_API_KEY:-}" ]]; then
    expect_mdc=1
  fi
  local startup_tmp shutdown_tmp
  startup_tmp="$(mktemp)"
  shutdown_tmp="$(mktemp)"
  trap 'rm -f "${startup_tmp}" "${shutdown_tmp}"' RETURN
  build_stage_startup_script "${expect_mdc}" > "${startup_tmp}"
  build_shutdown_script > "${shutdown_tmp}"

  local args=(
    "--provisioning-model=SPOT"
    "--instance-termination-action=DELETE"
    "--maintenance-policy=TERMINATE"
    "--no-address"
    "--image-project=${CPU_IMAGE_PROJECT}"
    "--image-family=${CPU_IMAGE_FAMILY}"
    "--boot-disk-size=100GB"
    "--boot-disk-type=pd-balanced"
    "--scopes=cloud-platform"
    "--labels=${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL},retrain-role=stage,retrain-target=all"
    "--metadata-from-file=startup-script=${startup_tmp},shutdown-script=${shutdown_tmp}"
  )
  for _ in $(seq 1 8); do
    args+=("--local-ssd=interface=NVME")
  done
  launch_with_zone_fallback "${vm_name}" "${startup_tmp}" "n2d-standard-32" "${args[@]}"
  if [[ "${expect_mdc}" -eq 1 ]]; then
    inject_mdc_tmpfs "${vm_name}" "${LAUNCHED_ZONE}"
  fi
}

cmd_train() {
  if [[ ${#POSITIONAL[@]} -lt 1 ]]; then
    echo "ERROR: train requires a <target> argument" >&2
    usage >&2
    exit 2
  fi
  local target="${POSITIONAL[0]}"
  resolve_target_spec "${target}"

  local stamp
  stamp="$(date -u +%Y%m%d-%H%M%S)"
  local safe_target="${target//_/-}"
  local vm_name="clean-retrain-${safe_target}-${stamp}"
  local startup_tmp shutdown_tmp
  startup_tmp="$(mktemp)"
  shutdown_tmp="$(mktemp)"
  trap 'rm -f "${startup_tmp}" "${shutdown_tmp}"' RETURN
  build_train_startup_script "${target}" > "${startup_tmp}"
  build_shutdown_script > "${shutdown_tmp}"

  local args=(
    "--provisioning-model=SPOT"
    "--instance-termination-action=DELETE"
    "--maintenance-policy=TERMINATE"
    "--no-address"
    "--image-project=${GPU_IMAGE_PROJECT}"
    "--image-family=${GPU_IMAGE_FAMILY}"
    "--boot-disk-size=200GB"
    "--boot-disk-type=hyperdisk-balanced"
    "--create-disk=auto-delete=yes,boot=no,device-name=nvme-data,size=${DATA_DISK_GB},type=hyperdisk-balanced,provisioned-iops=${DATA_IOPS},provisioned-throughput=${DATA_MBPS}"
    "--scopes=cloud-platform"
    "--labels=${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL},retrain-role=train,retrain-target=${safe_target}"
    "--metadata-from-file=startup-script=${startup_tmp},shutdown-script=${shutdown_tmp}"
  )
  launch_with_zone_fallback "${vm_name}" "${startup_tmp}" "${MACHINE_TYPE}" "${args[@]}"
}

cmd_status() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] gcloud compute instances list --project=${PROJECT_ID} --filter=labels.${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL}"
    return 0
  fi
  gcloud compute instances list \
    "--project=${PROJECT_ID}" \
    "--filter=labels.${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL}" \
    "--format=table(name,zone,machineType.basename(),status,scheduling.provisioningModel,labels.retrain-target,creationTimestamp)"
}

cmd_stop() {
  if [[ ${#POSITIONAL[@]} -lt 1 ]]; then
    echo "ERROR: stop requires a <vm-name> argument" >&2
    exit 2
  fi
  local vm_name="${POSITIONAL[0]}"
  local zone="${ZONE_OVERRIDE:-us-central1-b}"

  # Hard guard: NEVER touch hsvc-pretrain, GKE cluster nodes, or any VM not prefixed clean-retrain-
  case "${vm_name}" in
    *hsvc*|*gke-*|*acestep*)
      echo "ERROR: Refusing to touch protected infrastructure VM '${vm_name}'" >&2
      exit 3
      ;;
    clean-retrain-*)
      ;;
    *)
      echo "ERROR: Refusing to stop VM '${vm_name}' (must be managed clean-retrain-* VM)" >&2
      exit 3
      ;;
  esac

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Verify label ${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL} and delete ${vm_name} in ${zone} (project ${PROJECT_ID})"
    return 0
  fi

  local label_val
  label_val="$(gcloud compute instances describe "${vm_name}" --project="${PROJECT_ID}" --zone="${zone}" --format="value(labels.${MANAGED_LABEL_KEY})" 2>/dev/null || true)"
  if [[ "${label_val}" != "${MANAGED_LABEL_VAL}" ]]; then
    echo "ERROR: VM '${vm_name}' in ${zone} lacks required label ${MANAGED_LABEL_KEY}=${MANAGED_LABEL_VAL}; refusing delete." >&2
    exit 3
  fi
  gcloud compute instances delete "${vm_name}" --project="${PROJECT_ID}" --zone="${zone}" --quiet
}

case "${CMD}" in
  stage)      cmd_stage ;;
  inject-mdc) cmd_inject_mdc ;;
  train)      cmd_train ;;
  status)     cmd_status ;;
  stop)       cmd_stop ;;
esac
