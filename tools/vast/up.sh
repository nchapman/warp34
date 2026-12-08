#!/usr/bin/env bash
# Thin Vast.ai convenience wrapper around the GENERIC repo setup.
#
# Rents a GPU box via the vastai skill, clones warp34 over SSH agent forwarding
# (your key never lands on the box), and runs tools/dev-setup.sh. All the actual
# setup logic lives in the portable tools/dev-setup.sh — nothing here is special
# to Vast beyond renting the machine. For any other provider, rent a CUDA 13.x
# devel box yourself and run: git clone <repo> && cd warp34 && tools/dev-setup.sh
#
# ALWAYS 2x (2x3090 / 2x4090): gate/qualify/soak preflight requires 2 visible GPUs
# and a 1x box cannot run any release suite — there is no 1x rental use case.
#
#   tools/vast/up.sh 2x3090                  # core checkpoints, cheapest reliable
#   tools/vast/up.sh 2x4090 --profile full   # full fleet (qualify/bench)
#   tools/vast/up.sh 2x3090 --profile oracle # + vLLM/SGLang donors
#   tools/vast/up.sh 2x3090 --profile none   # toolchain + build only
#   tools/vast/up.sh destroy <id>            # tear down (stops all billing)
#
# Real money: shows the offer and asks before creating unless --yes.
set -euo pipefail

VAST_CLI="${VAST_CLI:-$HOME/.agents/skills/vastai/scripts/vast}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${WARP34_VAST_IMAGE:-ghcr.io/nchapman/warp34-dev:dev}"
SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=10 -o ControlMaster=no -o ControlPath=none)

say() { printf '\n\033[1;36m[vast]\033[0m %s\n' "$*"; }
die() { printf '\n\033[1;31m[vast] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }
[ -x "$VAST_CLI" ] || die "vast CLI not found at $VAST_CLI (set VAST_CLI)"
[ -n "${VAST_API_KEY:-}" ] || die "VAST_API_KEY not set"

# rsync the working source (tracked + new, excluding gitignored artifacts) to a box.
# No git credentials needed on it — Vast refuses SSH agent forwarding.
sync_source() {  # host port
  local h="$1" p="$2"
  ssh "${SSH_OPTS[@]}" -p "$p" "root@$h" 'command -v rsync >/dev/null 2>&1 || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq rsync >/dev/null; }'
  ( cd "$HERE/../.." && git ls-files --cached --others --exclude-standard -z \
    | rsync -az --from0 --files-from=- -e "ssh -p $p ${SSH_OPTS[*]}" ./ "root@$h:/root/warp34/" )
}

cmd="${1:-}"; shift || true
case "$cmd" in
  destroy|rm) [ $# -ge 1 ] || die "usage: up.sh destroy <id>..."; "$VAST_CLI" destroy "$@"; "$VAST_CLI" list; exit 0 ;;
  list|ls) "$VAST_CLI" list; exit 0 ;;
  ssh) [ $# = 1 ] || die "usage: up.sh ssh <id>"; "$VAST_CLI" ssh "$1"; exit 0 ;;
  sync)
    [ $# = 1 ] || die "usage: up.sh sync <id>"
    ep=$("$VAST_CLI" ssh "$1"); h=$(echo "$ep"|sed -nE 's/.*root@([^ ]+).*/\1/p'); p=$(echo "$ep"|sed -nE 's/.*-p ([0-9]+).*/\1/p')
    say "syncing local source to instance $1"; sync_source "$h" "$p"; say "synced"; exit 0 ;;
esac

spec="$cmd"
[[ "$spec" =~ ^([0-9])x(3090|3090ti|4090)$ ]] || die "spec must be like 2x3090 / 2x4090 (got '$spec')"
NGPU="${BASH_REMATCH[1]}"; gpu="${BASH_REMATCH[2]}"
case "$gpu" in 3090) GPU_NAME="RTX 3090";; 3090ti) GPU_NAME="RTX 3090 Ti";; 4090) GPU_NAME="RTX 4090";; esac
PROFILE="core"; DISK=100; BID=""; LABEL="warp34-dev-${spec}"; YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --disk) DISK="$2"; shift 2 ;;
    --bid) BID=1; shift ;;
    --label) LABEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --yes|-y) YES=1; shift ;;
    *) die "unknown flag: $1" ;;
  esac
done
case "$PROFILE" in none|core|full|oracle|all) ;; *) die "bad --profile: $PROFILE" ;; esac

# --- pick the cheapest reliable offer ---------------------------------------
say "searching ${NGPU}x ${GPU_NAME} (reliability>0.98, not CN/RU)"
offer_json=$("$VAST_CLI" search "gpu_name=$GPU_NAME" "num_gpus=$NGPU" 'reliability>0.98' 'geolocation notin CN,RU' -o dph_total -n 8 --json)
read -r OFFER DPH WHERE < <(echo "$offer_json" | python3 -c '
import sys, json
o = json.load(sys.stdin)
if not o: sys.exit(1)
o = o[0]; print(o["id"], round(o.get("dph_total", 0), 3), o.get("geolocation", "?"))
') || die "no matching offers — relax filters or try another GPU"
say "offer $OFFER  \$$DPH/hr  ($WHERE)  disk=${DISK}GB  profile=$PROFILE"
if [ "$YES" != 1 ]; then
  printf 'Create this instance? Real money bills from creation. [y/N] '
  read -r ans; [ "$ans" = y ] || [ "$ans" = Y ] || die "aborted"
fi

# --- create + wait for SSH ---------------------------------------------------
create_args=(create "$OFFER" --image "$IMAGE" --disk "$DISK" --label "$LABEL" --direct)
[ -n "$BID" ] && create_args+=(--bid "$DPH")
inst=$("$VAST_CLI" "${create_args[@]}")
ID=$(echo "$inst" | grep -oE '[0-9]+' | head -1)
[ -n "$ID" ] || die "create failed: $inst"
say "created instance $ID — waiting for image pull + container start"
ep=""
for i in $(seq 1 60); do
  read -r cur actual < <("$VAST_CLI" status "$ID" 2>/dev/null | awk '{print $2, $3}')
  if [ "$actual" = running ]; then ep=$("$VAST_CLI" ssh "$ID" 2>/dev/null) && [ -n "$ep" ] && break; fi
  case "$cur" in exited|unknown|offline) "$VAST_CLI" destroy "$ID"; die "instance $cur — destroyed; re-run for another offer" ;; esac
  sleep 10
done
[ -n "$ep" ] || { "$VAST_CLI" destroy "$ID"; die "instance never became ready — destroyed"; }
host=$(echo "$ep" | sed -nE 's/.*root@([^ ]+).*/\1/p'); port=$(echo "$ep" | sed -nE 's/.*-p ([0-9]+).*/\1/p')
say "SSH ready: root@$host -p $port"

# --- sync source + run the generic setup ------------------------------------
# "running" can precede sshd being ready; probe until the shell actually answers.
say "waiting for sshd on $host:$port"
ssh_ok=0
for i in $(seq 1 36); do
  if ssh "${SSH_OPTS[@]}" -o ConnectTimeout=6 -p "$port" "root@$host" true 2>/dev/null; then ssh_ok=1; break; fi
  sleep 5
done
[ "$ssh_ok" = 1 ] || { "$VAST_CLI" destroy "$ID"; die "sshd never came up — instance destroyed"; }
# rsync the working source (tracked + new, excluding gitignored artifacts). No git
# credentials are needed on the box — Vast refuses SSH agent forwarding, and rsync
# keeps your key local while transferring only the ~tens-of-MB source tree.
say "syncing repo source to the box (rsync)"
sync_source "$host" "$port"
say "running dev-setup --profile $PROFILE (detached on the box)"
# Run detached so a dropped SSH session can't SIGHUP the long build; poll an exit
# file. The build is capped (dev-setup.sh) so it can't swamp a many-core box.
ssh "${SSH_OPTS[@]}" -p "$port" "root@$host" "bash -s" <<REMOTE
set -e
cd /root/warp34
rm -f /root/dev-setup.exit
setsid bash -c 'export PATH=/opt/cuda/bin:\$PATH; bash tools/dev-setup.sh --profile $PROFILE >/root/dev-setup.log 2>&1; echo \$? >/root/dev-setup.exit' </dev/null >/dev/null 2>&1 &
echo launched
REMOTE
ex=""
for i in $(seq 1 80); do
  ex=$(ssh "${SSH_OPTS[@]}" -p "$port" "root@$host" 'cat /root/dev-setup.exit 2>/dev/null' 2>/dev/null)
  [ -n "$ex" ] && break
  sleep 15
done
if [ "$ex" != 0 ]; then
  ssh "${SSH_OPTS[@]}" -p "$port" "root@$host" 'tail -25 /root/dev-setup.log' 2>/dev/null
  say "setup failed (exit=${ex:-timeout}) — instance $ID LEFT RUNNING for debugging: ssh root@$host -p $port"
  exit 1
fi

cat <<EOF

$(printf '\033[1;32mREADY\033[0m')  instance $ID  ${NGPU}x ${GPU_NAME}  \$$DPH/hr  (profile=$PROFILE)
  SSH:       ssh root@$host -p $port
  Work:      cd /root/warp34 && mise run smoke
  Re-sync:   tools/vast/up.sh sync $ID        (push local source changes)
  More prep: tools/dev-setup.sh --profile full|oracle|all --no-build
  Teardown:  tools/vast/up.sh destroy $ID    (stops ALL billing)
EOF