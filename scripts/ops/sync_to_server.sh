#!/usr/bin/env bash
set -euo pipefail

# Sync repo to a remote server via rsync over SSH.
#
# Usage:
#   scripts/sync_to_server.sh user@server:/remote/path [--include-data] [--dry-run]
#
# Or set environment variables:
#   REMOTE=user@server:/remote/path
#   SSH_OPTS="-o StrictHostKeyChecking=no"
#   scripts/sync_to_server.sh

REMOTE_ARG=${1:-${REMOTE:-}}
INCLUDE_DATA=false
DRY_RUN=false

shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --include-data)
      INCLUDE_DATA=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$REMOTE_ARG" ]]; then
  echo "REMOTE not specified. Provide 'user@host:/path' as arg or set REMOTE env var." >&2
  exit 2
fi

SSH_OPTS=${SSH_OPTS:-}

RSYNC_FLAGS=( -azP --delete )
[[ "$DRY_RUN" == true ]] && RSYNC_FLAGS+=( --dry-run )

# Exclusions
EXCLUDES=( --exclude-from=.rsyncignore )
if [[ "$INCLUDE_DATA" == true ]]; then
  # Override default data exclusion by including data explicitly
  # Use rsync filter rules to include data before applying exclude list
  EXCLUDES=( --filter=":- .rsyncignore" --include='data/**' --exclude='*' )
fi

echo "Syncing to $REMOTE_ARG ..."
rsync "${RSYNC_FLAGS[@]}" "${EXCLUDES[@]}" -e "ssh $SSH_OPTS" ./ "$REMOTE_ARG"
echo "Sync complete."

