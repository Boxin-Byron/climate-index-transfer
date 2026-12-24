#!/bin/bash
# Run on the cluster only. Reject proxies, plaintext redirects and existing files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Linux && "$(pwd -P)" == "$HOME/enso-research" ]] && command -v sbatch >/dev/null || { echo "Use the cluster project directory" >&2; exit 2; }
[[ $# == 2 && "$1" == https://* && "$2" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo 'Usage: bash scripts/direct.sh https://host/path filename' >&2; exit 2; }
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy='*' NO_PROXY='*'
mkdir -p data/external
cd data/external
file="$2"
[[ ! -e "$file" && ! -L "$file" && ! -e "$file.source" && ! -L "$file.source" ]] || exit 3
tmp=$(mktemp ".${file}.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
curl -q --noproxy '*' --proxy '' --proto '=https' --proto-redir '=https' -fsSL --retry 2 --connect-timeout 15 --speed-limit 128 --speed-time 60 --max-time 3600 --output "$tmp" "$1"
test -s "$tmp"
ln -- "$tmp" "$file"
printf '%s\n' "$1" > "$file.source"
sha256sum "$file" > "$file.sha256"
date -u +%FT%TZ > "$file.fetched"
cat "$file.sha256"
