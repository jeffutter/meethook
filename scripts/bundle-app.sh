#!/usr/bin/env bash
set -euo pipefail

# Assembles an unsigned Meethook.app around a built `meethook` binary.
#
# Shared by the flake's unsigned fallback (`meethook-app-unsigned`) and by CD, which signs the
# result with scripts/sign-app.sh. One place builds the bundle, so the Info.plist cannot drift
# between the two. The executable is a copy, not a symlink: the signature and the permission
# identity belong to the file inside the bundle.
#
# Usage: scripts/bundle-app.sh <meethook-binary> <version> <out-dir>
# Creates <out-dir>/Meethook.app.

if [ $# -ne 3 ]; then
  echo "usage: $0 <meethook-binary> <version> <out-dir>" >&2
  exit 1
fi

binary=$1
version=$2
out=$3

# The designated requirement of a signed release names this id; scripts/sign-app.sh checks it.
bundle_id=com.jeffutter.meethook
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
template="$here/../nix/Info.plist.in"

app="$out/Meethook.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$binary" "$app/Contents/MacOS/meethook"
chmod u+w "$app/Contents/MacOS/meethook"
# `|` is not valid in a version or bundle id, so it is a safe sed delimiter.
sed -e "s|@BUNDLE_ID@|$bundle_id|g" -e "s|@VERSION@|$version|g" "$template" > "$app/Contents/Info.plist"
