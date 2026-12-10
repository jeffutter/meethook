#!/usr/bin/env bash
set -euo pipefail

# Verifies that a Meethook.app is sealed and carries the expected designated requirement:
#
#   identifier "com.jeffutter.meethook" and certificate leaf = H"<sha1 of nix/signing/meethook-codesign.pem>"
#
# Run by scripts/sign-app.sh right after signing, and by CD against the app installed in the Nix
# store, where the signature must have survived being unpacked by fetchzip. macOS only (codesign).
#
# Usage: scripts/verify-app.sh <path/to/Meethook.app>

if [ $# -ne 1 ]; then
  echo "usage: $0 <Meethook.app>" >&2
  exit 1
fi
app=$1

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sha1=$(openssl x509 -in "$here/../nix/signing/meethook-codesign.pem" -noout -fingerprint -sha1 | sed 's/.*=//; s/://g' | tr 'A-F' 'a-f')
expected="designated => identifier \"com.jeffutter.meethook\" and certificate leaf = H\"$sha1\""

codesign --verify --deep --strict --verbose=2 "$app"
actual=$(codesign -d -r- "$app" 2>&1 | grep '^designated' || true)
if [ "$actual" != "$expected" ]; then
  echo "::error::unexpected designated requirement for $app" >&2
  echo "  expected: $expected" >&2
  echo "  actual:   $actual" >&2
  exit 1
fi
echo "$app: $expected"
