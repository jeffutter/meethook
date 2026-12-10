#!/usr/bin/env bash
set -euo pipefail

# Signs Meethook.app with the project's self-signed certificate and verifies the result. macOS
# only; CD runs it, because only CD holds the private key.
#
# Why a certificate rather than an ad-hoc signature: macOS ties microphone, screen recording and
# calendar grants to the app's designated requirement. Ad-hoc, that is the hash of this exact
# build, so every update resets the grants. Signed with a stable certificate it is
#
#   identifier "com.jeffutter.meethook" and certificate leaf = H"<sha1 of the certificate>"
#
# which is the same for every release. The certificate is not notarized and not trusted by
# macOS; that does not matter for the designated requirement.
#
# Environment:
#   MEETHOOK_SIGNING_P12            base64 of the .p12 (certificate and private key)
#   MEETHOOK_SIGNING_P12_PASSWORD   its password
#
# Usage: scripts/sign-app.sh <path/to/Meethook.app>
# Exits 1 if the signature does not verify or the designated requirement is not the expected one
# (scripts/verify-app.sh).

if [ $# -ne 1 ]; then
  echo "usage: $0 <Meethook.app>" >&2
  exit 1
fi
app=$1
: "${MEETHOOK_SIGNING_P12:?set MEETHOOK_SIGNING_P12 (base64 of the .p12)}"
: "${MEETHOOK_SIGNING_P12_PASSWORD:?set MEETHOOK_SIGNING_P12_PASSWORD}"

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cert="$here/../nix/signing/meethook-codesign.pem"

# The identity is named by the SHA-1 of the tracked public certificate, so the script cannot
# sign with some other certificate that happens to be in the keychain. `find-identity -v` hides
# untrusted self-signed identities, which is why this never searches by name.
sha1_upper=$(openssl x509 -in "$cert" -noout -fingerprint -sha1 | sed 's/.*=//; s/://g' | tr 'a-f' 'A-F')

tmp=$(mktemp -d)
keychain="$tmp/meethook-signing.keychain-db"
keychain_pw=$(openssl rand -hex 16)
original_keychains=$(security list-keychains -d user | tr -d '"' | xargs)

cleanup() {
  # shellcheck disable=SC2086 # the saved search list is a space-separated word list
  security list-keychains -d user -s $original_keychains || true
  security delete-keychain "$keychain" 2>/dev/null || true
  rm -rf "$tmp"
}
trap cleanup EXIT

printf '%s' "$MEETHOOK_SIGNING_P12" | base64 --decode > "$tmp/signing.p12"

security create-keychain -p "$keychain_pw" "$keychain"
security set-keychain-settings -lut 3600 "$keychain"
security unlock-keychain -p "$keychain_pw" "$keychain"
security import "$tmp/signing.p12" -k "$keychain" -P "$MEETHOOK_SIGNING_P12_PASSWORD" -T /usr/bin/codesign
# Without this, codesign blocks on a keychain access prompt that no one is there to answer.
security set-key-partition-list -S apple-tool:,apple: -s -k "$keychain_pw" "$keychain" > /dev/null
# shellcheck disable=SC2086
security list-keychains -d user -s "$keychain" $original_keychains

# The imported certificate must be the tracked one; a rotated secret that was not committed here
# would otherwise sign releases with a requirement the flake checks do not expect.
if ! security find-certificate -a -Z "$keychain" | grep -q "SHA-1 hash: $sha1_upper"; then
  echo "::error::the signing certificate in MEETHOOK_SIGNING_P12 is not nix/signing/meethook-codesign.pem (expected SHA-1 $sha1_upper)" >&2
  exit 1
fi

# No hardened runtime: the app is not notarized, and the runtime would only add entitlement
# requirements for the audio and screen capture paths.
codesign --force --deep --sign "$sha1_upper" --keychain "$keychain" "$app"

bash "$here/verify-app.sh" "$app"
echo "signed $app"
