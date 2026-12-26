#!/usr/bin/env bash
set -euo pipefail

REPO="${PSIONIC_GITHUB_REPO:-austininseoul/psionic-oss}"
VERSION="${PSIONIC_VERSION:-latest}"
INSTALL_DIR="${PSIONIC_INSTALL_DIR:-$HOME/.local/bin}"

os="$(uname -s | tr '[:upper:]' '[:lower:]')"
arch="$(uname -m)"

case "${os}-${arch}" in
  darwin-arm64) target="aarch64-apple-darwin" ;;
  darwin-x86_64) target="x86_64-apple-darwin" ;;
  linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
  linux-aarch64|linux-arm64) target="aarch64-unknown-linux-gnu" ;;
  *)
    echo "Unsupported platform: ${os}-${arch}" >&2
    exit 1
    ;;
esac

if [ -n "${PSIONIC_BASE_URL:-}" ]; then
  base_url="${PSIONIC_BASE_URL%/}"
elif [ "${VERSION}" = "latest" ]; then
  base_url="https://github.com/${REPO}/releases/latest/download"
else
  base_url="https://github.com/${REPO}/releases/download/${VERSION}"
fi

tarball="psionic-${target}.tar.gz"
tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT

curl_flags=(-fsSL)
if [ "${PSIONIC_ALLOW_INSECURE_HTTP:-0}" != "1" ]; then
  curl_flags+=(--proto '=https' --tlsv1.2)
fi

echo "Downloading ${base_url}/${tarball}..."
curl "${curl_flags[@]}" "${base_url}/${tarball}" -o "${tmp_dir}/${tarball}"
curl "${curl_flags[@]}" "${base_url}/SHA256SUMS" -o "${tmp_dir}/SHA256SUMS"

expected="$(awk -v f="${tarball}" '$2 == f {print $1; exit}' "${tmp_dir}/SHA256SUMS")"
if [ -z "${expected}" ]; then
  echo "Checksum entry for ${tarball} missing in SHA256SUMS" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "${tmp_dir}/${tarball}" | awk '{print $1}')"
else
  actual="$(shasum -a 256 "${tmp_dir}/${tarball}" | awk '{print $1}')"
fi

if [ "${expected}" != "${actual}" ]; then
  echo "SHA-256 mismatch for ${tarball}: expected ${expected}, got ${actual}" >&2
  exit 1
fi

mkdir -p "${INSTALL_DIR}"
tar -xzf "${tmp_dir}/${tarball}" -C "${tmp_dir}"
install -m 0755 "${tmp_dir}/psionic" "${INSTALL_DIR}/psionic"

echo "Installed psionic to ${INSTALL_DIR}/psionic"
echo "Quickstart: psionic --vault ~/.psionic retain --ref hello 'Psionic local memory is ready.'"
