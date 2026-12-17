#!/usr/bin/env bash
# Sign a Moon Transcribe certificate with a local CA.
# Writes only under this repository's secrets directory.
set -euo pipefail
set +o xtrace
umask 077

root=$(cd "$(dirname "$0")/.." && pwd)
if [[ -f "$root/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$root/.env"
  set +a
fi
ca_dir=${MOON_CA_DIR:?Set MOON_CA_DIR to the directory that contains ca.crt and ca.key}
out="$root/secrets"
lan_ip=${MOON_LAN_IP:?Set MOON_LAN_IP to the address that should appear on the certificate}
days=825

[[ -f "$ca_dir/ca.crt" && -f "$ca_dir/ca.key" ]] || {
  echo "CA was not found in $ca_dir" >&2
  exit 1
}
if [[ -f "$out/server.key" || -f "$out/server.crt" ]]; then
  echo "Certificate already exists in $out" >&2
  exit 1
fi

mkdir -p "$out"
chmod 700 "$out"
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT

cat >"$work/server.cnf" <<EOF
[req]
distinguished_name = dn
prompt = no
[dn]
CN = ${lan_ip}
O = Moon Transcribe
[ext]
basicConstraints = CA:FALSE
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = IP:${lan_ip},IP:127.0.0.1,DNS:localhost
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid,issuer
EOF

openssl genrsa -out "$out/server.key" 2048
openssl req -new -key "$out/server.key" -out "$work/server.csr" -config "$work/server.cnf"
openssl x509 -req -in "$work/server.csr" \
  -CA "$ca_dir/ca.crt" -CAkey "$ca_dir/ca.key" \
  -CAserial "$out/ca.srl" -CAcreateserial \
  -out "$out/server.crt" -days "$days" -sha256 \
  -extfile "$work/server.cnf" -extensions ext
chmod 600 "$out/server.key"
chmod 644 "$out/server.crt"
echo "Wrote $out/server.crt"
echo "Server expires: $(openssl x509 -in "$out/server.crt" -noout -enddate)"
echo "Names: $(openssl x509 -in "$out/server.crt" -noout -ext subjectAltName)"
