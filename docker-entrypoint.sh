#!/bin/sh
# Starts as root only to fix the owner of /data (a Railway volume is mounted root-owned), then runs everything as the unprivileged "app" user.
set -e
if [ "$(id -u)" = 0 ]; then
  [ "$(stat -c %u /data)" = 1000 ] || chown -R 1000:1000 /data
  exec env HOME=/home/app setpriv --reuid=1000 --regid=1000 --init-groups sh "$0" "$@"
fi
# PDF_ENGINE=docling-rs needs ~1.5 GB of models, once. Fetched in the background so the health check passes at once; uploads
# fail until it finishes (the log says "docling.rs models downloaded"). The marker lives on the volume, so a redeploy skips it.
if [ "${PDF_ENGINE:-docling-rs}" = "docling-rs" ] && [ ! -f /data/.rust-models-ok ]; then
  ( python -m app.fetch_rust_models && touch /data/.rust-models-ok ) &
fi
exec "$@"
