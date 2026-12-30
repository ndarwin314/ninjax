#!/usr/bin/env bash
# Package current sources with the matching historical or latest verified cache.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
phase=e
cache="$root/.profiling/phase-six-d-results/phase6d-cache.tgz"
if [[ ${1:-} == --phase-six-f ]]; then
  shift
  phase=f
  cache="$root/.profiling/phase-six-e-results/phase6e-cache.tar"
elif [[ ${1:-} == --current ]]; then
  shift
  phase=current
  cache="$root/.profiling/phase-six-f-results/phase6f-cache.tar"
  (cd "$(dirname "$cache")"; grep '  phase6f-cache.tar$' phase6f.sha256 | sha256sum -c -)
fi
transfer=${1:-"$root/.profiling/phase-six-$phase-prep/transfer"}
mkdir -p "$transfer"
transfer=$(realpath "$transfer")
previous="$root/.profiling/phase-six-d-prep-H5CXLY/transfer"
for path in "$previous/image-manifest.json" "$previous/ninjax-phase6a.tar" \
    "$previous/event-bank.tar.gz" "$previous/reference.tar.gz" "$previous/steady-reference.tar.gz" \
    "$cache"; do
  [[ -f $path ]] || { echo "Missing required input: $path" >&2; exit 1; }
done
ln -sfn "$(realpath "$previous/ninjax-phase6a.tar")" "$transfer/ninjax-phase6a.tar"
ln -sfn "$(realpath "$previous/event-bank.tar.gz")" "$transfer/event-bank.tar.gz"
ln -sfn "$(realpath "$previous/reference.tar.gz")" "$transfer/reference.tar.gz"
ln -sfn "$(realpath "$previous/steady-reference.tar.gz")" "$transfer/steady-reference.tar.gz"
ln -sfn "$(realpath "$cache")" "$transfer/${cache##*/}"
cp "$previous/image-manifest.json" "$transfer/image-manifest.json"
python - "$root" "$transfer" <<'PY'
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

root, transfer = map(Path, sys.argv[1:])
files = sorted(path for name in ('ninjax', 'tools') for path in (root / name).rglob('*')
               if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc')
hashes = {}
with tarfile.open(transfer / 'prepared.tar.gz.tmp', 'w:gz') as archive:
    for path in files:
        relative = str(path.relative_to(root))
        contents = path.read_bytes()
        hashes[relative] = hashlib.sha256(contents).hexdigest()
        info = archive.gettarinfo(str(path), arcname=relative)
        info.size = len(contents)
        archive.addfile(info, io.BytesIO(contents))
(transfer / 'prepared.tar.gz.tmp').replace(transfer / 'prepared.tar.gz')
(transfer / 'prepared-source-hashes.json').write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n')
print(f'Archived {len(hashes)} source files')
PY
cat > "$transfer/unpack.sh" <<'UNPACK'
#!/usr/bin/env bash
# Verify all inputs, then extract into a new workspace.
set -euo pipefail
incoming=$(realpath "${1:?transfer directory required}")
workspace=$(realpath -m "${2:?new workspace required}")
[[ ! -e $workspace ]]
(cd "$incoming"; sha256sum -c transfer.sha256)
mkdir -p "$workspace/prepared"
tar xf "$incoming/prepared.tar.gz" -C "$workspace/prepared"
for archive in event-bank.tar.gz reference.tar.gz steady-reference.tar.gz CACHE_ARCHIVE; do
  tar xf "$incoming/$archive" -C "$workspace"
done
cmp "$workspace/bank/manifest.json" "$workspace/reference/bank.json"
cmp "$workspace/bank/manifest.json" "$workspace/steady-reference/bank.json"
python - "$incoming" "$workspace" "${PHASE6E_EXTRACT_SITE_PACKAGES:-0}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import tarfile

incoming, workspace = map(Path, sys.argv[1:3])
root = workspace / 'prepared'
expected = json.loads((incoming / 'prepared-source-hashes.json').read_text())
actual = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
          for name in ('ninjax', 'tools') for path in (root / name).rglob('*') if path.is_file()}
if actual != expected:
    raise SystemExit('Source inventory mismatch')
print(f'Verified {len(actual)} source files')
if sys.argv[3] == '1':
    if sys.version_info[:2] != (3, 14):
        raise SystemExit('The archived runtime requires Python 3.14')
    manifest = (incoming / 'image-manifest.json').read_bytes()
    with tarfile.open(incoming / 'ninjax-phase6a.tar') as image:
        if image.extractfile('manifest.json').read() != manifest:
            raise SystemExit('Unexpected image layer layout')
        for layer in json.loads(manifest)[0]['Layers'][6:]:
            with tarfile.open(fileobj=image.extractfile(layer), mode='r|*') as payload:
                for member in payload:
                    if member.name.lstrip('./').startswith('usr/local/lib/python3.14/site-packages/'):
                        payload.extract(member, path=workspace / 'runtime', filter='data')
    print('Add runtime/usr/local/lib/python3.14/site-packages to PYTHONPATH')
PY
UNPACK
runtime_prefix=PHASE6${phase^^}
if [[ $phase == current ]]; then runtime_prefix=NINJAX; fi
sed -i "s/CACHE_ARCHIVE/${cache##*/}/g; s/PHASE6E_EXTRACT/${runtime_prefix}_EXTRACT/" "$transfer/unpack.sh"
chmod +x "$transfer/unpack.sh"
(cd "$transfer"; sha256sum prepared.tar.gz prepared-source-hashes.json event-bank.tar.gz reference.tar.gz steady-reference.tar.gz "${cache##*/}" image-manifest.json ninjax-phase6a.tar unpack.sh > transfer.sha256)
printf 'Prepared transfer directory %s\n' "$transfer"
