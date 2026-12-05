#!/bin/bash
# Download Blender (official Linux x64 build, same version as the Mac) into $ANIMATE_TOOLS and check it starts.
# Download + unpack only (no rendering), so it's fine on the LOGIN node:
#   bash slurm/blender_setup.sh            # default 5.3.0
#   bash slurm/blender_setup.sh 5.3.1
# Then: copy the Mixamo FBX files to $ANIMATE_ROOT/data/mixamo/ and run sbatch slurm/blender_smoke.sbatch
set -euo pipefail
source slurm/common.sh
VER="${1:-5.3.0}"
NAME="blender-${VER}-linux-x64"
DEST="$ANIMATE_TOOLS/$NAME"
if [[ ! -x "$DEST/blender" ]]; then
  URL="https://download.blender.org/release/Blender${VER%.*}/${NAME}.tar.xz"
  echo "downloading $URL"
  curl -fL --retry 3 -o "$ANIMATE_TOOLS/$NAME.tar.xz" "$URL"
  tar -xJf "$ANIMATE_TOOLS/$NAME.tar.xz" -C "$ANIMATE_TOOLS"
  rm -f "$ANIMATE_TOOLS/$NAME.tar.xz"
fi
ln -sfn "$DEST" "$ANIMATE_TOOLS/blender"
echo "--- installed: $ANIMATE_TOOLS/blender -> $DEST"
echo "--- version";        "$DEST/blender" -b --factory-startup --version 2>&1 | head -3 || echo "FAILED to start"
echo "--- launchers";      ls "$DEST" | grep -i '^blender' || true
echo "--- bundled mesa";   ls "$DEST/lib/mesa" 2>/dev/null || echo "none"
echo "--- missing libs";   ldd "$DEST/blender" 2>/dev/null | grep "not found" || echo "none"
echo "--- xvfb on PATH";   command -v xvfb-run Xvfb || echo "none (check: module avail xvfb / module spider xvfb)"
echo "--- mixamo FBX";     ls "$ANIMATE_ROOT/data/mixamo/" 2>/dev/null || echo "none yet: copy them from the Mac"
