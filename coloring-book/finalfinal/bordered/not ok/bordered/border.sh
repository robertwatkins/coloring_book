#!/usr/bin/env bash
# add_white_border.sh
# Add a white border to every image in a folder, where border = PERCENT% of image width.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 /path/to/folder [percent]"
  echo "Example: $0 ./photos 5   # 5% of width as border"
  exit 1
fi

FOLDER="$1"
PERCENT="${2:-5}"   # default 5%

# Output folder
OUT="$FOLDER/bordered"
mkdir -p "$OUT"

# File types you want to process (add more if needed)
shopt -s nullglob
# Use find to handle spaces & many files
while IFS= read -r -d '' IMG; do
  # Get width & height
  # sips outputs lines like: "pixelWidth: 4032"
  read -r W H < <(sips -g pixelWidth -g pixelHeight "$IMG" \
      | awk '/pixelWidth:/ {w=$2} /pixelHeight:/ {h=$2} END{print w, h}')

  # Skip if sips couldn't read dimensions
  if [[ -z "${W:-}" || -z "${H:-}" ]]; then
    echo "Skipping (unreadable): $IMG"
    continue
  fi

  # Compute border size in pixels: round(W * PERCENT / 100)
  BORDER=$(awk -v w="$W" -v p="$PERCENT" 'BEGIN{printf("%d", (w*p/100)+0.5)}')

  NEW_W=$(( W + 2*BORDER ))
  NEW_H=$(( H + 2*BORDER ))

  BASENAME="$(basename "$IMG")"
  OUTFILE="$OUT/$BASENAME"

  # Pad canvas to new size with white background
  # Note: padToHeightWidth expects HEIGHT then WIDTH
  sips --padToHeightWidth "$NEW_H" "$NEW_W" --padColor FFFFFF "$IMG" --out "$OUTFILE" >/dev/null

  echo "Bordered: $BASENAME  (W×H ${W}×${H} -> ${NEW_W}×${NEW_H}, border ${BORDER}px)"
done < <(find "$FOLDER" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.tif' -o -iname '*.tiff' -o -iname '*.heic' \) -print0)

echo "Done. Output in: $OUT"