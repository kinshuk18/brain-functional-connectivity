#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/anatomical/brain_extraction
OUT_DIR=preprocessed/anatomical/tissue_segmentation

echo "Starting tissue segmentation for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"
    fast -t 1 -n 3 -H 0.1 -I 4 -l 20.0 \
         -o "$OUT_DIR/${subid}" \
         "$IN_DIR/${subid}_brain.nii.gz"
    echo "  ✓ Done: $subid"
done

echo "=== STEP 2 COMPLETE ==="
