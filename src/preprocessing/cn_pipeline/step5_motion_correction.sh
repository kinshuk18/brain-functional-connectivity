#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/brain_extraction
OUT_DIR=preprocessed/functional/motion_correction

echo "Starting motion correction for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    mcflirt -in "$IN_DIR/${subid}_func_bet.nii.gz" \
            -out "$OUT_DIR/${subid}_func_mc.nii.gz" \
            -mats -plots -refvol 98

    echo "  ✓ Done: $subid"
done

echo "=== STEP 5 COMPLETE ==="
ls -lh $OUT_DIR/*.par | head -5
