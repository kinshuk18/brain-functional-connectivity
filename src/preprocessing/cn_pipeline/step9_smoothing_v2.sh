#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/nuisance_regression
OUT_DIR=preprocessed/functional/smoothing

echo "Starting spatial smoothing for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    fslmaths "$IN_DIR/${subid}_func_clean.nii.gz" \
             -s 2.548 \
             "$OUT_DIR/${subid}_func_smooth.nii.gz"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 9 COMPLETE ==="
ls -lh $OUT_DIR/*_func_smooth.nii.gz | head -5
