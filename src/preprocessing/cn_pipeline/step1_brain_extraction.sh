#!/bin/bash
cd ~/dsai_brain_project

ANAT_DIR=nifti/anatomical
OUT_DIR=preprocessed/anatomical/brain_extraction

echo "Starting brain extraction for all subjects..."
FILES=($(ls $ANAT_DIR/*.nii.gz | sort))

for i in "${!FILES[@]}"; do
    f="${FILES[$i]}"
    subid=$(printf "sub%02d" $((i+1)))
    echo "[$((i+1))/20] Processing: $subid"
    bet "$f" "$OUT_DIR/${subid}_brain.nii.gz" -f 0.5 -R -m
    echo "  ✓ Done: $subid"
done

echo "=== STEP 1 COMPLETE ==="
