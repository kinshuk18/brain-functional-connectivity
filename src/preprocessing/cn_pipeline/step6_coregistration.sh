#!/bin/bash
cd ~/dsai_brain_project

FUNC_IN=preprocessed/functional/brain_extraction
ANAT_IN=preprocessed/anatomical/brain_extraction
OUT_DIR=preprocessed/functional/coregistration

echo "Starting co-registration for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # Extract middle volume as functional reference
    fslroi "$FUNC_IN/${subid}_func_bet.nii.gz" \
           "$OUT_DIR/${subid}_func_ref.nii.gz" 98 1

    # Register func reference to anatomical (6 DOF = rigid body)
    flirt -in "$OUT_DIR/${subid}_func_ref.nii.gz" \
          -ref "$ANAT_IN/${subid}_brain.nii.gz" \
          -out "$OUT_DIR/${subid}_func2anat.nii.gz" \
          -omat "$OUT_DIR/${subid}_func2anat.mat" \
          -dof 6 -cost corratio

    echo "  ✓ Done: $subid"
done

echo "=== STEP 6 COMPLETE ==="
ls -lh $OUT_DIR/*.mat | head -5
