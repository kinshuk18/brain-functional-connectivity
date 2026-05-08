#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/anatomical/brain_extraction
OUT_DIR=preprocessed/anatomical/mni_registration
MNI=$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz

echo "Starting MNI registration for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"
    flirt -in "$IN_DIR/${subid}_brain.nii.gz" \
          -ref "$MNI" \
          -out "$OUT_DIR/${subid}_brain_MNI.nii.gz" \
          -omat "$OUT_DIR/${subid}_anat2mni.mat" \
          -dof 12 \
          -cost corratio
    echo "  ✓ Done: $subid"
done

echo "=== STEP 3 COMPLETE ==="
