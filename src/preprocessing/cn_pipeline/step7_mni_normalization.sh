#!/bin/bash
cd ~/dsai_brain_project

FUNC_MC=preprocessed/functional/motion_correction
COREG=preprocessed/functional/coregistration
ANAT_MNI=preprocessed/anatomical/mni_registration
OUT_DIR=preprocessed/functional/mni_normalization
MNI_2mm=$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz

echo "Starting MNI normalization for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # Concatenate func2anat + anat2mni into one transform
    convert_xfm -omat "$OUT_DIR/${subid}_func2mni.mat" \
                -concat "$ANAT_MNI/${subid}_anat2mni.mat" \
                "$COREG/${subid}_func2anat.mat"

    # Apply combined transform to 4D functional
    flirt -in "$FUNC_MC/${subid}_func_mc.nii.gz" \
          -ref "$MNI_2mm" \
          -out "$OUT_DIR/${subid}_func_MNI.nii.gz" \
          -applyxfm -init "$OUT_DIR/${subid}_func2mni.mat"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 7 COMPLETE ==="
ls -lh $OUT_DIR/*.nii.gz | head -5
