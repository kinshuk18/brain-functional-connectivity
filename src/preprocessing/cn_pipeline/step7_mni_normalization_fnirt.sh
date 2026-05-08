#!/bin/bash
cd ~/dsai_brain_project

FUNC_MC=preprocessed/functional/motion_correction
COREG=preprocessed/functional/coregistration
ANAT_MNI=preprocessed/anatomical/mni_registration
OUT_DIR=preprocessed/functional/mni_normalization
MNI_2mm=$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz

echo "Starting MNI normalization (applywarp) for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # Combine func2anat (linear) + anat2mni (nonlinear warp)
    convertwarp --ref="$MNI_2mm" \
                --premat="$COREG/${subid}_func2anat.mat" \
                --warp1="$ANAT_MNI/${subid}_anat2mni_warp.nii.gz" \
                --out="$OUT_DIR/${subid}_func2mni_warp.nii.gz"

    # Apply combined warp to 4D functional
    applywarp --in="$FUNC_MC/${subid}_func_mc.nii.gz" \
              --ref="$MNI_2mm" \
              --warp="$OUT_DIR/${subid}_func2mni_warp.nii.gz" \
              --out="$OUT_DIR/${subid}_func_MNI.nii.gz" \
              --interp=spline

    echo "  ✓ Done: $subid"
done

echo "=== STEP 7 COMPLETE ==="
ls -lh $OUT_DIR/*_func_MNI.nii.gz
