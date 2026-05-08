#!/bin/bash
cd ~/dsai_brain_project

FUNC_MC=preprocessed/functional/motion_correction
COREG=preprocessed/functional/coregistration
ANAT_MNI=preprocessed/anatomical/mni_registration
OUT_DIR=preprocessed/functional/mni_normalization
MNI_2mm=$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz

echo "Rerunning MNI normalization for sub05-sub20..."
echo ""

for i in $(seq -w 5 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # Step 1: combine func2anat + nonlinear warp
    convertwarp --ref="$MNI_2mm" \
                --premat="$COREG/${subid}_func2anat.mat" \
                --warp1="$ANAT_MNI/${subid}_anat2mni_warp.nii.gz" \
                --out="$OUT_DIR/${subid}_func2mni_warp.nii.gz"

    # Step 2: apply to 4D functional
    applywarp --in="$FUNC_MC/${subid}_func_mc.nii.gz" \
              --ref="$MNI_2mm" \
              --warp="$OUT_DIR/${subid}_func2mni_warp.nii.gz" \
              --out="$OUT_DIR/${subid}_func_MNI.nii.gz" \
              --interp=spline

    echo "  ✓ Done: $subid"
done

echo ""
echo "=== RERUN COMPLETE ==="
ls -lh $OUT_DIR/*_func_MNI.nii.gz
