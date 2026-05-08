#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/anatomical/brain_extraction
OUT_DIR=preprocessed/anatomical/mni_registration
MNI=$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz
MNI_MASK=$FSLDIR/data/standard/MNI152_T1_1mm_brain_mask.nii.gz

echo "Starting FNIRT nonlinear registration for all subjects..."
echo ""

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # FNIRT using already computed affine mat
    # --iout = registered brain output
    # --cout = warp field coefficients (needed for func normalization)
    fnirt --in="$IN_DIR/${subid}_brain.nii.gz" \
          --ref="$MNI" \
          --aff="$OUT_DIR/${subid}_anat2mni_affine.mat" \
          --cout="$OUT_DIR/${subid}_anat2mni_warp.nii.gz" \
          --iout="$OUT_DIR/${subid}_brain_MNI.nii.gz" \
          --refmask="$MNI_MASK"

    echo "  ✓ Done: $subid"
    echo ""
done

echo "=== STEP 3 FNIRT COMPLETE ==="
ls -lh $OUT_DIR/*_warp.nii.gz | head -5
