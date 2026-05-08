#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/mni_normalization
SEG_DIR=preprocessed/anatomical/tissue_segmentation
ANAT_MNI=preprocessed/anatomical/mni_registration
MC_DIR=preprocessed/functional/motion_correction
OUT_DIR=preprocessed/functional/nuisance_regression
MNI_2mm=$FSLDIR/data/standard/MNI152_T1_2mm_brain.nii.gz

echo "Starting nuisance regression for all subjects..."

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    # Step A: Resample WM and CSF masks into MNI 2mm space
    flirt -in "$SEG_DIR/${subid}_pve_2.nii.gz" \
          -ref "$MNI_2mm" \
          -out "$OUT_DIR/${subid}_wm_MNI.nii.gz" \
          -applyxfm -init "$ANAT_MNI/${subid}_anat2mni.mat" \
          -interp nearestneighbour

    flirt -in "$SEG_DIR/${subid}_pve_0.nii.gz" \
          -ref "$MNI_2mm" \
          -out "$OUT_DIR/${subid}_csf_MNI.nii.gz" \
          -applyxfm -init "$ANAT_MNI/${subid}_anat2mni.mat" \
          -interp nearestneighbour

    # Step B: Extract WM and CSF signals
    fslmeants -i "$IN_DIR/${subid}_func_MNI.nii.gz" \
              -m "$OUT_DIR/${subid}_wm_MNI.nii.gz" \
              -o "$OUT_DIR/${subid}_wm_signal.txt"

    fslmeants -i "$IN_DIR/${subid}_func_MNI.nii.gz" \
              -m "$OUT_DIR/${subid}_csf_MNI.nii.gz" \
              -o "$OUT_DIR/${subid}_csf_signal.txt"

    # Step C: Combine WM + CSF + 6 motion params
    paste "$OUT_DIR/${subid}_wm_signal.txt" \
          "$OUT_DIR/${subid}_csf_signal.txt" \
          "$MC_DIR/${subid}_func_mc.nii.gz.par" \
          > "$OUT_DIR/${subid}_nuisance.txt"

    # Step D: Regress out nuisance signals
    fsl_glm -i "$IN_DIR/${subid}_func_MNI.nii.gz" \
            -d "$OUT_DIR/${subid}_nuisance.txt" \
            --out_res="$OUT_DIR/${subid}_func_clean.nii.gz"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 8 COMPLETE ==="
ls -lh $OUT_DIR/*_func_clean.nii.gz | head -5
