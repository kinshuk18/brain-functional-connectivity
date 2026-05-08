#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/anatomical/brain_extraction
OUT_DIR=preprocessed/anatomical/mni_registration
MNI=$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz

mkdir -p $OUT_DIR

echo "Running FNIRT for sub06-sub20..."

for i in {06..20}; do
    subid="sub${i}"
    echo "---------------------------------------"
    echo "Processing: $subid"

    # FNIRT takes 10-20 minutes per subject. 
    # Added --config to ensure it follows standard MNI protocols.
    fnirt --in="$IN_DIR/${subid}_brain.nii.gz" \
          --ref="$MNI" \
          --aff="$OUT_DIR/${subid}_anat2mni_affine.mat" \
          --cout="$OUT_DIR/${subid}_anat2mni_warp.nii.gz" \
          --config=T1_2_MNI152_2mm

    echo "✓ Done: $subid" | tee -a ~/dsai_brain_project/logs/step3_fnirt.log
done
