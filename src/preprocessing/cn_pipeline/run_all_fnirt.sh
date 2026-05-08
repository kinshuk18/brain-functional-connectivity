#!/bin/bash

# Define paths
BASE_DIR=~/dsai_brain_project
ANAT_DIR=$BASE_DIR/preprocessed/anatomical
OUT_DIR=$ANAT_DIR/mni_registration
MNI_TEMPLATE=$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz
MNI_CONFIG=$FSLDIR/etc/flirtsch/T1_2_MNI152_2mm.cnf # Standard config

mkdir -p $OUT_DIR

# Loop through subjects 02 to 20
for i in {02..20}; do
    SUB="sub${i}"
    echo "--------------------------------------------"
    echo "Processing $SUB ..."
    
    # Define subject specific files (Adjust these names to match your files)
    # Assuming input is the brain-extracted T1 from a previous BET step
    INPUT_BRAIN=$ANAT_DIR/${SUB}/${SUB}_brain.nii.gz
    
    # 1. Linear Registration (FLIRT) - Required as a starting point for FNIRT
    echo "Running FLIRT for $SUB..."
    flirt -in $INPUT_BRAIN \
          -ref $MNI_TEMPLATE \
          -out $OUT_DIR/${SUB}_brain_flirt.nii.gz \
          -omat $OUT_DIR/${SUB}_anat2mni_affine.mat \
          -bins 256 -cost corratio -searchrx -90 90 -searchry -90 90 -searchrz -90 90 -dof 12

    # 2. Non-linear Registration (FNIRT)
    echo "Running FNIRT for $SUB (this takes a while)..."
    fnirt --in=$INPUT_BRAIN \
          --aff=$OUT_DIR/${SUB}_anat2mni_affine.mat \
          --cout=$OUT_DIR/${SUB}_anat2mni_warp \
          --config=T1_2_MNI152_2mm \
          --ref=$MNI_TEMPLATE

    # 3. Apply the warp to get the final brain in MNI space
    echo "Applying Warp for $SUB..."
    applywarp --ref=$MNI_TEMPLATE \
              --in=$INPUT_BRAIN \
              --warp=$OUT_DIR/${SUB}_anat2mni_warp \
              --out=$OUT_DIR/${SUB}_brain_MNI.nii.gz

    echo "✓ Done: $SUB" | tee -a $BASE_DIR/logs/step3_fnirt.log
done
