#!/bin/bash
cd ~/dsai_brain_project

FUNC_DIR=nifti/functional
OUT_DIR=preprocessed/functional/brain_extraction

echo "Starting brain extraction for all functional subjects..."

FUNC_FILES=($(ls $FUNC_DIR/*.nii.gz | sort))

for i in "${!FUNC_FILES[@]}"; do
    f="${FUNC_FILES[$i]}"
    subid=$(printf "sub%02d" $((i+1)))
    echo "[$((i+1))/20] Processing: $subid"

    # Step 1: extract middle volume (volume 98 of 197)
    fslroi "$f" "$OUT_DIR/${subid}_func_mid.nii.gz" 98 1

    # Step 2: run BET on middle volume to get mask
    bet "$OUT_DIR/${subid}_func_mid.nii.gz" \
        "$OUT_DIR/${subid}_func_brain.nii.gz" \
        -f 0.3 -n -m

    # Step 3: apply mask to full 4D timeseries
    fslmaths "$f" \
             -mas "$OUT_DIR/${subid}_func_brain_mask.nii.gz" \
             "$OUT_DIR/${subid}_func_bet.nii.gz"

    # Cleanup middle volume
    rm "$OUT_DIR/${subid}_func_mid.nii.gz"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 4 COMPLETE ==="
ls -lh $OUT_DIR/
