#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/smoothing
OUT_DIR=preprocessed/functional/bandpass_filtering
TR=2.0

# 0.01-0.08 Hz bandpass (matching MCI pipeline)
# hp_sigma = 1/(2 * TR * 0.01) = 25
# lp_sigma = 1/(2 * TR * 0.08) = 3.125

echo "Starting bandpass filtering for all subjects..."
echo "TR=${TR}s | Highpass=0.01Hz | Lowpass=0.08Hz"
echo ""

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    fslmaths "$IN_DIR/${subid}_func_smooth.nii.gz" \
             -bptf 25 3.125 \
             "$OUT_DIR/${subid}_func_filtered.nii.gz"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 10 COMPLETE ==="
ls -lh $OUT_DIR/*_func_filtered.nii.gz | head -5
