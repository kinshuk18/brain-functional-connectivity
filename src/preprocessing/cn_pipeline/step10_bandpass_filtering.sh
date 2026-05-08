#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/smoothing
OUT_DIR=preprocessed/functional/bandpass_filtering

# TR = 2 seconds (change if different)
TR=2.0

# 0.01–0.1 Hz bandpass (standard resting state)
# hp_sigma = 1/(2 * TR * hp_freq) = 1/(2*2*0.01) = 25
# lp_sigma = 1/(2 * TR * lp_freq) = 1/(2*2*0.1)  = 2.5

echo "Starting bandpass filtering for all subjects..."
echo "TR=${TR}s | Highpass=0.01Hz | Lowpass=0.1Hz"
echo ""

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    fslmaths "$IN_DIR/${subid}_func_smooth.nii.gz" \
             -bptf 25 2.5 \
             "$OUT_DIR/${subid}_func_filtered.nii.gz"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 10 COMPLETE ==="
ls -lh $OUT_DIR/*.nii.gz | head -5
