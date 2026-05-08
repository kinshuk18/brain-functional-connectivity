#!/bin/bash
cd ~/dsai_brain_project

IN_DIR=preprocessed/functional/bandpass_filtering
OUT_DIR=preprocessed/functional/parcellation
ATLAS=$FSLDIR/data/atlases/HarvardOxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz

echo "Starting atlas parcellation for all subjects..."
echo "Atlas: Harvard-Oxford Cortical (48 regions)"
echo ""

for i in $(seq -w 1 20); do
    subid="sub${i}"
    echo "[$i/20] Processing: $subid"

    fslmeants -i "$IN_DIR/${subid}_func_filtered.nii.gz" \
              --label="$ATLAS" \
              -o "$OUT_DIR/${subid}_parcellation.txt"

    echo "  ✓ Done: $subid"
done

echo "=== STEP 11 COMPLETE ==="
echo ""
echo "Verifying shape (should be 197 x 48):"
for i in 01 05 10 20; do
    result=$(awk 'END {print "rows="NR" cols="NF}' \
             $OUT_DIR/sub${i}_parcellation.txt)
    echo "  sub${i}: $result"
done
