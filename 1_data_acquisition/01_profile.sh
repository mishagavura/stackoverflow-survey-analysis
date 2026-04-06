#!/usr/bin/env bash
set -euo pipefail

RAW="1_data_acquisition/raw/survey_results_public.csv"
OUT="1_data_acquisition/data_profile.txt"

if [ ! -f "$RAW" ]; then
    echo "Error: $RAW not found. Download it from https://survey.stackoverflow.co/"
    exit 1
fi

{
    echo "=== Stack Overflow 2025 Survey - Data Profile ==="
    echo ""

    echo "--- File Info ---"
    file "$RAW"
    ls -lh "$RAW" | awk '{print "Size:", $5}'
    echo ""

    echo "--- Row & Column Count ---"
    LINES=$(wc -l < "$RAW")
    echo "Rows (incl. header): $LINES"
    COLS=$(head -1 "$RAW" | awk -F',' '{print NF}')
    echo "Columns: $COLS"
    echo ""

    echo "--- Column Names ---"
    head -1 "$RAW" | tr ',' '\n' | nl
    echo ""

    echo "--- First 3 Data Rows ---"
    head -4 "$RAW"
    echo ""

    echo "--- Sample Value Counts: MainBranch ---"
    cut -d',' -f1 "$RAW" | tail -n +2 | sort | uniq -c | sort -rn | head -10
    echo ""

    echo "--- Sample Value Counts: Employment ---"
    cut -d',' -f3 "$RAW" | tail -n +2 | sort | uniq -c | sort -rn | head -10
    echo ""

    echo "--- Missing Values (empty fields) in first 1000 rows ---"
    head -1000 "$RAW" | awk -F',' '{for(i=1;i<=NF;i++) if($i=="") empty[i]++} END {for(i in empty) printf "Column %d: %d empty\n", i, empty[i]}' | sort -t: -k2 -rn | head -20

} | tee "$OUT"

echo ""
echo "Profile saved to $OUT"
