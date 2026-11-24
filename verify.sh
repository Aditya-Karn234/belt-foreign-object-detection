
#!/bin/bash
#PBS -N dscgf1-verify
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o /home/jamimamul.10894/coal_gangue_detection_classification/logs/verify.log

set -uo pipefail

DATA_DIR="/home/jamimamul.10894/coal_gangue_detection_classification"
ZIP_FILE="$DATA_DIR/DsCGF-1.zip"
EXTRACT_DIR="$DATA_DIR/DsCGF-1"

cd "$DATA_DIR" || exit 1

echo "Verification started: $(date)"
echo "Host: $(hostname)"

# Check that the archive exists.
if [[ ! -f "$ZIP_FILE" ]]; then
    echo "ERROR: ZIP archive not found: $ZIP_FILE"
    exit 1
fi

# Calculate checksum (for reference or comparison with a trusted checksum).
echo
echo "=== Archive MD5 checksum ==="
md5sum "$ZIP_FILE" || {
    echo "ERROR: Failed to calculate checksum."
    exit 1
}

# Verify ZIP integrity.
echo
echo "=== ZIP integrity test ==="
if unzip -tq "$ZIP_FILE"; then
    echo "PASS: ZIP integrity test succeeded."
else
    echo "FAIL: ZIP integrity test failed."
    exit 1
fi

# Count regular-file entries in the archive.
echo
echo "=== File counts ==="
archive_count=$(unzip -Z1 "$ZIP_FILE" |
    awk 'NF && $0 !~ /\/$/ { n++ } END { print n+0 }') || {
    echo "ERROR: Could not list archive contents."
    exit 1
}

# Count extracted regular files.
if [[ -d "$EXTRACT_DIR" ]]; then
    extracted_count=$(find "$EXTRACT_DIR" -type f | wc -l) || {
        echo "ERROR: Could not count extracted files."
        exit 1
    }
    extracted_count=$(echo "$extracted_count" | tr -d ' ')
else
    extracted_count=0
fi

echo "Files listed in ZIP: $archive_count"
echo "Files found in extraction directory: $extracted_count"

if [[ "$archive_count" -eq "$extracted_count" ]]; then
    echo "RESULT: File counts match."
else
    echo "WARNING: File counts do not match."
fi

echo
echo "Verification finished: $(date)"
