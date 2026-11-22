#!/usr/bin/env bash
set -e

echo "=== [Pre-Commit Smoke] Starting Verification Suite ==="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXEC="${PYTHON_EXEC:-/Users/hilbert/work/editbanana-round2/yolo-orig/venv313/bin/python}"

cd "$REPO_ROOT"

# 1. JavaScript Syntax Validation
echo "1. Checking static/app.js syntax..."
node -c static/app.js
echo "   ✓ JavaScript syntax valid."

# 2. Port 8000 Health Check
echo "2. Checking local server health (port 8000)..."
if ! curl -f -s http://127.0.0.1:8000/health > /dev/null; then
  echo "   ❌ Port 8000 server is not responding! Please ensure server_pa.py is running."
  exit 1
fi
echo "   ✓ Port 8000 server healthy."

# 3. FastSAM / Contour Regression Tests
echo "3. Running detection & contour regression unit tests..."
"$PYTHON_EXEC" -m unittest tests/test_fastsam_detection.py
echo "   ✓ Detection tests passed."

# 4. LaTeX Pixel Export Tests
echo "4. Running LaTeX pixel-level export tests..."
"$PYTHON_EXEC" -m unittest tests/test_latex_pixel_export.py
echo "   ✓ LaTeX pixel export tests passed."

# 5. Property-Based Editing & Export Tests
echo "5. Running property-based editing and export tests..."
"$PYTHON_EXEC" -m unittest tests/test_property_editing_export.py
echo "   ✓ Property tests passed."

# 6. Differential Export Tests
echo "6. Running differential tests (KaTeX pixel vs plain-text baseline)..."
"$PYTHON_EXEC" -m unittest tests/test_differential_export.py
echo "   ✓ Differential tests passed."

echo "=== [Pre-Commit Smoke] ALL VERIFICATION CHECKS PASSED ==="
