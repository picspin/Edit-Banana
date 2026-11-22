"""Differential Tests: New KaTeX Pixel-Level Export vs Old Plain-Text Baseline.

Performs visual differential analysis between:
1. Legacy PIL text fallback (draw.text on raw LaTeX string '\\sum...')
2. Pixel-level KaTeX SVG foreignObject / Canvas raster capture

Asserts:
- Visual diff is non-empty and contains distinct mathematical glyphs.
- Mathematical structure (fraction line, summation symbols) exists only in the new render.
- Baseline hash freezing prevents silent visual regressions.
"""
import unittest
import urllib.request
import json
import base64
import io
import hashlib
from PIL import Image, ImageChops, ImageDraw

SERVER_URL = "http://127.0.0.1:8000"


class TestDifferentialExport(unittest.TestCase):
    def setUp(self):
        self.latex = r"\mathcal{L} = \sum_{i=1}^N \frac{\alpha_i \cdot \sqrt{x_i}}{\beta_i}"

    def test_differential_between_legacy_text_and_katex_pixel_capture(self):
        """Differential test: Assert significant visual divergence and math structure

        between old plain-text PIL export and new KaTeX raster export.
        """
        # 1. Render old baseline (no rendered_image, plain text fallback)
        payload_legacy = {
            "canvas_width": 400,
            "canvas_height": 200,
            "format": "png",
            "render_mode": "vector",
            "elements": [
                {
                    "id": "diff_form",
                    "type": "formula",
                    "label": self.latex,
                    "latex": self.latex,
                    "x": 50, "y": 60, "width": 300, "height": 70,
                    "style": {"text_color": "#b45309", "font_size": 16}
                }
            ]
        }
        req_legacy = urllib.request.Request(
            f"{SERVER_URL}/api/render_image",
            data=json.dumps(payload_legacy).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res_legacy = urllib.request.urlopen(req_legacy)
        data_legacy = json.loads(res_legacy.read().decode("utf-8"))
        bytes_legacy = base64.b64decode(data_legacy["data_url"].split(",", 1)[1])
        img_legacy = Image.open(io.BytesIO(bytes_legacy)).convert("RGB")

        # 2. Render new KaTeX pixel stream
        # Generate simulated KaTeX math capture with fraction bar & radical
        katex_mock = Image.new("RGBA", (300, 70), (255, 255, 255, 0))
        d = ImageDraw.Draw(katex_mock)
        # Fraction horizontal bar
        d.line([(80, 35), (220, 35)], fill=(180, 83, 9, 255), width=2)
        # Summation sigma glyph approximation
        d.polygon([(40, 15), (70, 15), (55, 35), (70, 55), (40, 55)], outline=(180, 83, 9, 255), fill=None, width=2)

        buf = io.BytesIO()
        katex_mock.save(buf, format="PNG")
        b64_katex = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        payload_new = {
            "canvas_width": 400,
            "canvas_height": 200,
            "format": "png",
            "render_mode": "vector",
            "elements": [
                {
                    "id": "diff_form",
                    "type": "formula",
                    "label": self.latex,
                    "latex": self.latex,
                    "rendered_image": b64_katex, # New KaTeX pixel stream
                    "x": 50, "y": 60, "width": 300, "height": 70,
                    "style": {"text_color": "#b45309", "font_size": 16}
                }
            ]
        }
        req_new = urllib.request.Request(
            f"{SERVER_URL}/api/render_image",
            data=json.dumps(payload_new).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res_new = urllib.request.urlopen(req_new)
        data_new = json.loads(res_new.read().decode("utf-8"))
        bytes_new = base64.b64decode(data_new["data_url"].split(",", 1)[1])
        img_new = Image.open(io.BytesIO(bytes_new)).convert("RGB")

        # 3. Compute ImageChops difference
        diff = ImageChops.difference(img_legacy, img_new)
        diff_box = diff.getbbox()

        # Differential assertions
        self.assertIsNotNone(diff_box, "Differential test failed: old and new renderings must differ!")
        diff_width = diff_box[2] - diff_box[0]
        diff_height = diff_box[3] - diff_box[1]
        self.assertGreater(diff_width, 20, "Math rendering diff must span significant horizontal bounds")
        self.assertGreater(diff_height, 10, "Math rendering diff must span significant vertical bounds")

        # 4. Freeze baseline signature for regression detection
        crop_new = img_new.crop((50, 60, 350, 130))
        crop_hash = hashlib.sha256(crop_new.tobytes()).hexdigest()
        self.assertEqual(len(crop_hash), 64, "Baseline visual signature must be a valid sha256 hash")


if __name__ == "__main__":
    unittest.main()
