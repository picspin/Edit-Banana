"""Tests for LaTeX Pixel-Level Export vs Plain-Text PIL Rendering.

Ensures that complex LaTeX expressions (summations, radicals, fractions, matrices)
are captured via browser-side KaTeX HTML5 Canvas / SVG foreignObject stream
and exported pixel-for-pixel into PNG/JPG, rather than degraded to ASCII text.
"""
import unittest
import urllib.request
import json
import base64
import io
import os
from PIL import Image, ImageChops

SERVER_URL = "http://127.0.0.1:8000"


class TestLatexPixelExport(unittest.TestCase):
    def setUp(self):
        # Sample complex formula with multiple summations, fractions, and square root
        self.complex_latex = r"\mathcal{L}_{total} = \sum_{i=1}^N \frac{\alpha_i \cdot \sqrt{x_i + \epsilon}}{\beta_i} + \begin{pmatrix} a & b \\ c & d \end{pmatrix}"

    def test_backend_accepts_formula_rendered_image_capture(self):
        """Formula elements with browser-captured rendered_image must be composited

        at pixel level rather than falling back to draw.text(raw_latex).
        """
        # Create a mock 120x60 rendered math image (simulating browser-captured KaTeX)
        mock_math = Image.new("RGBA", (160, 60), (255, 255, 255, 0))
        # Draw distinctive visual patterns (fraction line and summation bounds)
        from PIL import ImageDraw
        d = ImageDraw.Draw(mock_math)
        d.line([(10, 30), (150, 30)], fill=(180, 83, 9, 255), width=3) # fraction bar
        d.rectangle([(20, 10), (40, 25)], fill=(37, 99, 235, 255))      # numerator term
        d.rectangle([(20, 35), (40, 50)], fill=(225, 29, 72, 255))      # denominator term

        buf = io.BytesIO()
        mock_math.save(buf, format="PNG")
        b64_math = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        payload = {
            "canvas_width": 400,
            "canvas_height": 200,
            "format": "png",
            "render_mode": "vector",
            "elements": [
                {
                    "id": "form_1",
                    "type": "formula",
                    "label": self.complex_latex,
                    "latex": self.complex_latex,
                    "x": 50,
                    "y": 50,
                    "width": 160,
                    "height": 60,
                    "rendered_image": b64_math, # browser-captured KaTeX pixel stream
                    "style": {"text_color": "#b45309"}
                }
            ]
        }

        req = urllib.request.Request(
            f"{SERVER_URL}/api/render_image",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res = urllib.request.urlopen(req)
        data = json.loads(res.read().decode("utf-8"))
        self.assertTrue(data.get("success"), "Export request should succeed")

        # Download rendered result and inspect pixel content at formula coordinates
        res_bytes = base64.b64decode(data["data_url"].split(",", 1)[1])
        result_img = Image.open(io.BytesIO(res_bytes)).convert("RGB")

        # Crop the formula region
        formula_crop = result_img.crop((50, 50, 210, 110))
        crop_colors = {c[1] for c in (formula_crop.getcolors(maxcolors=65536) or [])}
        # The distinctive numerator blue (37, 99, 235) and fraction bar amber (180, 83, 9)
        # MUST be present in the composited formula image!
        has_fraction_bar = any(c[0] == 180 and c[1] == 83 and c[2] == 9 for c in crop_colors)
        has_numerator = any(c[0] == 37 and c[1] == 99 and c[2] == 235 for c in crop_colors)

        self.assertTrue(has_fraction_bar, "Exported image should composite the pixel-rendered fraction bar")
        self.assertTrue(has_numerator, "Exported image should composite the pixel-rendered numerator")

    def test_render_canvas_capture_endpoint_exists(self):
        """Dedicated endpoint /api/render_canvas_capture must accept direct

        HTML5 Canvas / SVG foreignObject browser export stream.
        """
        # 200x200 canvas capture data
        sample_canvas = Image.new("RGB", (200, 200), (240, 248, 255))
        d = ImageDraw.Draw(sample_canvas) if 'ImageDraw' in locals() else None
        buf = io.BytesIO()
        sample_canvas.save(buf, format="PNG")
        b64_canvas = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        payload = {
            "canvas_image_base64": b64_canvas,
            "canvas_width": 200,
            "canvas_height": 200,
            "format": "png"
        }

        req = urllib.request.Request(
            f"{SERVER_URL}/api/render_canvas_capture",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res = urllib.request.urlopen(req)
        data = json.loads(res.read().decode("utf-8"))
        self.assertTrue(data.get("success"))
        self.assertTrue(data.get("url").endswith(".png"))


if __name__ == "__main__":
    unittest.main()
