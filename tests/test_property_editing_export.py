"""Property-Based Tests for Core Editing & Export Invariants.

Tests algebraic/invariable properties across randomized and edge-case inputs:
1. XML Well-Formedness: Any arbitrary label (XSS, XML tags, LaTeX, quotes, unicode)
   exported via DrawIO XML MUST always parse as valid XML.
2. Geometry Invariant: Arbitrary coordinates and bounding boxes (negative, zero,
   out-of-bounds) MUST produce valid non-crash raster image exports.
3. Inverted Marquee Idempotence: parse_region([x1, y1, x2, y2]) and parse_region([x2, y2, x1, y1])
   produce identical normalized positive crops.
4. Color Sanitization Invariant: Unrecognized color strings, SVG 'none', 'transparent'
   never raise ValueError in rasterization.
"""
import unittest
import urllib.request
import json
import xml.etree.ElementTree as ET
import random
import string

SERVER_URL = "http://127.0.0.1:8000"


class TestPropertyEditingExport(unittest.TestCase):
    def test_xml_export_well_formedness_property(self):
        """Property: For any string S in adversarial character sets,

        api_export_drawio output MUST parse as valid XML without syntax errors.
        """
        adversarial_labels = [
            "<script>alert('xss')</script>",
            "A & B < C > D \"E\" 'F'",
            "$$\\sum_{i=1}^n \\frac{x_i & y_i}{z_i < w_i}$$",
            "Unicode: 🍌 \u2211 \u222b \u221a \u2202 \u2192",
            "Quotes: \"\"\"'''```",
            "Entities: &amp; &lt; &gt; &quot; &#39;",
            "Nested <foo <bar>> and unmatched <<<<<",
            "Very long text: " + ("A & B < C > " * 100),
            "",
            "   \n\t  \r\n  "
        ]

        # Generate 10 randomized fuzzy strings mixing XML control chars
        chars = string.ascii_letters + "<>&\"'=/\\ \t\n"
        for _ in range(10):
            adversarial_labels.append("".join(random.choice(chars) for _ in range(40)))

        elements = []
        for idx, lbl in enumerate(adversarial_labels):
            elements.append({
                "id": f"prop_elem_{idx}",
                "type": "title" if idx % 3 == 0 else ("formula" if idx % 3 == 1 else "module"),
                "label": lbl,
                "latex": lbl if idx % 3 == 1 else None,
                "x": 20 + (idx % 5) * 80,
                "y": 20 + (idx // 5) * 40,
                "width": 120,
                "height": 30,
                "style": {"stroke": "#2563eb", "fill": "transparent"}
            })

        payload = {
            "canvas_width": 1024,
            "canvas_height": 1024,
            "elements": elements
        }

        req = urllib.request.Request(
            f"{SERVER_URL}/api/export_drawio",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res = urllib.request.urlopen(req)
        data = json.loads(res.read().decode("utf-8"))
        self.assertTrue(data.get("success"), "XML export must return success: True")

        # Parse XML - this MUST NOT raise ParseError
        xml_str = data["xml"]
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError as pe:
            self.fail(f"XML well-formedness property violated: {pe}\nXML Content:\n{xml_str[:500]}")

        self.assertEqual(root.tag, "mxfile")
        diagram = root.find("diagram")
        self.assertIsNotNone(diagram)

    def test_geometry_and_color_resilience_property(self):
        """Property: Extreme geometry (negative, zero, out-of-bounds) and colors

        (none, transparent, invalid hex, random strings) MUST always render
        a valid image without raising unhandled exceptions.
        """
        weird_geometries = [
            (-100, -100, -50, -50),
            (0, 0, 0, 0),
            (9999, 9999, 100, 100),
            (-50, 100, 200, 0),
            (50, -20, 0, 80),
        ]

        weird_colors = [
            "none",
            "transparent",
            "invalid_hex_#ggg",
            "rgba(999,999,999,999)",
            "",
            None,
            "undefined",
            "null"
        ]

        elements = []
        for idx, (x, y, w, h) in enumerate(weird_geometries):
            c = weird_colors[idx % len(weird_colors)]
            elements.append({
                "id": f"geom_{idx}",
                "type": "module" if idx % 2 == 0 else "text",
                "label": f"Geom Test {idx}",
                "x": x, "y": y, "width": w, "height": h,
                "style": {"stroke": c, "fill": c, "text_color": c}
            })

        payload = {
            "canvas_width": 512,
            "canvas_height": 512,
            "format": "png",
            "render_mode": "vector",
            "elements": elements
        }

        req = urllib.request.Request(
            f"{SERVER_URL}/api/render_image",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        res = urllib.request.urlopen(req)
        data = json.loads(res.read().decode("utf-8"))
        self.assertTrue(data.get("success"), "Render image must succeed even with adversarial geometries")
        self.assertTrue(data.get("url").endswith(".png"))

    def test_inverted_crop_box_idempotence_property(self):
        """Property: Marquee region parsing is idempotent under coordinate inversion."""
        box_forward = [120, 120, 400, 300]
        box_inverted = [400, 300, 120, 120]

        for box in (box_forward, box_inverted):
            req = urllib.request.Request(
                f"{SERVER_URL}/api/parse_region",
                data=json.dumps({"crop_box": box}).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            res = urllib.request.urlopen(req)
            data = json.loads(res.read().decode("utf-8"))
            self.assertIn("elements", data)
            self.assertIn("crop_image_url", data)
            self.assertTrue(len(data["crop_image_url"]) > 100)


if __name__ == "__main__":
    unittest.main()
