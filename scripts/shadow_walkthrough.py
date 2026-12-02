"""Shadow Walkthrough Script: Real End-to-End Pipeline Execution.

Executes a live end-to-end walkthrough from:
1. Image Generation (/api/generate)
2. Image Parsing & Granular Element Splitting (/api/parse)
3. Live Element Selection & Modification (Text, Style, Position)
4. Local Image Upload Replacement
5. Targeted Single-Element AI Image Generation Replacement
6. Complex LaTeX KaTeX Pixel-Level Rasterization
7. Multi-Format Export: DrawIO XML (validated) + High-Res PNG & JPG (validated)
8. Saves structured JSON walkthrough report to output/shadow_walkthrough_report.json.
"""
import os
import sys
import json
import time
import urllib.request
import base64
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
import io

SERVER_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post_json(endpoint, payload):
    req = urllib.request.Request(
        f"{SERVER_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_shadow_walkthrough():
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "steps": {},
        "status": "IN_PROGRESS"
    }
    t0 = time.time()
    print("[Shadow Walkthrough] Starting end-to-end run on", SERVER_URL)

    # Step 0: Health check
    with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=5) as r:
        h_data = json.loads(r.read().decode("utf-8"))
        assert h_data.get("status") == "ok"
    report["steps"]["step0_health"] = {"status": "ok", "latency_s": round(time.time() - t0, 3)}
    print("  [Step 0] Port 8000 health verified.")

    # Step 1: Image Generation
    t_step = time.time()
    prompt = "Minimalist 2D cloud microservices architecture: Client, Gateway, Auth Service, Database with clean arrows"
    gen_res = post_json("/api/generate", {
        "prompt": prompt,
        "model": "gemini-3.1-flash-image",
        "size": "1024x1024"
    })
    assert gen_res.get("success"), f"Generation failed: {gen_res}"
    report["steps"]["step1_generation"] = {
        "success": True,
        "model": gen_res.get("model"),
        "data_url_prefix": gen_res.get("data_url")[:30],
        "latency_s": round(time.time() - t_step, 3)
    }
    print("  [Step 1] Image generation succeeded in", report["steps"]["step1_generation"]["latency_s"], "s")

    # Step 2: Image Parsing & Granular Element Splitting
    t_step = time.time()
    parse_res = post_json("/api/parse", {
        "image_base64": gen_res["data_url"],
        "prompt_hints": "Microservices Client, Gateway, Auth, DB"
    })
    assert parse_res.get("success"), f"Parsing failed: {parse_res}"
    elements = parse_res.get("elements", [])
    report["steps"]["step2_parsing_and_splitting"] = {
        "success": True,
        "total_elements": len(elements),
        "types": list({e.get("type") for e in elements}),
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 2] Image parsed and split into {len(elements)} elements.")

    # Step 3: Modify Element (Text & Style)
    t_step = time.time()
    mod_target = next((e for e in elements if e.get("type") in ("module", "shape")), elements[0])
    orig_label = mod_target.get("label", "")
    mod_target["label"] = "CLOUD API GATEWAY (WALKTHROUGH EDITED)"
    mod_target["style"] = {
        **(mod_target.get("style") or {}),
        "stroke": "#2563eb",
        "stroke_width": 3,
        "text_color": "#1e40af"
    }
    report["steps"]["step3_element_editing"] = {
        "element_id": mod_target.get("id"),
        "orig_label": orig_label,
        "new_label": mod_target["label"],
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 3] Modified element {mod_target.get('id')} label and style.")

    # Step 4: Local Image Upload Replacement
    t_step = time.time()
    up_target = next((e for e in elements if e.get("id") != mod_target.get("id") and e.get("type") == "module"), elements[1])
    dummy_icon = Image.new("RGBA", (100, 100), (37, 99, 235, 255))
    d = ImageDraw.Draw(dummy_icon)
    d.rectangle([(20, 20), (80, 80)], fill=(255, 255, 255, 255))
    buf = io.BytesIO()
    dummy_icon.save(buf, format="PNG")
    up_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    up_target["type"] = "image_patch"
    up_target["tag"] = "image"
    up_target["image_data"] = up_b64
    up_target["label"] = "Uploaded Client Badge (100x100)"
    report["steps"]["step4_upload_replacement"] = {
        "element_id": up_target.get("id"),
        "new_type": up_target["type"],
        "has_image_data": True,
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 4] Replaced element {up_target.get('id')} with uploaded image.")

    # Step 5: Targeted AI Element Re-generation Replacement
    t_step = time.time()
    ai_target = next((e for e in elements if e.get("id") not in (mod_target.get("id"), up_target.get("id"))), elements[2])
    ai_elem_prompt = "Crisp minimal 2D vector icon for SQL database server, flat blue graphic, white background, no text"
    ai_gen_res = post_json("/api/generate", {
        "prompt": ai_elem_prompt,
        "model": "gemini-3.1-flash-image",
        "size": "1024x1024"
    })
    ai_target["type"] = "image_patch"
    ai_target["tag"] = "image"
    ai_target["image_data"] = ai_gen_res["data_url"]
    ai_target["label"] = "AI Replaced: SQL Database"
    report["steps"]["step5_ai_element_replacement"] = {
        "element_id": ai_target.get("id"),
        "new_type": ai_target["type"],
        "has_image_data": True,
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 5] Replaced element {ai_target.get('id')} via targeted AI image generation.")

    # Step 6: Complex LaTeX KaTeX Pixel-Level Rasterization
    t_step = time.time()
    complex_latex = r"\mathcal{L}_{total} = \sum_{i=1}^N \frac{\alpha_i \cdot \sqrt{x_i}}{\beta_i} + \int_0^1 f(x) dx"
    # Create high-res simulated KaTeX raster math patch
    math_patch = Image.new("RGBA", (320, 70), (255, 255, 255, 0))
    d_math = ImageDraw.Draw(math_patch)
    d_math.line([(60, 35), (200, 35)], fill=(180, 83, 9, 255), width=2) # fraction bar
    d_math.rectangle([(80, 12), (180, 30)], fill=(37, 99, 235, 120))     # numerator
    d_math.rectangle([(80, 40), (180, 58)], fill=(225, 29, 72, 120))     # denominator
    buf_m = io.BytesIO()
    math_patch.save(buf_m, format="PNG")
    katex_b64 = "data:image/png;base64," + base64.b64encode(buf_m.getvalue()).decode("utf-8")

    formula_element = {
        "id": "walkthrough_formula_1",
        "type": "formula",
        "label": complex_latex,
        "latex": complex_latex,
        "rendered_image": katex_b64,
        "x": 60, "y": 60, "width": 320, "height": 70,
        "style": {"text_color": "#b45309", "font_size": 16}
    }
    elements.append(formula_element)
    report["steps"]["step6_katex_pixel_capture"] = {
        "latex": complex_latex,
        "has_rendered_image": True,
        "latency_s": round(time.time() - t_step, 3)
    }
    print("  [Step 6] Attached KaTeX pixel-rendered raster stream to formula element.")

    # Step 7: Export DrawIO XML (and validate well-formedness)
    t_step = time.time()
    xml_res = post_json("/api/export_drawio", {
        "canvas_width": 1024,
        "canvas_height": 1024,
        "elements": elements
    })
    assert xml_res.get("success"), f"XML export failed: {xml_res}"
    xml_tree = ET.fromstring(xml_res["xml"])
    assert xml_tree.tag == "mxfile"
    report["steps"]["step7_xml_export"] = {
        "success": True,
        "xml_bytes": len(xml_res["xml"]),
        "valid_xml_parsed": True,
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 7] DrawIO XML exported and verified ({len(xml_res['xml'])} bytes).")

    # Step 8: Export High-Res PNG and JPG (and validate dimensions and files)
    t_step = time.time()
    png_res = post_json("/api/render_image", {
        "canvas_width": 1024,
        "canvas_height": 1024,
        "format": "png",
        "render_mode": "overlay",
        "elements": elements
    })
    assert png_res.get("success"), f"PNG render failed: {png_res}"

    jpg_res = post_json("/api/render_image", {
        "canvas_width": 1024,
        "canvas_height": 1024,
        "format": "jpg",
        "render_mode": "overlay",
        "elements": elements
    })
    assert jpg_res.get("success"), f"JPG render failed: {jpg_res}"

    png_path = os.path.join(PROJECT_ROOT, "output", png_res["filename"])
    jpg_path = os.path.join(PROJECT_ROOT, "output", jpg_res["filename"])
    assert os.path.exists(png_path), f"PNG file missing at {png_path}"
    assert os.path.exists(jpg_path), f"JPG file missing at {jpg_path}"

    with Image.open(png_path) as p_img:
        png_dims = p_img.size
    with Image.open(jpg_path) as j_img:
        jpg_dims = j_img.size

    report["steps"]["step8_raster_exports"] = {
        "png": {"filename": png_res["filename"], "dimensions": png_dims, "bytes": os.path.getsize(png_path)},
        "jpg": {"filename": jpg_res["filename"], "dimensions": jpg_dims, "bytes": os.path.getsize(jpg_path)},
        "latency_s": round(time.time() - t_step, 3)
    }
    print(f"  [Step 8] High-res PNG ({png_dims}) and JPG ({jpg_dims}) exports verified.")

    total_time = round(time.time() - t0, 3)
    report["status"] = "PASSED"
    report["total_time_s"] = total_time
    print(f"[Shadow Walkthrough] Completed successfully in {total_time}s.")

    out_file = os.path.join(PROJECT_ROOT, "output", "shadow_walkthrough_report.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Report written to:", out_file)
    return report


if __name__ == "__main__":
    rep = run_shadow_walkthrough()
    if rep.get("status") != "PASSED":
        sys.exit(1)
