"""Downloadable JSON and printable HTML/PDF analysis report generator."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any


def build_json_report(analysis: dict[str, Any]) -> bytes:
    """Return formatted UTF-8 JSON bytes excluding heavy base64 visual blobs."""
    cleaned: dict[str, Any] = {}
    for k, v in analysis.items():
        if k == "visuals_png_b64":
            continue
        if k == "frame_results" and isinstance(v, list):
            cleaned[k] = [
                {fk: fv for fk, fv in item.items() if fk != "thumbnail_b64"}
                for item in v
            ]
        else:
            cleaned[k] = v

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "system": "MediaTrace (ResNet50 + ViT-Tiny + 2D FFT)",
        **cleaned,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def build_html_report(analysis: dict[str, Any]) -> str:
    """Build a self-contained, print-ready HTML forensics analysis report."""
    meta = analysis.get("metadata", {})
    visuals = analysis.get("visuals_png_b64", {})
    caveats = analysis.get("caveats", [])
    frame_results = analysis.get("frame_results") or []
    is_video = analysis.get("media_type") == "video" or meta.get("media_type") == "video"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _img_card(title: str, key: str) -> str:
        b64 = visuals.get(key)
        if not b64:
            return ""
        return (
            f'<div class="card"><h3>{html.escape(title)}</h3>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(title)}" /></div>'
        )

    caveats_html = "".join(f"<li>{html.escape(str(c))}</li>" for c in caveats)
    pred = html.escape(str(analysis.get("prediction", "UNKNOWN")))
    conf_pct = float(analysis.get("confidence", 0.0)) * 100.0
    ai_cal = float(analysis.get("ai_probability_calibrated", 0.0)) * 100.0
    primary_model = html.escape(str(analysis.get("primary_model") or "Option C"))
    scope = str(analysis.get("calibration_scope") or "image estimate")
    score_label = "Provisional model score" if "unvalidated" in scope else "Calibrated chosen-class score"
    secondary = analysis.get("secondary_assessment")
    secondary_html = ""
    if secondary:
        secondary_html = (
            f'<div class="box"><strong>Independent model check:</strong> {html.escape(str(secondary["model"]))} — '
            f'{html.escape(str(secondary["prediction"]))}, raw AI score {float(secondary["ai_probability_raw"])*100:.2f}% '
            f'(threshold {float(secondary["decision_threshold"])*100:.2f}%). '
            + ('Models disagree; treat the result as uncertain.' if secondary['prediction'] != analysis.get('prediction') else '') + '</div>'
        )
    region_rows = "".join(
        f'<tr><td>{html.escape(str(r["name"]))}</td><td>{html.escape(str(r["box"]))}</td><td>{float(r["raw_logit"]):.3f}</td></tr>'
        for r in analysis.get('region_evidence', [])
    )
    region_html = '<div class="box"><strong>Region evidence</strong><table><tr><th>Region</th><th>Source bounds</th><th>Raw logit</th></tr>'+region_rows+'</table></div>' if region_rows else ''

    video_meta_line = ""
    if is_video:
        dur = f"{meta.get('duration_sec')}s" if meta.get("duration_sec") is not None else "N/A"
        fps_str = f"{meta.get('fps')} fps" if meta.get("fps") is not None else "N/A"
        video_meta_line = (
            f"<br/>Frames: {meta.get('sampled_frames')} / {meta.get('total_frames')} "
            f"| {dur} @ {fps_str} | Agg: {html.escape(str(analysis.get('aggregation_method', 'mean_logit')))}"
        )

    frames_table_html = ""
    if frame_results:
        rows = "".join(
            f"<tr>"
            f"<td>#{int(fr['frame_index'])}{' (Rep)' if fr.get('is_representative') else ''}</td>"
            f"<td>{float(fr['timestamp_sec']):.2f}s</td>"
            f"<td>{html.escape(str(fr['prediction']))}</td>"
            f"<td>{float(fr['ai_probability_calibrated']) * 100:.2f}%</td>"
            f"<td>{float(fr['confidence']) * 100:.2f}%</td>"
            f"</tr>"
            for fr in frame_results
        )
        frames_table_html = (
            '<div class="box" style="margin-top: 16px;">'
            "<strong>Sampled Frame Group Breakdown</strong>"
            "<table><thead><tr><th>Frame</th><th>Timestamp</th><th>Verdict</th><th>P(AI) Cal</th><th>Confidence</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    rep_note = (
        f" (Representative Frame #{analysis.get('representative_frame_index')})"
        if is_video and analysis.get("representative_frame_index") is not None
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MediaTrace Analysis Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px; color: #111827; line-height: 1.5; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #4b5563; font-size: 0.9rem; margin-bottom: 20px; }}
  .summary {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }}
  .box {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 12px; background: #f9fafb; }}
  .verdict {{ font-size: 1.35rem; font-weight: 700; color: {"#b91c1c" if pred == "AI-GENERATED" else "#047857"}; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin-top: 16px; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; text-align: center; }}
  .card img {{ max-width: 100%; max-height: 260px; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.88rem; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: 6px 8px; text-align: left; }}
  .caveats {{ margin-top: 20px; padding: 14px; background: #fffbeb; border: 1px solid #fcd34d; border-radius: 8px; }}
  @media print {{ body {{ margin: 12px; }} }}
</style>
</head>
<body>
  <h1>MediaTrace Forensic Report</h1>
  <div class="sub">Generated: {ts} | Mode: {"Video (Group of Frames)" if is_video else "Image"} | Primary model: {primary_model} | Evidence scope: {html.escape(scope)}</div>
  <div class="summary">
    <div class="box"><div>Predicted Verdict</div><div class="verdict">{pred}</div></div>
    <div class="box"><div>{score_label}</div><strong>{conf_pct:.2f}%</strong><br/>AI estimate: {ai_cal:.2f}% (Raw-score threshold: {analysis.get("decision_threshold")})</div>
    <div class="box"><div>{"Video" if is_video else "Image"} Metadata</div>{html.escape(str(meta.get("filename", "")))}<br/>{meta.get("width")}x{meta.get("height")} {html.escape(str(meta.get("format", "")))} ({meta.get("file_size_bytes")} B){video_meta_line}</div>
  </div>
  {secondary_html}
  {region_html}
  {frames_table_html}
  <div class="grid">
    {_img_card(f"Preprocessed Input (224x224){rep_note}", "original_224")}
    {_img_card(f"CNN Grad-CAM (Local Spatial){rep_note}", "cnn_gradcam")}
    {_img_card(f"ViT-Tiny Attention Rollout (Global){rep_note}", "vit_attention")}
    {_img_card(f"2D FFT Log-Magnitude Spectrum{rep_note}", "fft_spectrum")}
    {_img_card(f"1D RAPS Frequency Profile{rep_note}", "raps_profile")}
  </div>
  <div class="caveats">
    <strong>Scientific Limitations & Disclaimers</strong>
    <ul>{caveats_html}</ul>
  </div>
</body>
</html>"""
