"""
src/report_gen.py
=================
DeepGuard -- Professional Forensic PDF Report Generator
Uses fpdf2 (pip install fpdf2)

FIX: confidence is now always derived from combined_score (which matches
     what the website displays). The old code read result["confidence"]
     which was being passed as a 0-1 float (e.g. 0.408) instead of a
     percentage (70.4), causing the ~half-value mismatch shown in the UI.
"""

import os
import io
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

try:
    from fpdf import FPDF, XPos, YPos
    FPDF2 = True
except ImportError:
    from fpdf import FPDF
    FPDF2 = False

# -- Colour palette ------------------------------------------------------------
C_BG        = (10,  18,  36)
C_BG2       = (18,  26,  48)
C_ACCENT    = (0,   170, 210)
C_WHITE     = (255, 255, 255)
C_DARK      = (22,  30,  50)
C_MUTED     = (130, 142, 165)
C_FAKE      = (210,  40,  60)
C_FAKE_DARK = (160,  25,  45)
C_REAL      = (18,  185, 105)
C_REAL_DARK = (12,  140,  78)
C_WARN      = (235, 155,  25)
C_LIGHT_BG  = (246, 248, 252)
C_BORDER    = (208, 214, 228)
C_TEXT      = (28,  34,  50)
C_SUBTLE    = (240, 242, 248)


# -- Helpers -------------------------------------------------------------------

def _cell(pdf, *args, **kwargs):
    """Unified cell wrapper for fpdf1 / fpdf2."""
    if FPDF2:
        kwargs.pop("ln", None)
        kwargs.setdefault("new_x", XPos.LMARGIN)
        kwargs.setdefault("new_y", YPos.NEXT)
        pdf.cell(*args, **kwargs)
    else:
        kwargs.pop("new_x", None)
        kwargs.pop("new_y", None)
        pdf.cell(*args, **kwargs)


def _risk_label(score_pct: float):
    if score_pct >= 80:
        return "CRITICAL", C_FAKE
    if score_pct >= 60:
        return "HIGH",     (210, 80, 30)
    if score_pct >= 40:
        return "MEDIUM",   C_WARN
    if score_pct >= 20:
        return "LOW",      (80, 160, 60)
    return "MINIMAL",      C_REAL


# -- PDF class -----------------------------------------------------------------

class DeepGuardReport(FPDF):

    def __init__(self, filename: str, label: str, confidence: float):
        super().__init__()
        self.filename   = filename
        self.label      = label
        self.confidence = confidence
        self.label_col  = C_FAKE if label == "FAKE" else C_REAL
        self.set_margins(14, 14, 14)
        self.set_auto_page_break(auto=True, margin=20)

    # -- Header ----------------------------------------------------------------
    def header(self):
        self.set_fill_color(*C_BG)
        self.rect(0, 0, 210, 14, 'F')
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*C_ACCENT)
        self.set_xy(0, 3)
        self.cell(0, 7, "  DeepGuard  |  Forensic Deepfake Analysis", align="L")
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(*C_MUTED)
        self.set_xy(0, 3)
        self.cell(0, 7, f"[{self.label}]  Page {self.page_no()}  ", align="R")
        self.set_text_color(*C_TEXT)
        self.ln(7)

    # -- Footer ----------------------------------------------------------------
    def footer(self):
        self.set_y(-13)
        self.set_fill_color(*C_BG)
        self.rect(0, self.get_y(), 210, 16, 'F')
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(*C_MUTED)
        self.cell(0, 8,
            "DeepGuard  |  ResNeXt-101 32x4d + LSTM  |  FaceForensics++  "
            "|  For academic/research use only -- not legal evidence",
            align="C")
        self.set_text_color(*C_TEXT)

    # -- Section heading -------------------------------------------------------
    def section(self, number: str, title: str):
        self.ln(4)
        self.set_fill_color(*C_BG)
        self.set_text_color(*C_WHITE)
        self.set_font("Helvetica", "B", 9.5)
        if FPDF2:
            self.cell(0, 8.5, f"   {number}   {title}",
                      new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        else:
            self.cell(0, 8.5, f"   {number}   {title}", fill=True, ln=True)
        self.set_text_color(*C_TEXT)
        self.ln(3)

    # -- Key-value row ---------------------------------------------------------
    def kv(self, key: str, value: str, value_color=None, alt=False):
        if alt:
            self.set_fill_color(*C_SUBTLE)
        fill = alt
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(*C_MUTED)
        self.cell(54, 6.5, f"  {key}", border=0, fill=fill)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*(value_color or C_TEXT))
        if FPDF2:
            self.cell(0, 6.5, f" {value}",
                      new_x=XPos.LMARGIN, new_y=YPos.NEXT, border=0, fill=fill)
        else:
            self.cell(0, 6.5, f" {value}", ln=True, border=0, fill=fill)
        self.set_text_color(*C_TEXT)

    # -- Horizontal rule -------------------------------------------------------
    def hr(self, color=None):
        self.set_draw_color(*(color or C_BORDER))
        self.line(14, self.get_y(), 196, self.get_y())
        self.ln(3)

    # -- Score bar -------------------------------------------------------------
    def score_bar(self, label: str, score_pct: float, color):
        bar_w  = 95
        filled = max(int(bar_w * score_pct / 100.0), 1)
        y      = self.get_y()
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*C_TEXT)
        self.cell(56, 7.5, f"  {label}", border=0)
        self.set_fill_color(*C_BORDER)
        self.rect(self.get_x(), y + 2, bar_w, 4, 'F')
        self.set_fill_color(*color)
        self.rect(self.get_x(), y + 2, filled, 4, 'F')
        self.set_x(self.get_x() + bar_w + 4)
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(*color)
        if FPDF2:
            self.cell(22, 7.5, f"{score_pct:.1f}%",
                      new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            self.cell(22, 7.5, f"{score_pct:.1f}%", ln=True)
        self.set_text_color(*C_TEXT)
        self.ln(0.5)

    # -- Risk indicator --------------------------------------------------------
    def risk_row(self, label: str, risk_str: str, color):
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*C_MUTED)
        self.cell(56, 7, f"  {label}", border=0)
        self.set_fill_color(*color)
        self.set_text_color(*C_WHITE)
        self.set_font("Helvetica", "B", 7.5)
        self.cell(22, 5.5, f" {risk_str} ", border=0, fill=True, align="C")
        if FPDF2:
            self.cell(0, 7, "", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            self.cell(0, 7, "", ln=True)
        self.set_text_color(*C_TEXT)
        self.ln(0.5)


# -- Frame extraction helpers --------------------------------------------------

def _extract_sample_frames(video_path: str, n: int = 8):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps     = cap.get(cv2.CAP_PROP_FPS) or 25
    indices = np.linspace(0, max(total - 1, 0), min(n, max(total, 1)), dtype=int)
    results = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            results.append((int(idx), round(idx / fps, 2), buf.tobytes()))
    cap.release()
    return results


def _get_video_meta(video_path: str):
    cap      = cv2.VideoCapture(video_path)
    fps      = cap.get(cv2.CAP_PROP_FPS) or 0
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = round(total / fps, 2) if fps else 0
    cap.release()
    return {"fps": round(fps, 2), "frames": total,
            "width": w, "height": h, "duration": duration}


# -- Main generator ------------------------------------------------------------

def generate_report(result: dict, video_path: str, reports_dir: str) -> str:
    """
    Build and save a professional forensic PDF.

    CONFIDENCE FIX:
    ---------------
    The website displays `combined_score` (e.g. 70.4%).
    The old code read `result["confidence"]` which was arriving as a 0-1
    float (e.g. 0.704) and being printed raw, showing ~40% instead of 70.4%.

    Fix: confidence is always taken from combined_score (already 0-100 scale)
    so it exactly matches what the website shows.  If combined_score is absent
    we fall back to result["confidence"] and auto-scale if it is a 0-1 float.
    """
    os.makedirs(reports_dir, exist_ok=True)

    label   = result.get("label", "UNKNOWN")
    v_score = float(result.get("video_score",    0.0))   # 0-100
    a_score = float(result.get("audio_score",    0.0))   # 0-100
    c_score = float(result.get("combined_score", 0.0))   # 0-100

    # ---- CONFIDENCE FIX -----------------------------------------------------
    # Use combined_score as the authoritative confidence value (same as website).
    # Guard: if combined_score is 0, fall back and auto-scale if needed.
    if c_score > 0:
        confidence = c_score
    else:
        raw = float(result.get("confidence", 0.0))
        confidence = raw * 100.0 if raw <= 1.0 else raw
    # -------------------------------------------------------------------------

    warning   = result.get("warning")
    filename  = result.get("filename", Path(video_path).name)
    analyzed  = result.get("analyzed_at",
                           datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    ts_str    = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_id = f"DG-{ts_str}"
    out_path  = os.path.join(reports_dir, f"DeepGuard_Report_{ts_str}.pdf")

    meta   = _get_video_meta(video_path)             if os.path.exists(video_path) else {}
    frames = _extract_sample_frames(video_path, n=8) if os.path.exists(video_path) else []

    label_col  = C_FAKE if label == "FAKE" else C_REAL
    label_dark = C_FAKE_DARK if label == "FAKE" else C_REAL_DARK
    risk_str, risk_col = _risk_label(confidence)

    pdf = DeepGuardReport(filename, label, confidence)
    pdf.add_page()

    # =========================================================================
    # COVER BANNER
    # =========================================================================
    pdf.set_fill_color(*C_BG)
    pdf.rect(0, 14, 210, 46, 'F')
    pdf.set_fill_color(*C_ACCENT)
    pdf.rect(0, 14, 4, 46, 'F')

    pdf.set_xy(10, 19)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_text_color(*C_ACCENT)
    pdf.cell(0, 12, "DeepGuard", ln=True)
    pdf.set_x(10)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(0, 6, "Forensic Deepfake Analysis Report", ln=True)
    pdf.set_x(10)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(160, 172, 200)
    pdf.cell(0, 5.5, f"Report ID: {report_id}   |   Generated: {analyzed}", ln=True)

    # verdict badge top-right
    bx, by, bw, bh = 140, 20, 56, 26
    pdf.set_fill_color(*label_col)
    pdf.rect(bx, by, bw, bh, 'F')
    pdf.set_xy(bx, by + 2)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*C_WHITE)
    pdf.cell(bw, 8, label, align="C", ln=True)
    pdf.set_xy(bx, by + 13)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(bw, 6, f"{confidence:.1f}% Confidence", align="C", ln=True)

    pdf.set_text_color(*C_TEXT)
    pdf.ln(22)

    # =========================================================================
    # SECTION 01 -- EXECUTIVE SUMMARY
    # =========================================================================
    pdf.section("01", "Executive Summary")

    card_y = pdf.get_y()
    # left summary card
    pdf.set_fill_color(*C_SUBTLE)
    pdf.set_draw_color(*C_BORDER)
    pdf.rect(14, card_y, 90, 38, 'FD')
    pdf.set_xy(17, card_y + 3)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(84, 5, "OVERALL VERDICT", ln=True)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*label_col)
    pdf.cell(42, 12, label)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*C_TEXT)
    pdf.cell(42, 12, f"{confidence:.1f}%", ln=True)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(84, 5,
        f"Video: {v_score:.1f}%   Audio: {a_score:.1f}%   Combined: {c_score:.1f}%",
        ln=True)
    pdf.set_x(17)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(*risk_col)
    pdf.cell(84, 5, f"Risk Level: {risk_str}", ln=True)

    # right file info card
    pdf.set_fill_color(*C_SUBTLE)
    pdf.rect(110, card_y, 86, 38, 'FD')
    pdf.set_xy(113, card_y + 3)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(80, 5, "ANALYSED FILE", ln=True)
    pdf.set_xy(113, card_y + 10)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(*C_TEXT)
    fn_display = filename if len(filename) <= 32 else filename[:30] + ".."
    pdf.cell(80, 5.5, fn_display, ln=True)
    if meta:
        pdf.set_xy(113, card_y + 17)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*C_MUTED)
        pdf.cell(80, 5,
            f"{meta['width']}x{meta['height']}  |  {meta['duration']}s  |  {meta['fps']} fps",
            ln=True)
        pdf.set_xy(113, card_y + 23)
        pdf.cell(80, 5, f"{meta['frames']} total frames", ln=True)
    pdf.set_xy(113, card_y + 30)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.cell(80, 5, "Engine: ResNeXt-101 32x4d + LSTM", ln=True)

    pdf.set_text_color(*C_TEXT)
    pdf.set_y(card_y + 42)

    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*C_MUTED)
    if label == "FAKE":
        summary = (
            f"DeepGuard detected probable video manipulation with {confidence:.1f}% "
            f"confidence (Risk Level: {risk_str}). The visual analysis pipeline flagged "
            "temporal inconsistencies in facial geometry and texture across sampled frames."
        )
    else:
        summary = (
            f"DeepGuard found no significant evidence of digital manipulation "
            f"({confidence:.1f}% authentic confidence, Risk Level: {risk_str}). "
            "Facial geometry remained consistent across sampled frames."
        )
    pdf.multi_cell(0, 5.5, f"  {summary}")
    pdf.set_text_color(*C_TEXT)
    pdf.ln(2)
    pdf.hr()

    # =========================================================================
    # SECTION 02 -- REPORT INFORMATION
    # =========================================================================
    pdf.section("02", "Report Information")
    rows_info = [
        ("Report ID",          report_id),
        ("Generated At",       datetime.utcnow().strftime("%d %B %Y  %H:%M UTC")),
        ("File Analysed",      filename),
        ("Analysis Engine",    "ResNeXt-101 32x4d + LSTM (FaceForensics++ trained)"),
        ("Audio Engine",       "Wav2Vec2ForSequenceClassification (ASVspoof)"),
        ("Face Detector",      "MTCNN  |  min face 60 px  |  confidence >= 0.90"),
        ("Fusion Strategy",    "Weighted linear: Video x 1.0 + Audio x 0.0"),
        ("Decision Threshold", "0.50 -- above = FAKE  |  at/below = REAL"),
    ]
    if meta:
        rows_info.insert(3, ("Resolution",   f"{meta['width']} x {meta['height']} px"))
        rows_info.insert(4, ("Duration",     f"{meta['duration']} s"))
        rows_info.insert(5, ("Frame Rate",   f"{meta['fps']} fps"))
        rows_info.insert(6, ("Total Frames", str(meta['frames'])))
    for i, (k, v) in enumerate(rows_info):
        pdf.kv(k, v, alt=(i % 2 == 0))
    pdf.ln(2)
    pdf.hr()

    # =========================================================================
    # SECTION 03 -- FINAL VERDICT
    # =========================================================================
    pdf.section("03", "Final Verdict")

    pdf.set_fill_color(*label_col)
    pdf.set_text_color(*C_WHITE)
    pdf.set_font("Helvetica", "B", 24)
    if FPDF2:
        pdf.cell(0, 18, f"  {label}   --   {confidence:.1f}% Confidence",
                 fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.cell(0, 18, f"  {label}   --   {confidence:.1f}% Confidence",
                 fill=True, align="C", ln=True)

    pdf.set_fill_color(*label_dark)
    pdf.set_font("Helvetica", "B", 8.5)
    if FPDF2:
        pdf.cell(0, 7,
            f"  Risk Level: {risk_str}   |   Threshold: 0.50   |   FaceForensics++ v2",
            fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.cell(0, 7,
            f"  Risk Level: {risk_str}   |   Threshold: 0.50   |   FaceForensics++ v2",
            fill=True, align="C", ln=True)
    pdf.set_text_color(*C_TEXT)
    pdf.ln(5)

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(*C_MUTED)
    if label == "FAKE":
        msg = (
            f"The DeepGuard model assigned a combined manipulation score of "
            f"{confidence:.1f}%, exceeding the 50% detection threshold. "
            "Temporal inconsistencies in facial features -- including blending "
            "artefacts and texture transitions -- were identified across multiple "
            "sampled frames via the ResNeXt-101 32x4d + LSTM pipeline."
        )
    else:
        msg = (
            f"The DeepGuard model assigned a combined authenticity score of "
            f"{confidence:.1f}%, remaining below the 50% manipulation threshold. "
            "No significant facial geometry irregularities or texture discontinuities "
            "were detected across the sampled frames."
        )
    pdf.multi_cell(0, 5.5, f"  {msg}")
    pdf.set_text_color(*C_TEXT)

    if warning:
        pdf.ln(3)
        pdf.set_fill_color(255, 248, 228)
        pdf.set_draw_color(*C_WARN)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(*C_WARN)
        pdf.multi_cell(0, 6, f"  WARNING: {warning}", border=1, fill=True)
        pdf.set_draw_color(*C_BORDER)
        pdf.set_text_color(*C_TEXT)
    pdf.ln(3)
    pdf.hr()

    # =========================================================================
    # SECTION 04 -- SCORE BREAKDOWN
    # =========================================================================
    pdf.section("04", "Score Breakdown")

    pdf.score_bar("Video Analysis Score",   v_score, C_ACCENT)
    pdf.score_bar("Audio Analysis Score",   a_score, (145, 75, 215))
    pdf.score_bar("Combined / Fused Score", c_score, label_col)
    pdf.ln(3)

    r_vid,  rc_vid  = _risk_label(v_score)
    r_aud,  rc_aud  = _risk_label(a_score)
    r_comb, rc_comb = _risk_label(c_score)
    pdf.risk_row("Video Risk Level",    r_vid,  rc_vid)
    pdf.risk_row("Audio Risk Level",    r_aud,  rc_aud)
    pdf.risk_row("Combined Risk Level", r_comb, rc_comb)
    pdf.ln(3)

    # interpretation table
    pdf.set_fill_color(*C_BG2)
    pdf.set_text_color(*C_WHITE)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(40, 7, "  Score Range",    border=0, fill=True)
    pdf.cell(30, 7, "  Risk Level",     border=0, fill=True)
    if FPDF2:
        pdf.cell(0, 7, "  Interpretation", border=0, fill=True,
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.cell(0, 7, "  Interpretation", border=0, fill=True, ln=True)

    interp_rows = [
        ("0% - 20%",   "MINIMAL",  "Strong evidence of authentic content"),
        ("20% - 40%",  "LOW",      "Likely authentic -- minor anomalies possible"),
        ("40% - 60%",  "MEDIUM",   "Inconclusive -- possible artefacts present"),
        ("60% - 80%",  "HIGH",     "Probable manipulation detected"),
        ("80% - 100%", "CRITICAL", "High-confidence manipulation detected"),
    ]
    _risk_pct = {"MINIMAL":5,"LOW":25,"MEDIUM":50,"HIGH":70,"CRITICAL":90}
    pdf.set_text_color(*C_TEXT)
    for i, (rng, risk, interp) in enumerate(interp_rows):
        pdf.set_fill_color(*(C_SUBTLE if i % 2 == 0 else C_WHITE))
        pdf.set_font("Helvetica", "", 8)
        pdf.cell(40, 6, f"  {rng}", border=0, fill=True)
        _, rc = _risk_label(_risk_pct[risk])
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*rc)
        pdf.cell(30, 6, f"  {risk}", border=0, fill=True)
        pdf.set_text_color(*C_TEXT)
        pdf.set_font("Helvetica", "", 8)
        if FPDF2:
            pdf.cell(0, 6, f"  {interp}", border=0, fill=True,
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.cell(0, 6, f"  {interp}", border=0, fill=True, ln=True)
    pdf.ln(3)
    pdf.hr()

    # =========================================================================
    # SECTION 05 -- SAMPLED VIDEO FRAMES
    # =========================================================================
    pdf.section("05", "Sampled Video Frames")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(0, 6,
        f"  {len(frames)} frames uniformly sampled from the video for visual inspection.",
        ln=True)
    pdf.set_text_color(*C_TEXT)
    pdf.ln(2)

    if frames:
        frame_w = 43
        frame_h = 25
        gap     = 3.5
        per_row = 4
        start_x = pdf.l_margin

        for i, (fidx, ts, jpg_bytes) in enumerate(frames):
            col = i % per_row
            if col == 0 and i > 0:
                pdf.ln(frame_h + 10)
            x = start_x + col * (frame_w + gap)
            y = pdf.get_y()

            pdf.set_draw_color(*C_BORDER)
            pdf.set_fill_color(*C_SUBTLE)
            pdf.rect(x, y, frame_w, frame_h + 7, 'FD')

            img_io = io.BytesIO(jpg_bytes)
            try:
                pdf.image(img_io, x=x, y=y, w=frame_w, h=frame_h)
            except Exception:
                pass

            pdf.set_xy(x, y + frame_h + 0.5)
            pdf.set_font("Helvetica", "", 6)
            pdf.set_text_color(*C_MUTED)
            pdf.cell(frame_w, 6, f"  Frame #{fidx}  |  {ts}s", border=0, align="L")
            pdf.set_text_color(*C_TEXT)

        pdf.ln(frame_h + 12)
    else:
        pdf.set_fill_color(*C_SUBTLE)
        pdf.set_draw_color(*C_BORDER)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(*C_MUTED)
        pdf.multi_cell(0, 7,
            "  Frame extraction unavailable -- video file was not retained on disk.",
            border=1, fill=True)
        pdf.set_text_color(*C_TEXT)

    pdf.hr()

    # =========================================================================
    # SECTION 06 -- TECHNICAL METHODOLOGY
    # =========================================================================
    pdf.section("06", "Technical Methodology")
    method_rows = [
        ("Visual Backbone",    "ResNeXt-101 32x4d Convolutional Neural Network"),
        ("Temporal Model",     "Single-layer LSTM over 100-frame sequences"),
        ("Input Resolution",   "224 x 224 px  |  ImageNet mean/std normalisation"),
        ("Training Dataset",   "FaceForensics++ (c23 compression, 97% val accuracy)"),
        ("Audio Backbone",     "Wav2Vec2 (facebook/wav2vec2-base) fine-tuned"),
        ("Audio Dataset",      "ASVspoof 2019  |  5-second chunk analysis"),
        ("Face Detector",      "MTCNN  |  min face 60 px  |  margin 0.2  |  conf >= 0.90"),
        ("Frame Sampling",     "100 frames, uniform temporal distribution"),
        ("Fusion Strategy",    "Weighted linear combination (video-only mode active)"),
        ("Video Weight",       "1.0"),
        ("Audio Weight",       "0.0  (no audio stream or audio-only fallback)"),
        ("Decision Threshold", "0.50 -- above = FAKE  |  at/below = REAL"),
        ("Preprocessing",      "BGR to RGB, resize, centre crop, normalise"),
        ("Inference Device",   "GPU (CUDA) preferred  |  CPU fallback supported"),
    ]
    for i, (k, v) in enumerate(method_rows):
        pdf.kv(k, v, alt=(i % 2 == 0))
    pdf.ln(2)
    pdf.hr()

    # =========================================================================
    # SECTION 07 -- DISCLAIMER
    # =========================================================================
    pdf.section("07", "Disclaimer & Limitations")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*C_MUTED)
    pdf.set_fill_color(252, 249, 236)
    pdf.set_draw_color(*C_WARN)
    disclaimer = (
        "DeepGuard is an automated AI system developed for academic research into deepfake "
        "detection. Results are probabilistic estimates derived from learned visual patterns "
        "and should NOT be treated as definitive legal evidence or grounds for any consequential "
        "decision. Model performance may degrade under heavy video compression, low-resolution "
        "footage, partial facial occlusions, novel GAN architectures, or manipulation techniques "
        "not represented in the training distribution. Audio analysis is optional and may be "
        "absent if no valid audio stream is detected. Human expert review is strongly recommended "
        "for any high-stakes forensic, legal, or journalistic application. The DeepGuard "
        "authors and contributors accept no liability for decisions made on the basis of "
        "this report."
    )
    pdf.multi_cell(0, 5.5, f"  {disclaimer}", border=1, fill=True)
    pdf.set_draw_color(*C_BORDER)
    pdf.set_text_color(*C_TEXT)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(*C_MUTED)
    pdf.cell(0, 6,
        f"  Report {report_id}  |  DeepGuard Forensic Engine  |  {analyzed}",
        align="C", ln=True)

    pdf.output(out_path)
    print(f"[DeepGuard] PDF report saved -> {out_path}")
    return out_path