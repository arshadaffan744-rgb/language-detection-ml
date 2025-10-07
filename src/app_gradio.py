import argparse
from pathlib import Path
from typing import Tuple

import gradio as gr
import joblib
import numpy as np

from utils import language_name


# Resolve project root so defaults work regardless of CWD (file is in src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "language_model.joblib"


def load_model(model_path: Path):
    return joblib.load(model_path)


def _softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max())
    return e / e.sum()


def predict(text: str, model) -> Tuple[str, str, str]:
    """Return (language_name_markdown, language_code_md, confidence_html)."""
    text = (text or "").strip()
    if not text:
        return "", "", _render_confidence_html(0.0)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
    else:
        # Fallback: decision_function -> pseudo-probability via softmax
        scores = model.decision_function([text])[0]
        if isinstance(scores, (list, tuple)):
            scores = np.asarray(scores)
        proba = _softmax(scores)

    classes = getattr(model, "classes_", None)
    if classes is None:
        label = model.predict([text])[0]
        conf = 0.0
    else:
        idx = int(np.argmax(proba))
        label = classes[idx]
        conf = float(proba[idx])

    name = language_name(str(label))
    name_md = f"<div class='lang-title fade-in'>{name}</div>"
    code_md = f"<span class='badge fade-in'>Code: {label}</span>"
    conf_html = _render_confidence_html(conf)
    return name_md, code_md, conf_html


def _render_confidence_html(conf: float) -> str:
    pct = int(round(conf * 100))
    pct = max(0, min(100, pct))
    return f"""
    <div class="card">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
        <div style="font-weight:700;color:#111827;">Confidence</div>
        <div class="badge" style="background:#ecfdf5;color:#065f46;">{pct}%</div>
      </div>
      <div class="progress"><div style="width:{pct}%"></div></div>
    </div>
    """


EXAMPLES = [
    "Hello, how are you?",           # English
    "Bonjour, comment ça va ?",      # French
    "مرحبا، كيف حالك؟",             # Arabic
    "آپ کیسے ہیں؟"                    # Urdu
]


def main():
    parser = argparse.ArgumentParser(description="Gradio app for language detection")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        # Fall back to default inside project structure
        model_path = DEFAULT_MODEL_PATH
    model = load_model(model_path)

    css_base = """
    /* Base container and components (theme-agnostic) */
    .gradio-container { max-width: 980px !important; }

    /* Animated gradient title */
    .title { font-size: 32px; font-weight: 900; margin: 8px 0 6px 0; background: linear-gradient(90deg,#7c3aed,#2563eb,#06b6d4); -webkit-background-clip: text; background-clip: text; color: transparent; animation: hue 8s linear infinite; }
    @keyframes hue { 0% { filter: hue-rotate(0deg); } 100% { filter: hue-rotate(360deg);} }

    .subtitle { margin-bottom: 18px; font-size: 15px; }

    /* Glassmorphic cards */
    .card { border-radius: 16px; padding: 14px; backdrop-filter: blur(8px); }

    /* Badges */
    .badge { display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:14px; }

    /* Progress bar */
    .progress { height: 14px; border-radius: 999px; overflow: hidden; }
    .progress > div { height: 100%; transition: width 250ms ease; }

    /* Output language name */
    .lang-title { font-size: 26px; font-weight: 900; letter-spacing: 0.3px; }

    /* Primary button */
    .gr-button-primary { border: none !important; color: white !important; font-weight: 700 !important; }
    .gr-button-primary:hover { filter: brightness(1.05) !important; transform: translateY(-1px); transition: all 120ms ease; }

    /* Inputs */
    textarea { border-radius: 14px !important; }

    /* Fade-in animation for outputs */
    .fade-in { animation: fadeIn 300ms ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px);} to { opacity: 1; transform: translateY(0);} }
    """

    THEME_CSS_LIGHT = """
    <style>
      body, html { background: #ffffff !important; color: #0f172a; }
      .gradio-container { background: transparent !important; }
      .subtitle { color: #475569; }
      .card { background: #ffffff; border: 1px solid rgba(226,232,240,0.9); box-shadow: 0 10px 30px rgba(2,6,23,0.06); }
      .badge { background: #eef2ff; color:#1f2937; border:1px solid rgba(0,0,0,0.04); }
      .progress { background: #e5e7eb; border: 1px solid rgba(0,0,0,0.04); }
      .progress > div { background: linear-gradient(90deg, #22d3ee, #6366f1); box-shadow: inset 0 0 6px rgba(0,0,0,0.12); }
      .lang-title { background: linear-gradient(90deg,#0ea5e9,#7c3aed); -webkit-background-clip: text; background-clip: text; color: transparent; }
      .gr-button-primary { background: linear-gradient(90deg,#4f46e5,#06b6d4) !important; box-shadow: 0 8px 20px rgba(79,70,229,0.2) !important; }
      textarea { background: #ffffff !important; color:#0f172a !important; box-shadow: 0 6px 16px rgba(2,6,23,0.04) !important; }
    </style>
    """

    THEME_CSS_DARK = """
    <style>
      body, html { background: #0b1220 !important; color: #e5e7eb; }
      .gradio-container { background: transparent !important; }
      .subtitle { color: #cbd5e1; }
      .card { background: rgba(15,23,42,0.6); border: 1px solid rgba(51,65,85,0.6); box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
      .badge { background: linear-gradient(90deg,#172554,#0f766e); color:#e2e8f0; border:1px solid rgba(255,255,255,0.06); }
      .progress { background: #1f2937; border: 1px solid rgba(255,255,255,0.06); }
      .progress > div { background: linear-gradient(90deg, #22d3ee, #38bdf8); box-shadow: inset 0 0 6px rgba(0,0,0,0.35); }
      .lang-title { background: linear-gradient(90deg,#38bdf8,#8b5cf6); -webkit-background-clip: text; background-clip: text; color: transparent; }
      .gr-button-primary { background: linear-gradient(90deg,#0ea5e9,#6366f1) !important; box-shadow: 0 8px 24px rgba(99,102,241,0.35) !important; }
      textarea { background: rgba(2,6,23,0.65) !important; color:#e5e7eb !important; border-color: rgba(255,255,255,0.06) !important; }
    </style>
    """

    def _theme_css(mode: str) -> str:
        m = (mode or "").lower().strip()
        if m == "dark":
            return """
            <style>
              body, html { background: radial-gradient(1000px 500px at 10% 10%, #0b1220 0%, #0f172a 40%, #0b132b 100%) fixed; }
              .subtitle { color: #cbd5e1; }
              .card { background: rgba(15,23,42,0.6); border: 1px solid rgba(51,65,85,0.6); box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
              .badge { background: linear-gradient(90deg,#172554,#0f766e); color:#e2e8f0; border-color: rgba(255,255,255,0.06); }
              .progress { background: #1f2937; border-color: rgba(255,255,255,0.06); }
              .progress > div { background: linear-gradient(90deg, #22d3ee, #38bdf8); box-shadow: inset 0 0 6px rgba(0,0,0,0.35); }
              .gr-button-primary { background: linear-gradient(90deg,#0ea5e9,#6366f1) !important; box-shadow: 0 8px 24px rgba(99,102,241,0.35) !important; }
              textarea { background: rgba(2,6,23,0.65) !important; color:#e5e7eb !important; border-color: rgba(255,255,255,0.06) !important; }
            </style>
            """
        else:
            # Light overrides (optional, keep minimal since base is light)
            return """
            <style>
              body, html { background: radial-gradient(1200px 600px at 10% 10%, #eef2ff 0%, #f8fafc 40%, #e6fffb 100%) fixed; }
            </style>
            """

    with gr.Blocks(title="🌐 Language Detection App", theme=gr.themes.Glass(), css=css_base) as demo:
        gr.Markdown("""
        <div class="title">🌐 Language Detection App</div>
        <div class="subtitle">Type any text below and find out what language it is instantly!</div>
        """)

        # Theme toggle controls
        with gr.Row():
            gr.Markdown("<div style='font-weight:700;margin:6px 8px 0 2px;'>Theme</div>", elem_id="theme-label")
            theme_choice = gr.Radio(choices=["Light","Dark"], value="Light", show_label=False)
            # Inject initial light theme CSS
            theme_inject = gr.HTML(value=THEME_CSS_LIGHT)

        def apply_theme(mode):
            return THEME_CSS_DARK if (mode or "").lower().startswith("dark") else THEME_CSS_LIGHT

        theme_choice.change(apply_theme, inputs=theme_choice, outputs=theme_inject)

        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                inp = gr.Textbox(
                    label="Input Text",
                    placeholder="Type or paste text here...",
                    lines=6,
                    autofocus=True,
                )
                examples = gr.Examples(
                    examples=EXAMPLES,
                    inputs=inp,
                    label="Examples",
                )
                btn = gr.Button("Detect Language", variant="primary")
            with gr.Column(scale=6):
                name_md = gr.HTML(label="Predicted Language", value="")
                code_md = gr.HTML(label="Language Code", value="")
                conf_html = gr.HTML(label="Confidence", value=_render_confidence_html(0.0))

        def on_click(text):
            return predict(text, model)

        btn.click(on_click, inputs=inp, outputs=[name_md, code_md, conf_html])

        gr.Markdown("""
        <div style="margin-top: 12px; text-align:center; color:#6b7280;">
          Powered by Machine Learning 🌟
        </div>
        """)

    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
