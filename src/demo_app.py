"""Web demo: upload a photo (or use the webcam) and see the predicted expression with its Grad-CAM heat map.

    pip install gradio
    python -m src.demo_app --share            # --share prints a public link (handy on Colab)
    python -m src.demo_app --tag aug_cw_ls    # explain a different trained run
"""
import argparse

import gradio as gr

from .predict import Explainer, draw_box, overlay


def build(ex):
    def run(img):
        if img is None:
            return None, None, None, ""
        r = ex(img)
        note = ("Face detected." if r["face_found"] else
                "No face detected: the centre of the image was used. Try a front-facing photo.")
        return draw_box(img, r["box"], r["face_found"]), overlay(r["face"], r["cam"], size=256), r["probs"], note

    with gr.Blocks(title="Explainable Facial Expression Recognition") as demo:
        gr.Markdown(f"## Explainable Facial Expression Recognition\n"
                    f"Upload a photo or use the webcam. The model (`{ex.tag}`) predicts one of seven expressions and "
                    f"Grad-CAM shows which part of the face the prediction relied on (red = most important).")
        with gr.Row():
            inp = gr.Image(type="numpy", sources=["upload", "webcam"], label="Photo")
            box = gr.Image(label="Detected face")
        with gr.Row():
            heat = gr.Image(label="Grad-CAM")
            lab = gr.Label(num_top_classes=7, label="Prediction")
        note = gr.Markdown()
        btn = gr.Button("Explain", variant="primary")
        btn.click(run, inputs=inp, outputs=[box, heat, lab, note])
        inp.change(run, inputs=inp, outputs=[box, heat, lab, note])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="run to use (default: the final model)")
    ap.add_argument("--share", action="store_true", help="create a public link")
    a = ap.parse_args()
    build(Explainer(a.tag)).launch(share=a.share)


if __name__ == "__main__":
    main()
