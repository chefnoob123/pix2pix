"""
Flask web application for the pix2pix demo.

Endpoints:
  GET  /              – Demo UI
  POST /predict       – JSON {image_b64: "<base64 PNG>"} → {result_b64: "<base64 PNG>"}
  GET  /health        – Health check
  GET  /samples       – List pre-generated samples
  GET  /sample/<name> – Serve a sample image
"""

from model import UNetGenerator
import base64
import io
import os
import json
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from flask import Flask, request, jsonify, send_file, send_from_directory

# Add src to path
import sys
sys.path.insert(0, '/app/src')

app = Flask(__name__, static_folder='/app/web/static')

# ── Load model at startup ─────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = os.getenv('MODEL_PATH', '/outputs/generator_final.pth')
SAMPLES_DIR = Path('/outputs/samples')

generator = None


def load_model():
    global generator
    if not Path(MODEL_PATH).exists():
        print(f"[Web] WARNING: No model found at {MODEL_PATH}. "
              f"Run training first or mount a pre-trained checkpoint.")
        return False

    generator = UNetGenerator(in_channels=3, out_channels=3, ngf=64).to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(state, dict) and 'G_state' in state:
        generator.load_state_dict(state['G_state'])
    else:
        generator.load_state_dict(state)
    generator.eval()
    print(f"[Web] Model loaded from {MODEL_PATH} on {DEVICE}")
    return True


def preprocess(pil_img: Image.Image) -> torch.Tensor:
    """Resize to 256×256 and normalise to [-1, 1]."""
    transform = T.Compose([
        T.Resize((256, 256), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return transform(pil_img).unsqueeze(0).to(DEVICE)


def postprocess(tensor: torch.Tensor) -> Image.Image:
    """Map [-1, 1] tensor to PIL image."""
    img = (tensor.squeeze(0).cpu().clamp(-1, 1) + 1.0) / 2.0
    img = img.permute(1, 2, 0).numpy()
    img = (img * 255).astype('uint8')
    return Image.fromarray(img)


def tensor_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_file('/app/web/index.html')


@app.route('/health')
def health():
    if generator is None:
        load_model()
    return jsonify({
        'status': 'ok',
        'model_loaded': generator is not None,
        'device': str(DEVICE),
        'model_path': MODEL_PATH,
    })


@app.route('/predict', methods=['POST'])
def predict():
    if generator is None:
        load_model()
    if generator is None:
        return jsonify({'error': 'Model not loaded. Run training first.'}), 503

    data = request.get_json()
    if not data or 'image_b64' not in data:
        return jsonify({'error': 'Missing image_b64 field'}), 400

    try:
        img_bytes = base64.b64decode(data['image_b64'])
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    except Exception as e:
        return jsonify({'error': f'Invalid image: {e}'}), 400

    # Inference
    with torch.no_grad():
        input_t = preprocess(pil_img)
        output_t = generator(input_t)

    result_img = postprocess(output_t)
    input_resized = pil_img.resize((256, 256))

    # Return both input (resized) and output for display
    return jsonify({
        'input_b64':  tensor_to_b64(input_resized),
        'result_b64': tensor_to_b64(result_img),
        'device': str(DEVICE),
    })


@app.route('/samples')
def list_samples():
    if not SAMPLES_DIR.exists():
        return jsonify({'samples': []})
    files = sorted(SAMPLES_DIR.glob('*.png'))[-20:]  # last 20
    return jsonify({'samples': [f.name for f in files]})


@app.route('/sample/<filename>')
def get_sample(filename):
    return send_from_directory(str(SAMPLES_DIR), filename)


@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('/app/web/static', filename)


if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=False)
