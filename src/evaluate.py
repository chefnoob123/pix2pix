"""
Inference and Evaluation script for pix2pix.

How classification metrics apply to image generation
------------------------------------------------------
Pixel values are continuous [0,1]. To use classification metrics we
binarize the per-pixel absolute error:

    error_map  = |real_pixel - fake_pixel|          (per channel, [0,1])
    prediction = 1  if error < threshold  else 0    ("correct" pixel)
    ground_truth = 1 always                         (every pixel should match)

This lets us compute:
  - Accuracy  : fraction of pixels the generator got "right"
  - Precision : of all pixels marked correct, how many truly are
  - Recall    : of all truly-correct pixels, how many were marked correct
  - F1 Score  : harmonic mean of Precision and Recall
  - Confusion Matrix : TP / FP / FN / TN counts aggregated over all images

A threshold of 0.1 means a pixel is "correct" if the generator's value
is within 10% of the real value — reasonable for natural images.

An HTML report is saved to /outputs/eval_report.html for easy presentation.
"""

import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image
import base64
import io

from model import UNetGenerator
from dataset import MapsDataset


def binarize(real: np.ndarray, fake: np.ndarray, threshold: float = 0.1):
    error = np.abs(real.flatten() - fake.flatten())
    y_pred = (error < threshold).astype(np.int32)
    y_true = np.ones_like(y_pred)
    return y_true, y_pred


def compute_confusion(y_true, y_pred):
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    return TP, FP, FN, TN


def compute_metrics(y_true, y_pred):
    TP, FP, FN, TN = compute_confusion(y_true, y_pred)
    total = TP + FP + FN + TN
    accuracy = (TP + TN) / total if total > 0 else 0.0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2*precision*recall / (precision+recall) \
        if (precision+recall) > 0 else 0.0
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
            'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN}


def tensor_to_b64(t):
    arr = (t.permute(1, 2, 0).numpy()*255).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def save_html_report(results, avg, out_path):
    gallery = ""
    for r in results:
        gallery += f"""
        <div class="img-row">
          <div class="img-block"><div class="lbl">INPUT (Map)</div>
            <img src="data:image/png;base64,{r['input_b64']}"/></div>
          <div class="arr">→</div>
          <div class="img-block"><div class="lbl">GENERATED</div>
            <img src="data:image/png;base64,{r['fake_b64']}"/></div>
          <div class="arr">vs</div>
          <div class="img-block"><div class="lbl">GROUND TRUTH</div>
            <img src="data:image/png;base64,{r['real_b64']}"/></div>
          <div class="mini">
            Acc&nbsp;<b>{r['accuracy']:.3f}</b><br>
            Pre&nbsp;<b>{r['precision']:.3f}</b><br>
            F1&nbsp;&nbsp;<b>{r['f1']:.3f}</b>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"/>
<title>Pix2Pix Evaluation Report</title>
<style>
  body{{font-family:Arial,sans-serif;background:#0f0f17;color:#e0e0f0;margin:0;padding:2rem}}
  h1{{color:#6c8fff;border-bottom:2px solid #6c8fff;padding-bottom:.5rem}}
  h2{{color:#a0b4ff;margin-top:2rem}}
  .cards{{display:flex;gap:1rem;flex-wrap:wrap;margin:1.5rem 0}}
  .card{{background:#1a1a2e;border:1px solid #2a2a50;border-radius:10px;
         padding:1.25rem 1.75rem;min-width:160px;text-align:center}}
  .card .val{{font-size:2.2rem;font-weight:bold;color:#6cffb3}}
  .card .lbl{{font-size:.8rem;color:#8888aa;margin-top:.2rem}}
  .card .desc{{font-size:.7rem;color:#666688;margin-top:.4rem}}
  table{{border-collapse:collapse;margin:1rem 0}}
  th,td{{border:1px solid #444;padding:.6rem 1.4rem;text-align:center}}
  th{{background:#1a1a2e;color:#a0b4ff}}
  .tp{{background:#1a3a2a;color:#6cffb3;font-weight:bold}}
  .fn{{background:#3a1a1a;color:#ff8888;font-weight:bold}}
  .fp,.tn{{background:#1a1a2e;color:#555577}}
  .note{{font-size:.75rem;color:#666688;margin:.5rem 0 1.5rem}}
  .img-row{{display:flex;align-items:center;gap:1rem;background:#13131f;
            border:1px solid #2a2a40;border-radius:10px;padding:1rem;margin-bottom:.75rem}}
  .img-block{{text-align:center}}
  .img-block img{{width:180px;height:180px;object-fit:cover;border-radius:6px;display:block}}
  .lbl{{font-size:.62rem;color:#8888aa;margin-bottom:.3rem;letter-spacing:.05em}}
  .arr{{font-size:1.4rem;color:#6c8fff;padding:0 .4rem}}
  .mini{{margin-left:auto;background:#1a1a2e;border-radius:8px;
         padding:.75rem 1rem;font-size:.8rem;line-height:2;white-space:nowrap}}
  .tip{{background:#1a1a2e;border-left:3px solid #6c8fff;
        padding:.75rem 1rem;border-radius:0 8px 8px 0;font-size:.8rem;
        color:#aaaacc;margin:1rem 0}}
</style></head><body>
<h1>🧪 Pix2Pix Evaluation Report</h1>
<p style="color:#8888aa">Samples evaluated: {len(results)} &nbsp;|&nbsp; Pixel threshold: {avg['threshold']}</p>

<div class="tip"><b>How these metrics work:</b> Each pixel's absolute error between the
generated and real image is computed. A pixel is <b>Correct (1)</b> if error &lt; {avg['threshold']}
(within {int(avg['threshold']*100)}% of true value), else <b>Wrong (0)</b>.
Since every pixel <em>should</em> match, ground truth is always 1 — so FP and TN are always 0.</div>

<h2>📊 Summary Metrics</h2>
<div class="cards">
  <div class="card"><div class="val">{avg['accuracy']:.1%}</div>
    <div class="lbl">Accuracy</div><div class="desc">Pixels correctly<br>generated</div></div>
  <div class="card"><div class="val">{avg['precision']:.1%}</div>
    <div class="lbl">Precision</div><div class="desc">Predicted correct<br>that truly are</div></div>
  <div class="card"><div class="val">{avg['recall']:.1%}</div>
    <div class="lbl">Recall</div><div class="desc">True correct pixels<br>that were found</div></div>
  <div class="card"><div class="val">{avg['f1']:.1%}</div>
    <div class="lbl">F1 Score</div><div class="desc">Harmonic mean of<br>Pre &amp; Recall</div></div>
</div>

<h2>🔲 Confusion Matrix (all pixels, all images)</h2>
<table>
  <tr><th></th><th>Predicted Correct</th><th>Predicted Wrong</th></tr>
  <tr><th>Actually Correct</th>
    <td class="tp">TP = {avg['TP']:,}</td>
    <td class="fn">FN = {avg['FN']:,}</td></tr>
  <tr><th>Actually Wrong</th>
    <td class="fp">FP = {avg['FP']:,}</td>
    <td class="tn">TN = {avg['TN']:,}</td></tr>
</table>
<p class="note">TP = pixels within threshold ✓ &nbsp;|&nbsp; FN = generator error pixels ✗
&nbsp;|&nbsp; FP/TN = 0 because y_true is always 1</p>

<h2>🖼 Sample Results</h2>
{gallery}
</body></html>"""

    with open(out_path, 'w') as f:
        f.write(html)
    print(f"[Eval] HTML report → {out_path}")


def evaluate(opt):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Eval] Device: {device} | Threshold: {opt.threshold}")

    G = UNetGenerator(in_channels=3, out_channels=3, ngf=64).to(device)
    ckpt = torch.load(opt.checkpoint, map_location=device)
    G.load_state_dict(ckpt['G_state'] if isinstance(
        ckpt, dict) and 'G_state' in ckpt else ckpt)
    G.eval()
    print(f"[Eval] Loaded: {opt.checkpoint}")

    ds = MapsDataset(opt.data_root, split=opt.split,
                     direction=opt.direction, img_size=opt.img_size)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)

    out_dir = Path(opt.output_dir) / f'eval_{opt.split}'
    out_dir.mkdir(parents=True, exist_ok=True)

    def denorm(t): return (t + 1.0) / 2.0
    all_m = []
    report_imgs = []
    total_TP = total_FP = total_FN = total_TN = 0

    print(f"[Eval] Running on {len(ds)} images...\n")
    with torch.no_grad():
        for i, batch in enumerate(loader):
            rA = denorm(batch['A'].to(device)).squeeze(0).cpu()
            rB = denorm(batch['B'].to(device)).squeeze(0).cpu()
            fB = denorm(G(batch['A'].to(device))).squeeze(0).cpu()

            y_true, y_pred = binarize(rB.numpy(), fB.numpy(), opt.threshold)
            m = compute_metrics(y_true, y_pred)
            all_m.append(m)
            total_TP += m['TP']
            total_FP += m['FP']
            total_FN += m['FN']
            total_TN += m['TN']

            print(f"  [{i+1:03d}/{len(ds)}]  "
                  f"Acc={m['accuracy']:.3f}  Pre={m['precision']:.3f}  "
                  f"Rec={m['recall']:.3f}  F1={m['f1']:.3f}")

            if i < opt.save_n:
                save_image(torch.cat([rA, fB, rB], dim=-1),
                           out_dir / f'result_{i:04d}.png')
            if i < opt.report_n:
                report_imgs.append({
                    'input_b64': tensor_to_b64(rA),
                    'fake_b64':  tensor_to_b64(fB),
                    'real_b64':  tensor_to_b64(rB),
                    **m
                })

    total = total_TP + total_FP + total_FN + total_TN
    agg_acc = (total_TP + total_TN) / total if total > 0 else 0
    agg_pre = total_TP / \
        (total_TP + total_FP) if (total_TP+total_FP) > 0 else 0
    agg_rec = total_TP / \
        (total_TP + total_FN) if (total_TP+total_FN) > 0 else 0
    agg_f1 = 2*agg_pre*agg_rec / \
        (agg_pre+agg_rec) if (agg_pre+agg_rec) > 0 else 0

    print(f"\n{'='*52}")
    print(f"  RESULTS  (threshold={opt.threshold})")
    print(f"{'='*52}")
    print(f"  Accuracy   : {agg_acc:.4f}  ({agg_acc:.1%})")
    print(f"  Precision  : {agg_pre:.4f}  ({agg_pre:.1%})")
    print(f"  Recall     : {agg_rec:.4f}  ({agg_rec:.1%})")
    print(f"  F1 Score   : {agg_f1:.4f}  ({agg_f1:.1%})")
    print(f"{'─'*52}")
    print(f"  TP (correct pixels) : {total_TP:>14,}")
    print(f"  FN (error pixels)   : {total_FN:>14,}")
    print(f"  FP                  : {total_FP:>14,}  (always 0)")
    print(f"  TN                  : {total_TN:>14,}  (always 0)")
    print(f"{'='*52}")

    results_file = Path(opt.output_dir) / 'metrics.txt'
    with open(results_file, 'w') as f:
        f.write(f"Accuracy  : {agg_acc:.4f}\n")
        f.write(f"Precision : {agg_pre:.4f}\n")
        f.write(f"Recall    : {agg_rec:.4f}\n")
        f.write(f"F1 Score  : {agg_f1:.4f}\n")
        f.write(f"TP={total_TP} FP={total_FP} FN={total_FN} TN={total_TN}\n")
    print(f"\n[Eval] metrics.txt → {results_file}")

    save_html_report(report_imgs,
                     {'accuracy': agg_acc, 'precision': agg_pre, 'recall': agg_rec,
                      'f1': agg_f1, 'TP': total_TP, 'FP': total_FP, 'FN': total_FN,
                      'TN': total_TN, 'threshold': opt.threshold},
                     Path(opt.output_dir) / 'eval_report.html')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',  default='/data/maps')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--direction',  default='map2sat')
    p.add_argument('--img_size',   type=int,   default=256)
    p.add_argument('--split',                  default='val')
    p.add_argument('--output_dir',             default='/outputs')
    p.add_argument('--save_n',     type=int,   default=20)
    p.add_argument('--report_n',   type=int,   default=10)
    p.add_argument('--threshold',  type=float, default=0.1)
    opt = p.parse_args()
    evaluate(opt)
