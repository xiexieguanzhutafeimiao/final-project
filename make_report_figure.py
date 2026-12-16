"""Generate the report figure: cosine-similarity matrix for the 10 demo pairs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from clip import CLIP

root = Path(__file__).resolve().parent
model = CLIP()
with (root / 'demo_data/cases.json').open(encoding='utf-8') as f:
    demo = json.load(f)
gallery = demo['gallery']
images = np.concatenate([model.encode_image(root / 'demo_data' / row['image']) for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])
scores = model.similarity(images, texts)

fig, ax = plt.subplots(figsize=(8, 6.5), layout='constrained')
im = ax.imshow(scores, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(gallery)))
ax.set_yticks(range(len(gallery)))
ax.set_xticklabels([f"T{i+1}" for i in range(len(gallery))])
ax.set_yticklabels([f"I{i+1}" for i in range(len(gallery))])
ax.set_xlabel('Text candidates (caption + headline)')
ax.set_ylabel('Image candidates')
ax.set_title('CLIP cosine similarity on 10 demo pairs (T2I: image row i vs text column j)')
for i in range(len(gallery)):
    for j in range(len(gallery)):
        ax.text(j, i, f'{scores[i, j]:.2f}', ha='center', va='center',
                fontsize=8, color='black' if abs(scores[i, j]) < 0.6 else 'white')
fig.colorbar(im, ax=ax, label='Cosine similarity')
out = root / 'demo_data' / 'similarity_matrix.png'
fig.savefig(out, dpi=160)
plt.close(fig)
print('SAVED', out.name)
print('diagonal mean:', float(np.diag(scores).mean()))
print('off-diagonal mean:', float((scores.sum() - np.diag(scores).sum()) / (scores.size - scores.shape[0])))
