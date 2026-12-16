"""Generate report figures from real retrieval runs (not synthetic)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from clip import CLIP

root = Path(__file__).resolve().parent
out = root / 'report' / 'figs'
out.mkdir(parents=True, exist_ok=True)
model = CLIP()
with (root / 'demo_data/cases.json').open(encoding='utf-8') as f:
    demo = json.load(f)
gallery = demo['gallery']
images = np.concatenate([model.encode_image(root / 'demo_data' / row['image']) for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])

# Figure 0: cosine-similarity matrix for the 10 demo pairs
scores_all = model.similarity(images, texts)
fig, ax = plt.subplots(figsize=(8, 6.5), layout='constrained')
im = ax.imshow(scores_all, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(gallery))); ax.set_yticks(range(len(gallery)))
ax.set_xticklabels([f"T{i+1}" for i in range(len(gallery))])
ax.set_yticklabels([f"I{i+1}" for i in range(len(gallery))])
ax.set_xlabel('Text candidates (caption + headline)')
ax.set_ylabel('Image candidates')
ax.set_title('CLIP cosine similarity on 10 demo pairs (image row i vs text column j)')
for i in range(len(gallery)):
    for j in range(len(gallery)):
        ax.text(j, i, f'{scores_all[i, j]:.2f}', ha='center', va='center',
                fontsize=8, color='black' if abs(scores_all[i, j]) < 0.6 else 'white')
fig.colorbar(im, ax=ax, label='Cosine similarity')
fig.savefig(out / 'similarity_matrix.png', dpi=160)
plt.close(fig)
print('SAVED similarity_matrix.png')

# Figure 1: gallery overview with thumbnails and short headlines
fig, axes = plt.subplots(2, 5, figsize=(15, 6.5), layout='constrained')
for i, (ax, row) in enumerate(zip(axes.ravel(), gallery)):
    img = Image.open(root / 'demo_data' / row['image']).convert('RGB')
    ax.imshow(img)
    headline = ' '.join(row['headline'].split())[:44]
    ax.set_title(f'I{i+1}: {headline}', fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('Demo gallery: 10 image-text pairs (I1-I10)', fontsize=13)
fig.savefig(out / 'gallery_overview.png', dpi=160)
plt.close(fig)
print('SAVED gallery_overview.png')

# Figure 2: text-to-image query using an actual gallery caption+headline (self-match)
qi = 4
query = gallery[qi]['text']
scores = model.similarity(images, texts[qi:qi+1])[:, 0]
top = int(model.rank(scores)[0])
fig, ax = plt.subplots(figsize=(7, 5.5), layout='constrained')
img = Image.open(root / 'demo_data' / gallery[top]['image']).convert('RGB')
ax.imshow(img)
ax.set_title(f'Text query = gallery pair T{qi+1}\nTop-1 = I{top+1}, score={float(scores[top]):.4f}\n'
             + ' '.join(gallery[qi]['headline'].split())[:60], fontsize=11)
ax.set_xticks([]); ax.set_yticks([])
fig.savefig(out / 'text_query_result.png', dpi=160)
plt.close(fig)
print('SAVED text_query_result.png', 'query T', qi+1, 'top I', top+1, 'score', float(scores[top]))

# Figure 3: image-to-text query result
scores_i = model.similarity(images[qi:qi+1], texts)[0]
top_i = int(model.rank(scores_i)[0])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
axes[0].imshow(Image.open(root / 'demo_data' / gallery[qi]['image']).convert('RGB'))
axes[0].set_title(f'Query image I{qi+1}', fontsize=11)
axes[0].set_xticks([]); axes[0].set_yticks([])
caption = ' '.join(gallery[top_i]['caption'].split())
headline = ' '.join(gallery[top_i]['headline'].split())
axes[1].axis('off')
axes[1].text(0.05, 0.85, f'Top-1 text = T{top_i+1}', fontsize=13, transform=axes[1].transAxes)
axes[1].text(0.05, 0.65, f'Score = {float(scores_i[top_i]):.4f}', fontsize=12, transform=axes[1].transAxes)
axes[1].text(0.05, 0.48, 'Caption:', fontsize=11, weight='bold', transform=axes[1].transAxes)
axes[1].text(0.05, 0.38, caption[:95], fontsize=9, wrap=True, transform=axes[1].transAxes)
axes[1].text(0.05, 0.20, 'Headline:', fontsize=11, weight='bold', transform=axes[1].transAxes)
axes[1].text(0.05, 0.10, headline[:95], fontsize=9, wrap=True, transform=axes[1].transAxes)
fig.suptitle('Image-to-text retrieval result', fontsize=13)
fig.savefig(out / 'image_query_result.png', dpi=160)
plt.close(fig)
print('SAVED image_query_result.png', 'query I', qi+1, 'top T', top_i+1, 'score', float(scores_i[top_i]))
