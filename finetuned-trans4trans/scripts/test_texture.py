"""Measure background texture for saved real and sharp test predictions."""
import csv
from functools import lru_cache
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent / 'utils'))
from utils import (canny_edge_density, mean_sobel_gradient, laplacian_variance,
                   mean_local_entropy, fft_high_frequency_energy)

def features(gray, region):
    # Use unmasked rectangular tiles to avoid Fourier artifacts at the silhouette.
    tiles = np.lib.stride_tricks.sliding_window_view(region,(16,16))[::8,::8]
    ys,xs = np.where(tiles.all(axis=(2,3)))
    if len(ys):
        ix = np.linspace(0,len(ys)-1,min(64,len(ys)),dtype=int)
        fft = np.mean([fft_high_frequency_energy(gray[y:y+16,x:x+16])
                       for y,x in zip(8*ys[ix],8*xs[ix])])
    else:
        fft = np.nan
    return dict(canny=canny_edge_density(gray,region),sobel=mean_sobel_gradient(gray,region),
                laplacian=laplacian_variance(gray,region),entropy=mean_local_entropy(gray,region),
                fft=fft,tiles=min(64,len(ys)),pixels=int(region.sum()))


@lru_cache(None)
def images(source):
    return np.load(root / 'cache' / (source + '.npy'), mmap_mode='r')


def measure(row):
    source, index, condition = row
    a = images(source)[int(index)]
    gray = np.asarray(Image.fromarray(a[:, :, :3]).convert('L'))
    dist = cv2.distanceTransform((a[:, :, -1] == 0).astype('uint8'), cv2.DIST_L2, 0)
    return dict(source=source, index=index, condition=condition,
                **features(gray, (dist > 4) & (dist <= 40)))


if __name__ == '__main__':
    with (root / 'results/test_iou.csv').open() as f:
        rows = [(r['source'], r['index'], r['condition']) for r in csv.DictReader(f)
                if r['condition'] in ('real', 'sharp')]
    with (root / 'results/test_texture.csv').open('w') as f:
        for i, row in enumerate(map(measure, rows)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            if i % 500 == 0:
                f.flush()
                print(i, flush=True)
