import numpy as np
from scipy import ndimage as ndi


def descriptor(images, nuclei, cytoplasm):
    rows = []
    for image, n, c in zip(images, nuclei, cytoplasm):
        values = [np.log1p(n.sum()), np.log1p(c.sum())]
        yy, xx = np.where(n)
        values.extend([np.std(xx), np.std(yy)])
        for channel in image[[0, 2]]:
            for mask in [n, c]:
                a = channel[mask.astype(bool)]
                values.extend([a.mean(), a.std(), *np.quantile(a, [0.1, 0.5, 0.9])])
        rows.append(values)
    return np.asarray(rows, np.float32)


def corrupt(images, n, c, kind, level, which):
    a = images.copy()
    nn = n.copy()
    cc = c.copy()
    for i, k in enumerate(which):
        ch = 0 if k == 0 else 2
        if kind == 'blur':
            a[i, ch] = ndi.gaussian_filter(a[i, ch], 1 if level == 1 else 3)
        elif kind == 'dropout':
            if level == 1:
                a[i, ch, :, ::2] = 0
            else:
                a[i, ch] = 0
        elif kind == 'saturation':
            a[i, ch] = np.clip(a[i, ch] * (2 if level == 1 else 5), 0, 1)
        elif kind == 'occlusion':
            width = 16 if level == 1 else 32
            a[i, ch, 16:16 + width, 16:16 + width] = 0
        elif kind == 'boundary':
            nn[i] = ndi.binary_dilation(n[i], iterations=1 if level == 1 else 3)
            cc[i] = c[i] & ~nn[i]
            if cc[i].sum() < 5:
                cc[i] = c[i]
    return (a, nn, cc)
