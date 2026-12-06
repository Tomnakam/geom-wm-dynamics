"""Left-hemisphere surface figures (fsaverage inflated) in the 6-view surfplot layout used for Fig 2B and Fig 4B:
anterior | [lateral, medial / ventral, dorsal] | posterior, all views at one scale, colourbar below, panel letter top left.

The mesh and sulcal depth are read from $FREESURFER_HOME/subjects/fsaverage/surf/lh.{inflated,sulc}.
"""
import io
import os

import numpy as np
import nibabel as nib
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import ndimage
from surfplot import Plot
from brainspace.mesh.mesh_io import read_surface

VIEWS = ("lateral", "medial", "dorsal", "ventral", "anterior", "posterior")


def _fsaverage_lh():
    surf_dir = os.path.join(os.environ["FREESURFER_HOME"], "subjects", "fsaverage", "surf")
    lh = read_surface(os.path.join(surf_dir, "lh.inflated"), itype="fs")
    sulc = nib.freesurfer.read_morph_data(os.path.join(surf_dir, "lh.sulc"))
    _, faces = nib.freesurfer.read_geometry(os.path.join(surf_dir, "lh.inflated"))
    return lh, sulc, faces


def outline_vertices(labels, faces):
    """1 at vertices of faces that span two labels, at least one of them non-zero; 0 elsewhere."""
    lab_f = np.asarray(labels, int)[faces]
    border = (lab_f != lab_f[:, :1]).any(axis=1) & (lab_f > 0).any(axis=1)
    out = np.zeros(int(np.asarray(labels).shape[0]))
    out[np.unique(faces[border])] = 1.0
    return out


def render_lh_6view(values, cmap, vmin, vmax, outline_labels=None, outline_color="white",
                    bg_cmap="binary_r", zero_transparent=False, gap=20, line_px=1):
    """Render per-vertex values on the left hemisphere in 6 views and assemble them; returns an RGB image.
    values: per-vertex values coloured with cmap over vmin..vmax (NaN = not shown, sulcal depth only).
    outline_labels: per-vertex parcel ids (0 = none); their borders are drawn in outline_color. The outline is
    rendered as the thin vertex outline of surfplot and widened by line_px pixels on each side.
    bg_cmap: colour map of the sulcal depth underneath. zero_transparent: passed to surfplot for the values."""
    lh, sulc, faces = _fsaverage_lh()
    outline = None if outline_labels is None else outline_vertices(outline_labels, faces)
    rgb = np.array(mpl.colors.to_rgb(outline_color))
    brighter = rgb.mean() > 0.5          # a light outline brightens pixels, a dark one darkens them

    def render(view, with_outline):
        p = Plot(lh, views=[view], size=(1000, 1000), zoom=1.2, brightness=0.6)
        p.add_layer(sulc, cmap=bg_cmap, cbar=False)
        p.add_layer(values, cmap=cmap, color_range=(vmin, vmax), zero_transparent=zero_transparent, cbar=False)
        if with_outline:
            p.add_layer(outline, cmap=mpl.colors.ListedColormap([outline_color]), color_range=(0, 1), cbar=False)
        f = p.build()
        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=150, pad_inches=0)
        plt.close(f)
        buf.seek(0)
        return plt.imread(buf)[..., :3]

    def trim(img, pad=4):
        nz = np.where((img < 0.99).any(axis=2))
        return img[max(nz[0].min() - pad, 0):nz[0].max() + pad, max(nz[1].min() - pad, 0):nz[1].max() + pad]

    im = {}
    for v in VIEWS:
        a = render(v, False)
        if outline is not None:
            b = render(v, True)
            diff = b.mean(axis=2) - a.mean(axis=2)
            line = (diff > 0.08) if brighter else (-diff > 0.08)     # pixels the thin outline changed
            a = a.copy()
            a[ndimage.binary_dilation(line, iterations=line_px)] = rgb
        im[v] = trim(a)
    im["ventral"] = np.rot90(im["ventral"], 1)                       # long axis horizontal
    im["dorsal"] = np.rot90(im["dorsal"], -1)

    def hcat(a, b):
        h = max(a.shape[0], b.shape[0])
        pad = lambda x: np.pad(x, (((h - x.shape[0]) // 2, h - x.shape[0] - (h - x.shape[0]) // 2), (0, 0), (0, 0)),
                               constant_values=1)
        return np.concatenate([pad(a), np.ones((h, gap, 3)), pad(b)], axis=1)

    def vcat(a, b):
        w = max(a.shape[1], b.shape[1])
        pad = lambda x: np.pad(x, ((0, 0), ((w - x.shape[1]) // 2, w - x.shape[1] - (w - x.shape[1]) // 2), (0, 0)),
                               constant_values=1)
        return np.concatenate([pad(a), np.ones((gap, w, 3)), pad(b)], axis=0)

    mid = vcat(hcat(im["lateral"], im["medial"]), hcat(im["ventral"], im["dorsal"]))
    return hcat(hcat(im["anterior"], mid), im["posterior"])


def canvas_figure(canvas, cmap, vmin, vmax, label, ticks=None, ticklabels=None, panel=None, cb_h=2.25):
    """Figure with the rendered canvas (1 canvas pixel = 1 output pixel at dpi 150) and a horizontal colourbar
    below it. Returns (fig, colourbar axes); save with fig.savefig(path, dpi=150)."""
    H, W = canvas.shape[:2]
    fig = plt.figure(figsize=(W / 150, H / 150 + cb_h))
    ax = fig.add_axes([0, cb_h / (H / 150 + cb_h), 1, 1 - cb_h / (H / 150 + cb_h)])
    ax.imshow(canvas)
    ax.axis("off")
    cax = fig.add_axes([0.35, 0.125, 0.30, 0.045])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=mpl.colors.Normalize(vmin, vmax), orientation="horizontal")
    if ticks is not None:
        cb.set_ticks(ticks)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    cb.set_label(label, fontsize=34)
    cb.ax.tick_params(labelsize=28, length=8, width=2)
    cb.outline.set_visible(False)
    if panel:
        fig.text(0.01, 0.99, str(panel), fontsize=40, va="top", ha="left")
    return fig, cax
