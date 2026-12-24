"""Faster implementation of the metrics used in the paper from the qscores/escores runs
(IROF, FaithfulnessCorrelationProb, FaithfulnessEstimateProb, pred_aic, pred_sic), stored as vscores.

Same definitions as before:
- IROF, FTC, FTE subclass the Quantus 0.5.3 metrics and keep their evaluate_instance code line by line.
  The only change is that the perturbed inputs are collected and sent to the model in batches, instead of
  one model call per perturbation. With the same numpy seed, FTC draws the same random subsets.
- AIC and SIC follow saliency.metrics.pic.compute_pic_metric. The blurred images, their entropies and the
  model calls are shared by the two metrics (before, each built its own; they also drew separate random
  masks, now one mask is used for both). The interpolation over the three channels uses one triangulation.
"""
import io
import os
import logging

import numpy as np
import torch
import quantus
from quantus.helpers import utils as qutils, asserts as qasserts
from scipy import interpolate
from PIL import Image
from saliency.metrics import pic

CHUNK = 128   # perturbed images per model call


def _predict(model, xs, y, chunk=CHUNK):
    """model: a Quantus ModelInterface; xs: list of (C,H,W) arrays. Returns predictions for class y."""
    X = np.stack(xs)
    out = [model.predict(X[i:i + chunk])[:, y] for i in range(0, len(X), chunk)]
    return np.concatenate(out).astype(float)


class BFaithfulnessEstimate(quantus.FaithfulnessEstimate):
    def evaluate_instance(self, model, x, y, a):
        a = a.flatten()
        a_indices = np.argsort(-a)
        x_input = model.shape_input(x, x.shape, channel_first=True)
        y_pred = float(model.predict(x_input)[:, y])
        xs, att_sums = [], []
        for i_ix, a_ix in enumerate(a_indices[:: self.features_in_step]):
            a_ix = a_indices[(self.features_in_step * i_ix): (self.features_in_step * (i_ix + 1))]
            xs.append(self.perturb_func(arr=x, indices=a_ix, indexed_axes=self.a_axes))
            att_sums.append(np.sum(a[a_ix]))
        pred_deltas = [float(y_pred - p) for p in _predict(model, xs, y)]
        return self.similarity_func(a=att_sums, b=pred_deltas)


class BFaithfulnessCorrelation(quantus.FaithfulnessCorrelation):
    def evaluate_instance(self, model, x, y, a):
        a = a.flatten()
        x_input = model.shape_input(x, x.shape, channel_first=True)
        y_pred = float(model.predict(x_input)[:, y])
        xs, att_sums = [], []
        for i_ix in range(self.nr_runs):
            a_ix = np.random.choice(a.shape[0], self.subset_size, replace=False)
            xs.append(self.perturb_func(arr=x, indices=a_ix, indexed_axes=self.a_axes))
            att_sums.append(np.sum(a[a_ix]))
        pred_deltas = [float(y_pred - p) for p in _predict(model, xs, y)]
        return self.similarity_func(a=att_sums, b=pred_deltas)


class BIROF(quantus.IROF):
    def evaluate_instance(self, model, x, y, a):
        x_input = model.shape_input(x, x.shape, channel_first=True)
        y_pred = float(model.predict(x_input)[:, y])
        segments = qutils.get_superpixel_segments(
            img=np.moveaxis(x, 0, -1).astype("double"),
            segmentation_method=self.segmentation_method)
        nr_segments = len(np.unique(segments))
        qasserts.assert_nr_segments(nr_segments=nr_segments)
        att_segs = np.zeros(nr_segments)
        for i, s in enumerate(range(nr_segments)):
            att_segs[i] = np.mean(a[:, segments == s])
        s_indices = np.argsort(-att_segs)
        xs = []
        x_prev_perturbed = x
        for i_ix, s_ix in enumerate(s_indices):
            a_ix = np.nonzero((segments == s_ix).flatten())[0]
            x_perturbed = self.perturb_func(arr=x_prev_perturbed, indices=a_ix, indexed_axes=self.a_axes)
            xs.append(x_perturbed)
            x_prev_perturbed = x_perturbed
        preds = [float(p / y_pred) for p in _predict(model, xs, y)]
        return len(preds) - qutils.calculate_auc(np.array(preds))


# ---------------------------------------------------------------- AIC / SIC

PIC_THRESHOLDS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.13, 0.21, 0.34, 0.5, 0.75]
PIC_FAIL = -10000.0     # same marker as Metrics.get_pic_auc


def create_blurred_image(full_img, pixel_mask):
    """pic.create_blurred_image (method='linear') with one triangulation for all channels."""
    data_type = full_img.dtype
    pixel_mask = pixel_mask.copy()
    height, width = pixel_mask.shape
    pixel_mask[[0, 0, height - 1, height - 1], [0, width - 1, 0, width - 1]] = True
    mean_color = np.mean(full_img, axis=(0, 1))
    if np.all(pixel_mask):
        return full_img
    blurred_img = full_img * np.expand_dims(pixel_mask, axis=2).astype(np.float32)
    data_points = np.argwhere(pixel_mask > 0)
    unknown_points = np.argwhere(pixel_mask == 0)
    data_values = full_img[tuple(data_points.T)]                     # (n, C)
    ip = interpolate.LinearNDInterpolator(data_points, data_values, fill_value=np.nan)
    vals = ip(unknown_points)                                         # (m, C)
    vals = np.where(np.isnan(vals), mean_color[None, :], vals)
    blurred_img[tuple(unknown_points.T)] = vals
    if issubclass(data_type.type, np.integer):
        blurred_img = np.round(blurred_img)
    return blurred_img.astype(data_type)


def estimate_image_entropy(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='webp', lossless=True, quality=100)
    buffer.seek(0, os.SEEK_END)
    return buffer.tell()


def _pic_curve(entropies, preds, min_pred_value=0.5, keep_monotonous=True, num_data_points=20):
    """entropies/preds: [original, fully blurred, thresholds...]. The checks and curve of
    pic.compute_pic_metric; returns the AUC*100, or PIC_FAIL where it raises ComputePicMetricError."""
    e_orig, e_blur = entropies[0], entropies[1]
    p_orig, p_blur = preds[0], preds[1]
    if p_orig < min_pred_value or e_blur >= e_orig or p_blur >= p_orig:
        return PIC_FAIL
    tuples, max_np = [], 0.0
    for e, p in zip(entropies[2:], preds[2:]):
        ne = np.clip((e - e_blur) / (e_orig - e_blur), 0.0, 1.0)
        npred = np.clip((p - p_blur) / (p_orig - p_blur), 0.0, 1.0)
        max_np = max(max_np, npred)
        tuples.append((ne, max_np) if keep_monotonous else (ne, npred))
    tuples += [(0.0, 0.0), (1.0, 1.0)]
    ex, py = zip(*tuples)
    f = interpolate.interp1d(x=ex, y=py)
    cx = np.linspace(0.0, 1.0, num=num_data_points, endpoint=False)
    cy = np.asarray([f(x) for x in cx])
    cx, cy = np.append(cx, 1.0), np.append(cy, 1.0)
    return float(np.trapz(cy, cx)) * 100.0


def get_aic_sic(me, img, saliency, target, random_mask=None, fraction=0.01):
    """Both PIC metrics for one map, as Metrics.get_sic / get_aic. saliency: (k,H,W) tensor, k>=1."""
    nimg = np.array(img.resize((224, 224)))
    if random_mask is None:
        random_mask = pic.generate_random_mask(image_height=nimg.shape[0], image_width=nimg.shape[1],
                                               fraction=fraction)
    transform, model, device = me.get_transform(), me.model, me.device

    def predict(images):
        inp = torch.stack([transform(Image.fromarray(x)) for x in images]).to(device)
        with torch.no_grad():
            logits = model(inp)
        probs = torch.softmax(logits, 1)[:, target].cpu().numpy().astype(float)
        correct = (logits.argmax(1).cpu() == target).float().numpy().astype(float)
        return probs, correct

    blurred = create_blurred_image(nimg, random_mask)
    entropies = [estimate_image_entropy(nimg), estimate_image_entropy(blurred)]
    probs, correct = predict([nimg, blurred])
    # same early exits as compute_pic_metric, per metric
    def fails(p):
        return p[0] < 0.5 or entropies[1] >= entropies[0] or p[1] >= p[0]
    if fails(probs) and fails(correct):
        return dict(pred_aic=PIC_FAIL, pred_sic=PIC_FAIL)

    smap = saliency[0].numpy()
    images = []
    for threshold in PIC_THRESHOLDS:
        quantile = np.quantile(smap, 1 - threshold)
        pixel_mask = np.logical_or(smap >= quantile, random_mask)
        b = create_blurred_image(nimg, pixel_mask)
        images.append(b)
        entropies.append(estimate_image_entropy(b))
    tp, tc = predict(images)
    return dict(pred_sic=_pic_curve(entropies, np.r_[probs, tp]),
                pred_aic=_pic_curve(entropies, np.r_[correct, tc]))


# ---------------------------------------------------------------- all

def get_vmetrics(me, inp, img, saliency, info):
    """vscores of one saliency map, with the settings of Metrics.get_quantus_metrics / get_ext_metrics."""
    with torch.no_grad():
        topidx = int(torch.argmax(me.model(inp)))
    sal = saliency.cpu().numpy()

    def qply(mmt, **kwargs):
        return float(mmt(model=me.model, x_batch=inp.cpu().numpy(), y_batch=np.array([topidx]),
                         a_batch=sal - sal.min(), device=me.device, **kwargs)[0])

    res = dict()
    res['IROF'] = qply(BIROF(
        segmentation_method="slic", perturb_baseline="mean",
        perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
        return_aggregate=False, disable_warnings=True))
    res['FaithfulnessCorrelationProb'] = qply(BFaithfulnessCorrelation(
        nr_runs=100, subset_size=224, perturb_baseline="black",
        perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
        similarity_func=quantus.similarity_func.correlation_pearson,
        abs=False, return_aggregate=False, disable_warnings=True), softmax=True)
    res['FaithfulnessEstimateProb'] = qply(BFaithfulnessEstimate(
        perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
        similarity_func=quantus.similarity_func.correlation_pearson,
        features_in_step=224, perturb_baseline="black", disable_warnings=True), softmax=True)
    res.update(get_aic_sic(me, img, saliency, topidx))
    return res
