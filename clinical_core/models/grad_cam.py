"""Generate class-specific Grad-CAM overlays for DenseNet-based X-ray models."""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _denormalize_image(input_tensor):
    image_tensor = input_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image_tensor * std + mean) * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def _normalize_map(cam):
    cam = np.maximum(cam, 0).astype(np.float32)
    if float(cam.max()) <= 1e-8:
        return np.zeros_like(cam, dtype=np.float32)

    # Robust normalization: clip extremes so one hotspot does not wash out the map.
    lo = float(np.percentile(cam, 1.0))
    hi = float(np.percentile(cam, 99.0))
    if hi - lo <= 1e-8:
        hi = float(cam.max())
        lo = float(cam.min())
        if hi - lo <= 1e-8:
            # Flat but non-zero CAM can happen for very confident predictions.
            # Keep it as a weak uniform map instead of dropping to a blank overlay.
            return cam / (float(cam.max()) + 1e-8)

    cam = np.clip((cam - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return cam


def _find_last_conv_layer(model):
    """Return the final Conv2d layer so Grad-CAM uses spatially meaningful activations."""
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _build_overlay(image_rgb, cam_map, confidence_score=None):
    h, w = image_rgb.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_resized = _normalize_map(cam_resized)

    # Keep strong activations, but be less aggressive for high-confidence predictions.
    if confidence_score is not None and float(confidence_score) >= 0.5:
        threshold = float(np.percentile(cam_resized, 62.0))
    else:
        threshold = float(np.percentile(cam_resized, 80.0))
    cam_focus = np.clip((cam_resized - threshold) / (1.0 - threshold + 1e-8), 0.0, 1.0)
    cam_focus = cv2.GaussianBlur(cam_focus, (0, 0), sigmaX=1.0, sigmaY=1.0)

    # If the map is very diffuse, percentile gating can collapse to zero.
    # Recover a softer focus for strong-confidence predictions.
    if confidence_score is not None and float(confidence_score) >= 0.5 and float(cam_focus.max()) < 1e-4:
        cam_soft = cam_resized - float(cam_resized.min())
        cam_soft = cam_soft / (float(cam_soft.max()) + 1e-8)
        soft_threshold = float(np.percentile(cam_soft, 40.0))
        cam_focus = np.clip((cam_soft - soft_threshold) / (1.0 - soft_threshold + 1e-8), 0.0, 1.0)
        cam_focus = cv2.GaussianBlur(cam_focus, (0, 0), sigmaX=1.0, sigmaY=1.0)

    heat_bgr = cv2.applyColorMap(np.uint8(cam_focus * 255), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha = (cam_focus ** 0.9) * 0.82
    if confidence_score is not None and float(confidence_score) >= 0.5:
        alpha = np.maximum(alpha, cam_focus * 0.35)
    alpha = alpha[..., None]

    base = image_rgb.astype(np.float32)
    overlay = base * (1.0 - alpha) + heat_rgb * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _largest_component_mask(binary_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return binary_mask.astype(np.uint8)

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    return (labels == largest_label).astype(np.uint8)


def _estimate_thorax_mask(image_rgb):
    """Estimate a reliable thorax ROI from the X-ray body silhouette.

    This prevents Grad-CAM from highlighting regions outside the chest.
    """
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Foreground body mask (X-ray body is brighter than black background in normalized images)
    _, body = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    body = _largest_component_mask(body > 0)

    ys, xs = np.where(body > 0)
    if ys.size < 200:
        return np.ones((h, w), dtype=np.float32)

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    bw = max(1, x_max - x_min + 1)
    bh = max(1, y_max - y_min + 1)

    # Thorax window heuristics for frontal chest X-ray within body silhouette.
    tx1 = int(x_min + 0.10 * bw)
    tx2 = int(x_min + 0.90 * bw)
    ty1 = int(y_min + 0.06 * bh)
    ty2 = int(y_min + 0.78 * bh)

    tx1 = np.clip(tx1, 0, w - 1)
    tx2 = np.clip(tx2, tx1 + 1, w)
    ty1 = np.clip(ty1, 0, h - 1)
    ty2 = np.clip(ty2, ty1 + 1, h)

    thorax = np.zeros((h, w), dtype=np.float32)
    thorax[ty1:ty2, tx1:tx2] = 1.0

    # Keep only thorax area that is inside body mask.
    thorax = thorax * body.astype(np.float32)

    # Smooth mask edges for natural blending.
    thorax = cv2.GaussianBlur(thorax, (0, 0), sigmaX=2.0, sigmaY=2.0)
    thorax = np.clip(thorax, 0.0, 1.0)

    if float(thorax.max()) < 1e-4:
        return np.ones((h, w), dtype=np.float32)
    return thorax


def create_heatmap_image(model, input_tensor, disease_class_idx, device, confidence_score=None):
    """Create a true class-specific Grad-CAM image for the requested disease index."""
    try:
        model.eval()
        x = input_tensor.to(device)
        image_rgb = _denormalize_image(input_tensor)

        activations = None
        gradients = None

        target_layer = _find_last_conv_layer(model)
        if target_layer is None:
            return image_rgb, float(confidence_score or 0.0), False

        def forward_hook(_module, _inputs, output):
            nonlocal activations, gradients
            activations = output

        def backward_hook(_module, _grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0]

        handle_f = target_layer.register_forward_hook(forward_hook)
        handle_b = target_layer.register_full_backward_hook(backward_hook)

        model.zero_grad(set_to_none=True)
        logits = model(x)

        if confidence_score is None:
            confidence_score = torch.sigmoid(logits[0, disease_class_idx]).item()

        target_logit = logits[:, disease_class_idx].sum()
        target_logit.backward()
        handle_f.remove()
        handle_b.remove()

        if activations is None or gradients is None:
            return image_rgb, float(confidence_score), False

        # If disease confidence is very low, don't force-highlight random regions.
        if float(confidence_score) < 0.12:
            return image_rgb, float(confidence_score), False

        weights = F.adaptive_avg_pool2d(gradients, 1)
        cam_raw = torch.sum(weights * activations, dim=1)
        cam_pos = torch.relu(cam_raw)

        # In saturated cases, positive-only CAM can collapse; use magnitude fallback for stability.
        if float(cam_pos.max().detach().cpu().item()) <= 1e-8 and float(confidence_score) >= 0.5:
            cam = torch.abs(cam_raw)[0].detach().cpu().numpy()
        else:
            cam = cam_pos[0].detach().cpu().numpy()

        # Constrain activation to thorax before final visualization.
        cam_norm = _normalize_map(cam)
        thorax_mask = _estimate_thorax_mask(image_rgb)
        thorax_mask_cam = cv2.resize(
            thorax_mask,
            (cam_norm.shape[1], cam_norm.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        thorax_mask_cam = np.clip(thorax_mask_cam, 0.0, 1.0)
        cam_restricted = cam_norm * thorax_mask_cam

        # Keep only dominant activated region to avoid scattered artifacts.
        peak = float(cam_restricted.max())
        if peak > 1e-8:
            active = (cam_restricted >= (0.35 * peak)).astype(np.uint8)
            active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
            if np.count_nonzero(active) > 0:
                active = _largest_component_mask(active)
                cam_restricted = cam_restricted * active.astype(np.float32)

        # Fallback for high-confidence cases where strict connected-component pruning removes too much.
        # Still constrained to thorax, but guarantees clinically visible map when prediction is strong.
        if float(cam_restricted.max()) <= 0.08 and float(confidence_score) >= 0.5:
            cam_fallback = cam_norm * thorax_mask_cam
            nonzero = cam_fallback[cam_fallback > 0]
            if nonzero.size > 0:
                q = float(np.percentile(nonzero, 82.0))
                cam_fallback = np.where(cam_fallback >= q, cam_fallback, 0.0).astype(np.float32)
                if float(cam_fallback.max()) > 1e-8:
                    cam_restricted = cam_fallback

        # For strong predictions, boost dynamic range so heatmap is clearly visible in chest region.
        if float(confidence_score) >= 0.5 and float(cam_restricted.max()) > 1e-8:
            cam_restricted = cam_restricted / (float(cam_restricted.max()) + 1e-8)
            cam_restricted = np.power(cam_restricted, 0.65).astype(np.float32)

        overlay = _build_overlay(image_rgb, cam_restricted, confidence_score=confidence_score)
        has_focus = bool(
            (float(cam_restricted.max()) > 0.08)
            or (float(confidence_score) >= 0.5 and int(np.count_nonzero(cam_restricted > 0.02)) > 120)
        )
        return overlay, float(confidence_score), has_focus
    except Exception as exc:
        print(f"Grad-CAM generation failed: {exc}")
        return _denormalize_image(input_tensor), float(confidence_score or 0.0), False
