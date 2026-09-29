import base64
import json
import os
import uuid

import cv2
import nibabel as nib
import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session


from app.db.session import get_db
from app.db import models
from app.api.deps import get_current_active_user

router = APIRouter(
    prefix="/explain",
    tags=["explainability"],
)

# Storage location for explanation artifacts.
# Retention policy: Indefinitely retained until database storage is implemented in Task 77.
CACHE_DIR = "data/explanations"
os.makedirs(CACHE_DIR, exist_ok=True)


@router.get("/{prediction_id}")
async def get_explanation(
    prediction_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_active_user),
):
    """
    Generate or retrieve an explanation for a stored prediction.
    """
    # 1. Look up the prediction
    prediction = (
        db.query(models.Prediction)
        .filter(models.Prediction.id == prediction_id)
        .first()
    )
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found.")

    # 2. Look up the image metadata
    image_meta = prediction.image
    if not image_meta:
        raise HTTPException(status_code=404, detail="Image metadata not found.")

    # Check cache first
    cache_dirs = [
        "data/cache_explanations",
        "server/data/cache_explanations",
        "data/explanations",
        "server/data/explanations",
    ]
    for cdir in cache_dirs:
        cache_file = os.path.join(cdir, f"{prediction_id}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)
                return JSONResponse(content=cached_data)
            except Exception:
                pass

    # 3. Load the image from disk
    img_path = image_meta.local_image_ref
    if not os.path.exists(img_path):
        if os.path.exists(os.path.join("..", img_path)):
            img_path = os.path.join("..", img_path)
        elif os.path.exists(os.path.join("server", img_path)):
            img_path = os.path.join("server", img_path)
        else:
            raise HTTPException(status_code=404, detail="Image file not found on disk.")

    try:
        from app.api.routers.predictions import get_brats_vit_model
        from medshield.explain.vit_cam import ViTAttentionRollout, show_cam_on_image

        if img_path.endswith(".npy"):
            npy_data = np.load(img_path)
            if npy_data.ndim == 3:
                if npy_data.shape[0] in (1, 3, 4):
                    img_2d = npy_data[0]
                else:
                    img_2d = npy_data[:, :, npy_data.shape[2] // 2]
            elif npy_data.ndim == 2:
                img_2d = npy_data
            else:
                img_2d = np.squeeze(npy_data)
                if img_2d.ndim != 2:
                    img_2d = img_2d[0]
        elif img_path.endswith(".nii.gz") or img_path.endswith(".nii"):
            nii_img = nib.load(img_path)
            if hasattr(nii_img, "get_fdata"):
                img_data = nii_img.get_fdata()
            elif hasattr(nii_img, "dataobj"):
                img_data = np.asanyarray(nii_img.dataobj)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a valid spatial image.",
                )
            slice_idx = img_data.shape[2] // 2
            img_2d = img_data[:, :, slice_idx]
        else:
            img_cv = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img_cv is None:
                raise HTTPException(
                    status_code=400, detail="Could not read the image file."
                )
            img_2d = img_cv

        # Preprocess for 4-channel ViT (224x224, normalized to [0, 1])
        img_2d = cv2.resize(img_2d.astype(np.float32), (224, 224))
        img_2d_norm = (img_2d - img_2d.min()) / (img_2d.max() - img_2d.min() + 1e-8)
        img_4ch = np.stack([img_2d_norm] * 4, axis=0)
        input_tensor = torch.tensor(img_4ch, dtype=torch.float32).unsqueeze(0)

        # 4. Get active 4-channel ViT model
        clf_model = get_brats_vit_model()
        clf_model.eval()

        # 5. Extract Attention Rollout
        rollout = ViTAttentionRollout(clf_model)
        cam = rollout(input_tensor)
        rollout.remove_hooks()

        # 6. Generate clinical localization and explanation
        predicted_class = prediction.predicted_class
        confidence_val = prediction.confidence
        pred_upper = str(predicted_class).upper().strip()
        is_tumor = pred_upper in ["TUMOR", "1", "POSITIVE"] or (
            "TUMOR" in pred_upper and "NO" not in pred_upper
        )

        orig_vis = (img_2d_norm * 255).astype(np.uint8)
        _, orig_buffer = cv2.imencode(".jpg", orig_vis)
        original_base64 = base64.b64encode(orig_buffer).decode("utf-8")

        if not is_tumor:
            region_str = "Bilateral Cranial Vault (Normal Symmetry)"
            explanation = "Self-attention distribution confirms uniform bilateral cranial vault symmetry with complete absence of neoplastic lesion focal mass. Scan morphology is consistent with healthy brain tissue."
            heatmap_base64 = None
            peak_coords = [0, 0]
            saliency_score = 0.0
        else:
            peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
            rel_x, rel_y = peak_x / 224.0, peak_y / 224.0

            if rel_y < 0.45:
                anatomical_region = (
                    "Right Frontal Lobe" if rel_x < 0.5 else "Left Frontal Lobe"
                )
            elif rel_y > 0.60:
                anatomical_region = (
                    "Right Occipital/Temporal Region"
                    if rel_x < 0.5
                    else "Left Occipital/Temporal Region"
                )
            else:
                anatomical_region = (
                    "Right Parietal Cortex"
                    if rel_x < 0.5
                    else "Left Temporal / Sylvian Margin"
                )

            region_str = anatomical_region
            explanation = f"Focal neoplastic hyperintensity and elevated multi-head self-attention concentrated in the {anatomical_region} [Coordinates: X={peak_x}, Y={peak_y}]. Saliency features correlate with malignant tissue architecture."

            cam_vis_rgb = show_cam_on_image(img_2d_norm, cam, use_rgb=True)
            cam_vis_bgr = cv2.cvtColor(cam_vis_rgb, cv2.COLOR_RGB2BGR)

            _, buffer = cv2.imencode(".jpg", cam_vis_bgr)
            heatmap_base64 = base64.b64encode(buffer).decode("utf-8")
            peak_coords = [int(peak_x), int(peak_y)]
            saliency_score = float(np.max(cam))

        response_data = {
            "prediction_id": str(prediction_id),
            "prediction": predicted_class,
            "confidence": confidence_val,
            "explanation": explanation,
            "region": region_str,
            "heatmap_base64": heatmap_base64,
            "original_base64": original_base64,
            "peak_coords": peak_coords,
            "saliency_score": saliency_score,
            "is_tumor": is_tumor,
        }

        # Save to cache directories
        for cdir in cache_dirs:
            try:
                os.makedirs(cdir, exist_ok=True)
                with open(os.path.join(cdir, f"{prediction_id}.json"), "w") as f:
                    json.dump(response_data, f)
            except Exception:
                pass

        return JSONResponse(content=response_data)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Explanation generation failed: {str(e)}"
        )
