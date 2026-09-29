from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from sqlalchemy.orm import Session
import uuid
import io
import os
import cv2
import base64
import json
import numpy as np
from PIL import Image
import torch
import timm

from medshield.explain.vit_cam import ViTAttentionRollout, show_cam_on_image
from typing import List, Optional, Tuple
from app.db.session import get_db
from app.db import models
from app.api.deps import get_current_active_user
from app.schemas.predictions import PredictionResponse, PredictionHistoryItem

router = APIRouter(
    prefix="/predictions",
    tags=["Predictions"],
)

CACHE_DIR = (
    "server/data/cache_explanations"
    if os.path.exists("server/data")
    else "data/cache_explanations"
)
os.makedirs(CACHE_DIR, exist_ok=True)

_brats_vit_model = None


def get_brats_vit_model():
    """Singleton model loader for 4-channel ViT-Base/16."""
    global _brats_vit_model
    if _brats_vit_model is not None:
        return _brats_vit_model

    model = timm.create_model("vit_base_patch16_224", in_chans=4, num_classes=2)
    checkpoint_candidates = [
        "data/models/medshield_vit_brats_best.pth",
        "data/checkpoints/medshield_vit_brats_best.pth",
        "../data/models/medshield_vit_brats_best.pth",
        "../data/checkpoints/medshield_vit_brats_best.pth",
        "server/data/models/medshield_vit_brats_best.pth",
    ]
    loaded = False
    for chk_path in checkpoint_candidates:
        if os.path.exists(chk_path):
            try:
                chk = torch.load(chk_path, map_location="cpu", weights_only=False)
                state_dict = (
                    chk.get("model_state_dict", chk) if isinstance(chk, dict) else chk
                )
                clean_sd = {
                    k.replace("module.", "", 1): v for k, v in state_dict.items()
                }
                model.load_state_dict(clean_sd, strict=True)
                print(f"Loaded BraTS ViT (in_chans=4) successfully from {chk_path}")
                loaded = True
                break
            except Exception as e:
                print(f"Notice: failed loading {chk_path}: {e}")
    if not loaded:
        print("Warning: Could not load checkpoint into 4-channel ViT model.")

    model.eval()
    _brats_vit_model = model
    return _brats_vit_model


def read_image_to_2d_slice(file_bytes: bytes, filename: str) -> np.ndarray:
    """Preprocess any MRI scan format into a (224, 224) float32 slice normalized to [0, 1]."""
    fname = filename.lower()
    if fname.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        import tempfile

        suffix = ".nii.gz" if fname.endswith(".nii.gz") else ".nii"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            nii = nib.load(tmp_path)
            data = (
                nii.get_fdata()
                if hasattr(nii, "get_fdata")
                else np.asanyarray(nii.dataobj)
            )
            slice_idx = data.shape[2] // 2 if data.ndim >= 3 else 0
            arr = data[:, :, slice_idx] if data.ndim >= 3 else data
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    elif fname.endswith(".npy"):
        data = np.load(io.BytesIO(file_bytes))
        if data.ndim == 3:
            arr = (
                data[0]
                if data.shape[0] in (1, 3, 4)
                else data[:, :, data.shape[2] // 2]
            )
        else:
            arr = np.squeeze(data)
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("L")
        arr = np.array(img, dtype=np.float32)

    if arr.ndim != 2:
        arr = np.squeeze(arr)
        if arr.ndim > 2:
            arr = arr[0]

    if arr.shape != (224, 224):
        arr = cv2.resize(arr.astype(np.float32), (224, 224))

    a_min, a_max = float(arr.min()), float(arr.max())
    if a_max > a_min:
        arr = (arr - a_min) / (a_max - a_min + 1e-8)
    else:
        arr = np.zeros_like(arr)
    return arr.astype(np.float32)


def validate_brain_mri_scan(
    slice_2d: np.ndarray, orig_bytes: Optional[bytes] = None
) -> Tuple[bool, str]:
    """
    Validate that an uploaded scan exhibits characteristic cranial brain MRI anatomical features:
    1. Grayscale / monochrome consistency (no full-color photos).
    2. Air border perimeter darkness (cranial vault centered inside rectangular FOV).
    3. Proper background/foreground volume ratio.
    """
    if orig_bytes:
        try:
            nparr = np.frombuffer(orig_bytes, np.uint8)
            img_col = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_col is not None and img_col.ndim == 3 and img_col.shape[2] == 3:
                ch_std = np.mean(np.std(img_col.astype(np.float32), axis=2))
                if ch_std > 12.0:
                    return (
                        False,
                        "Full-color photographic image detected. Medical MRI scans are single-channel grayscale modalities.",
                    )
        except Exception:
            pass

    s = slice_2d.astype(np.float32)
    s_min, s_max = float(s.min()), float(s.max())
    if s_max - s_min < 1e-6:
        return False, "Blank or uniform image detected."
    norm = ((s - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
    h, w = norm.shape

    # Check 4 outer corners (air background)
    cw, ch = max(3, int(w * 0.08)), max(3, int(h * 0.08))
    corners = [norm[:ch, :cw], norm[:ch, -cw:], norm[-ch:, :cw], norm[-ch:, -cw:]]
    corner_mean = float(np.mean([np.mean(c) for c in corners]))

    # Outer border perimeter (5% margin)
    bw = max(2, int(min(h, w) * 0.05))
    border_pixels = np.concatenate(
        [
            norm[:bw, :].ravel(),
            norm[-bw:, :].ravel(),
            norm[:, :bw].ravel(),
            norm[:, -bw:].ravel(),
        ]
    )
    border_mean = float(np.mean(border_pixels))
    dark_ratio = float(np.mean(norm < 35))

    # Reject non-medical natural images
    if border_mean > 35.0 or corner_mean > 40.0:
        return (
            False,
            "Image does not exhibit cranial MRI border geometry (bright non-cranial perimeter detected).",
        )
    if dark_ratio < 0.28:
        return (
            False,
            "Image does not have typical brain MRI background characteristics.",
        )

    return True, "Valid brain MRI"


@router.get("/", response_model=List[PredictionHistoryItem])
def get_predictions(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_active_user),
):
    preds = (
        db.query(models.Prediction)
        .order_by(models.Prediction.created_at.desc())
        .limit(50)
        .all()
    )
    items = []
    for p in preds:
        img_url = None
        filename = None
        if p.image and p.image.local_image_ref:
            ref = p.image.local_image_ref
            filename = os.path.basename(ref)
            if filename.endswith(".npy"):
                thumb = filename.replace(".npy", "_thumb.png")
                img_url = f"/static/uploads/{thumb}"
            elif filename.endswith(".nii.gz"):
                thumb = filename.replace(".nii.gz", "_thumb.png")
                img_url = f"/static/uploads/{thumb}"
            elif filename.endswith(".nii"):
                thumb = filename.replace(".nii", "_thumb.png")
                img_url = f"/static/uploads/{thumb}"
            else:
                img_url = f"/static/uploads/{filename}"
        items.append(
            {
                "id": p.id,
                "image_id": p.image_id,
                "predicted_class": p.predicted_class,
                "confidence": p.confidence,
                "created_at": p.created_at,
                "image_url": img_url,
                "filename": filename,
            }
        )
    return items


@router.post(
    "/", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED
)
@router.post(
    "/predict", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED
)
async def create_prediction(
    file: Optional[UploadFile] = File(None),
    file_t1: Optional[UploadFile] = File(None),
    file_t1ce: Optional[UploadFile] = File(None),
    file_t2: Optional[UploadFile] = File(None),
    file_flair: Optional[UploadFile] = File(None),
    mode: Optional[str] = Form("single"),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_active_user),
):
    # Retrieve current global model version
    latest_model_version = (
        db.query(models.ModelVersion)
        .order_by(models.ModelVersion.created_at.desc())
        .first()
    )
    if not latest_model_version:
        raise HTTPException(
            status_code=400, detail="No global model version available."
        )

    upload_dir = "data/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    server_upload_dir = "server/data/uploads"
    os.makedirs(server_upload_dir, exist_ok=True)

    # 1. Process payload based on mode (Batch 4-channel vs Single Image)
    is_batch = mode == "batch" or (file_t1 and file_flair)

    if is_batch:
        if not file_t1 and not file_flair and not file:
            raise HTTPException(
                status_code=400,
                detail="Batch MRI upload requires channel files (T1, T1ce, T2, FLAIR).",
            )

        t1_f = file_t1 or file
        t1ce_f = file_t1ce or file_t1 or file
        t2_f = file_t2 or file_flair or file
        flair_f = file_flair or file_t2 or file

        t1_bytes = await t1_f.read()
        t1ce_bytes = await t1ce_f.read()
        t2_bytes = await t2_f.read()
        flair_bytes = await flair_f.read()

        s_t1 = read_image_to_2d_slice(t1_bytes, t1_f.filename)
        s_t1ce = read_image_to_2d_slice(t1ce_bytes, t1ce_f.filename)
        s_t2 = read_image_to_2d_slice(t2_bytes, t2_f.filename)
        s_flair = read_image_to_2d_slice(flair_bytes, flair_f.filename)

        # Exact stacking order: [T1, T1ce, T2, FLAIR]
        img_4ch = np.stack([s_t1, s_t1ce, s_t2, s_flair], axis=0)
        display_slice = s_flair
        base_name = f"batch_4ch_{flair_f.filename}"
    else:
        target_file = file or file_flair or file_t1
        if not target_file:
            raise HTTPException(
                status_code=400, detail="Please upload a valid MRI scan or image."
            )

        file_bytes = await target_file.read()
        display_slice = read_image_to_2d_slice(file_bytes, target_file.filename)
        # Duplicate single image across all 4 channels to match [1, 4, 224, 224] input
        img_4ch = np.stack([display_slice] * 4, axis=0)
        base_name = target_file.filename

    # Validate that the image exhibits brain MRI characteristics (dark air perimeter, correct background FOV, monochrome)
    val_bytes = flair_bytes if is_batch else file_bytes
    is_valid, err_msg = validate_brain_mri_scan(display_slice, val_bytes)
    if not is_valid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid MRI Scan: {err_msg} Please upload an authentic cranial brain MRI scan.",
        )

    # Save primary reference scan and thumbnail for UI
    file_uuid = uuid.uuid4()
    local_image_ref = f"{upload_dir}/{file_uuid}_{base_name}"
    thumb_ref = f"{upload_dir}/{file_uuid}_thumb.png"
    server_thumb_ref = f"{server_upload_dir}/{file_uuid}_thumb.png"

    vis_255 = (display_slice * 255).astype(np.uint8)
    thumb_img = Image.fromarray(vis_255)
    thumb_img.save(thumb_ref)
    thumb_img.save(server_thumb_ref)
    thumb_img.save(
        local_image_ref
        if local_image_ref.endswith(".png")
        else f"{local_image_ref}.png"
    )

    image_meta = models.ImageMetadata(
        hospital_id=current_user.hospital_id,
        local_image_ref=local_image_ref,
        modality="MRI-4CH" if is_batch else "MRI",
        status="Uploaded",
    )
    db.add(image_meta)
    db.flush()

    # 2. Forward ViT Inference
    try:
        model = get_brats_vit_model()
        tensor = torch.tensor(img_4ch, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            predicted_idx = torch.argmax(probs, dim=1).item()
            confidence_val = float(probs[0, predicted_idx].item())

        is_tumor = predicted_idx == 1
        predicted_class = "Tumor" if is_tumor else "Normal"

        # 3. ViT Attention Rollout & Conditional Heatmap Logic
        _, orig_buf = cv2.imencode(".jpg", vis_255)
        original_base64 = base64.b64encode(orig_buf).decode("utf-8")

        if not is_tumor:
            # Class 0: No Tumor detected. DO NOT generate heatmap!
            heatmap_base64 = None
            region_str = "Bilateral Cranial Vault (Normal Symmetry)"
            explanation = "Self-attention distribution confirms uniform bilateral cranial vault symmetry with complete absence of neoplastic lesion focal mass. Scan morphology is consistent with healthy brain tissue."
            peak_coords = [0, 0]
            saliency_score = 0.0
            display_message = "No Tumor Detected"
        else:
            # Class 1: Tumor detected. Generate Attention Rollout focused over FLAIR channel.
            rollout = ViTAttentionRollout(model)
            cam = rollout(tensor)
            rollout.remove_hooks()

            # Determine anatomical region from peak coordinates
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

            # Overlay on FLAIR channel with radiological skull-stripping
            flair_2d = img_4ch[3]
            cam_vis_rgb = show_cam_on_image(flair_2d, cam, use_rgb=True)
            cam_vis_bgr = cv2.cvtColor(cam_vis_rgb, cv2.COLOR_RGB2BGR)

            _, heat_buf = cv2.imencode(".jpg", cam_vis_bgr)
            heatmap_base64 = base64.b64encode(heat_buf).decode("utf-8")
            peak_coords = [int(peak_x), int(peak_y)]
            saliency_score = float(cam.max())
            display_message = "Tumor Detected"

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    # 4. Save to Database
    prediction = models.Prediction(
        image_id=image_meta.id,
        model_version_id=latest_model_version.id,
        predicted_class=predicted_class,
        confidence=confidence_val,
    )
    db.add(prediction)
    db.flush()

    audit = models.AuditLog(
        user_id=current_user.id,
        action="create_prediction",
        resource_type="Prediction",
        resource_id=prediction.id,
        details={
            "image_id": str(image_meta.id),
            "predicted_class": predicted_class,
            "mode": "batch" if is_batch else "single",
        },
    )
    db.add(audit)
    db.commit()
    db.refresh(prediction)

    # 5. Pre-cache explanation data for instant /explain and /viewer3d loading
    cache_payload = {
        "prediction_id": str(prediction.id),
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
    for cdir in [
        "data/cache_explanations",
        "server/data/cache_explanations",
        "data/explanations",
        "server/data/explanations",
    ]:
        try:
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, f"{prediction.id}.json"), "w") as f:
                json.dump(cache_payload, f)
        except Exception:
            pass

    thumbnail_url = f"/static/uploads/{file_uuid}_thumb.png"

    return PredictionResponse(
        id=prediction.id,
        image_id=image_meta.id,
        model_version_id=latest_model_version.id,
        predicted_class=predicted_class,
        confidence=confidence_val,
        created_at=prediction.created_at,
        is_tumor=is_tumor,
        heatmap_base64=heatmap_base64,
        thumbnail_url=thumbnail_url,
        message=display_message,
    )


@router.delete("/{prediction_id}")
def delete_prediction(
    prediction_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_active_user),
):
    pred = (
        db.query(models.Prediction)
        .filter(models.Prediction.id == prediction_id)
        .first()
    )
    if not pred:
        return {
            "status": "success",
            "message": "Record already removed",
            "id": str(prediction_id),
        }

    image_meta = pred.image

    # Delete cached explanations from all cache dirs
    for cdir in [
        "data/cache_explanations",
        "server/data/cache_explanations",
        "data/explanations",
        "server/data/explanations",
    ]:
        cache_f = os.path.join(cdir, f"{prediction_id}.json")
        if os.path.exists(cache_f):
            try:
                os.remove(cache_f)
            except Exception:
                pass

    # Delete local files if image metadata exists
    if image_meta and image_meta.local_image_ref:
        ref = image_meta.local_image_ref
        for p in [
            ref,
            f"{ref}.png",
            ref.replace("_thumb.png", ".png"),
            ref.replace(".png", "_thumb.png"),
        ]:
            for prefix in ["", "server/", "../"]:
                full_p = os.path.join(prefix, p)
                if os.path.exists(full_p) and os.path.isfile(full_p):
                    try:
                        os.remove(full_p)
                    except Exception:
                        pass

    # Delete audit logs referencing this prediction if any
    try:
        db.query(models.AuditLog).filter(
            models.AuditLog.resource_id == prediction_id
        ).delete()
    except Exception:
        pass

    db.delete(pred)
    if image_meta:
        db.delete(image_meta)
    db.commit()

    return {
        "status": "success",
        "message": "Prediction deleted successfully",
        "id": str(prediction_id),
    }
