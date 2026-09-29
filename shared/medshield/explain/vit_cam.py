import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812


class ViTGradCAM:
    """
    Grad-CAM for Vision Transformers.
    Extracts gradients and activations from the final Transformer block
    to compute a saliency map.
    """

    def __init__(self, model, target_layer, reshape_transform=None):
        """
        Args:
            model: The ViT model (e.g., TumorClassifier)
            target_layer: The target module (usually the LayerNorm before MLP in the last block)
            reshape_transform: A function to reshape the tokens back to a 2D spatial map.
                               For a standard ViT (14x14 tokens + CLS), this drops the CLS token
                               and reshapes the 196 tokens into 14x14.
        """
        self.model = model
        self.target_layer = target_layer
        self.reshape_transform = reshape_transform

        self.activations = None
        self.gradients = None
        self.handlers = []

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.handlers.append(self.target_layer.register_forward_hook(forward_hook))
        self.handlers.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self.handlers:
            h.remove()
        self.handlers = []

    def __call__(self, input_tensor, target_category=None):
        """
        Generates the CAM for a given input tensor and target category.
        Args:
            input_tensor (torch.Tensor): Input batch of shape (1, C, H, W)
            target_category (int, optional): The class to generate CAM for. If None, uses the highest scoring class.
        Returns:
            np.ndarray: Upsampled spatial map of shape (H, W) normalized to [0, 1].
        """
        self._register_hooks()
        try:
            self.model.eval()

            # We need gradients on the input (not strictly required for Grad-CAM on intermediate layers,
            # but required for the backward pass to run)
            if not input_tensor.requires_grad:
                input_tensor.requires_grad = True

            # Forward pass
            logits = self.model(input_tensor)

            if target_category is None:
                target_category = logits.argmax(dim=1).item()

            # Backward pass
            self.model.zero_grad()
            score = logits[0, target_category]
            score.backward()

            # Get activations and gradients
            acts = self.activations
            grads = self.gradients

            if acts is None or grads is None:
                raise RuntimeError(
                    "Activations or gradients are None. The target layer might not have been executed, or hooks were not called."
                )

            if self.reshape_transform is not None:
                acts = self.reshape_transform(acts)
                grads = self.reshape_transform(grads)

            # acts and grads are now [batch, channels, height, width]
            # Global Average Pooling on gradients
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)

            # Weighted combination of forward activation maps
            cam = torch.sum(weights * acts, dim=1).squeeze(0)

            # ReLU to keep only positive influences
            cam = F.relu(cam)

            # Normalize between 0 and 1
            cam_min = cam.min()
            cam_max = cam.max()
            if cam_max - cam_min > 0:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = torch.zeros_like(cam)

            cam = cam.cpu().numpy()

            # Upsample to input spatial resolution
            input_h, input_w = input_tensor.shape[2:]
            cam = torch.tensor(cam).unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
            cam = F.interpolate(cam, size=(input_h, input_w), mode="bilinear", align_corners=False)
            cam = cam.squeeze().numpy()

            return cam
        finally:
            self.remove_hooks()
            self.activations = None
            self.gradients = None


def reshape_transform_vit_timm(tensor, height=14, width=14):
    """
    Reshape transform for timm's ViT.
    The input tensor has shape [batch, num_tokens, hidden_dim].
    For ViT-Base/16 with 224x224 images, num_tokens = 1 + (224/16)*(224/16) = 1 + 196 = 197.
    """
    # Exclude the CLS token (the first token)
    result = tensor[:, 1:, :]
    # Reshape from [batch, sequence_length, hidden_dim] to [batch, hidden_dim, height, width]
    result = result.reshape(tensor.size(0), height, width, tensor.size(2))
    # Transpose to [batch, hidden_dim, height, width]
    result = result.permute(0, 3, 1, 2)
    return result


def show_cam_on_image(
    img: np.ndarray,
    mask: np.ndarray,
    use_rgb: bool = False,
    colormap: int = cv2.COLORMAP_JET,
    image_weight: float = 0.5,
    threshold: float = 0.28,
) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap on the original image with radiological skull-stripping
    and lesion-focused transparency.
    """
    if len(img.shape) == 2:
        img_gray = img.copy()
        img = cv2.cvtColor((255 * img).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        img = np.float32(img) / 255
    else:
        img_gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0

    # 1. Skull-stripping / Air background mask (remove noisy air gradients outside brain)
    brain_mask = (img_gray > 0.06).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel)

    # 2. Mask the CAM so outside background air has zero heat
    masked_cam = mask * brain_mask

    # Weight by tissue intensity to lock directly onto hyperintense tumor / lesion tissue
    masked_cam = masked_cam * (0.4 + 0.6 * img_gray)
    c_min, c_max = masked_cam.min(), masked_cam.max()
    if c_max > c_min:
        masked_cam = (masked_cam - c_min) / (c_max - c_min)
    else:
        masked_cam = np.zeros_like(masked_cam)

    # 3. Alpha weight: Low values remain pure anatomical grayscale; high values glow
    alpha = np.clip((masked_cam - threshold) / (1.0 - threshold + 1e-6), 0.0, 1.0)
    alpha = (alpha**1.3) * 0.85 * brain_mask

    # 4. Generate colored heatmap
    heatmap: np.ndarray = cv2.applyColorMap((255 * masked_cam).astype(np.uint8), colormap)
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255.0

    # 5. Smooth composite
    alpha_3d = np.stack([alpha] * 3, axis=-1)
    cam = (1.0 - alpha_3d) * img + alpha_3d * heatmap

    # Zero-out pure background air outside skull
    for c in range(3):
        cam[:, :, c] = cam[:, :, c] * brain_mask

    # 6. Subtle medical target contour around peak focal lesion
    hotspot_mask = (masked_cam > 0.60).astype(np.uint8)
    contours, _ = cv2.findContours(hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_c) > 30:
            cv2.drawContours(
                cam, [largest_c], -1, (1.0, 0.25, 0.25) if use_rgb else (0.25, 0.25, 1.0), 1
            )

    result: np.ndarray = (np.clip(cam, 0, 1) * 255).astype(np.uint8)
    return result


class ViTAttentionRollout:
    """
    Computes Attention Rollout for Vision Transformers (Abnar & Zuidema, 2020).
    Captures multi-head self-attention flow from input patches to the CLS token
    across all transformer blocks with residual connection weighting.
    """

    def __init__(self, model):
        self.model = model
        self.attentions = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for block in self.model.blocks:

            def get_attn(module, input, output):
                x = input[0]
                B, N, C = x.shape
                qkv = (
                    module.qkv(x)
                    .reshape(B, N, 3, module.num_heads, module.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k, v = qkv.unbind(0)
                q = q * module.scale
                attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
                self.attentions.append(attn.detach())

            self.hooks.append(block.attn.register_forward_hook(get_attn))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def __call__(self, input_tensor):
        self.attentions = []
        with torch.no_grad():
            _ = self.model(input_tensor)

        if not self.attentions:
            return np.zeros((224, 224), dtype=np.float32)

        num_tokens = self.attentions[0].shape[-1]
        result = torch.eye(num_tokens)
        for attn in self.attentions:
            attn_heads_mean = attn[0].mean(dim=0)
            attn_heads_mean = attn_heads_mean + torch.eye(num_tokens)
            attn_heads_mean = attn_heads_mean / attn_heads_mean.sum(dim=-1, keepdim=True)
            result = torch.matmul(attn_heads_mean, result)

        cls_attn = result[0, 1:]
        grid_size = int(np.sqrt(cls_attn.shape[0]))
        mask_2d = cls_attn.reshape(grid_size, grid_size).numpy()
        c_min, c_max = mask_2d.min(), mask_2d.max()
        if c_max > c_min:
            mask_2d = (mask_2d - c_min) / (c_max - c_min)
        else:
            mask_2d = np.zeros_like(mask_2d)

        mask_up = cv2.resize(mask_2d, (224, 224))
        return mask_up
