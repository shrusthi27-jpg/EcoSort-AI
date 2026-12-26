
import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image, ImageOps


def generate_gradcam(model, input_tensor, class_index, original_image):

    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        # Grad-CAM requires gradients, so do not use no_grad here.
        with torch.enable_grad():

            grad_input = input_tensor.detach().clone().requires_grad_(True)

            output = model(grad_input)

            score = output[:, class_index].sum()
            score.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM gradients were not generated.")

        feature_maps = activations[0].detach()
        gradient_maps = gradients[0].detach()

        weights = gradient_maps.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * feature_maps,
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0]

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        heatmap_array = (
            cam.cpu().numpy() * 255
        ).astype(np.uint8)

        heatmap_gray = Image.fromarray(heatmap_array)

        heatmap_color = ImageOps.colorize(
            heatmap_gray,
            black="#000033",
            mid="#ff0000",
            white="#ffff00"
        )

        original_resized = original_image.convert(
            "RGB"
        ).resize((224, 224))

        overlay = Image.blend(
            original_resized,
            heatmap_color,
            alpha=0.45
        )

        heatmap_color = heatmap_color.resize(
            original_image.size
        )

        overlay = overlay.resize(
            original_image.size
        )

        return heatmap_color, overlay

    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
