import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def generate(self, image_tensor, target_class):
        self.model.zero_grad()

        output = self.model(image_tensor)
        logits = output["logits"]

        score = logits[:, target_class].sum()
        score.backward()

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam


def preprocess_image_for_gradcam(path, eval_transform, device, image_size=224):
    img = Image.open(path).convert("RGB")
    image_tensor = eval_transform(img).unsqueeze(0).to(device)
    display_img = img.resize((image_size, image_size))
    display_img = np.asarray(display_img).astype(np.float32) / 255.0
    return image_tensor, display_img


def overlay_cam_on_image(image, cam, alpha=0.45):
    heatmap = plt.cm.jet(cam)[:, :, :3]
    overlay = (1 - alpha) * image + alpha * heatmap
    overlay = np.clip(overlay, 0, 1)
    return overlay
