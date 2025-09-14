
import os
import cv2
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler

# Configuration
image_dir = "./photos"
prompt = "A simplified illustration using flat colors and clean lines, cartoon style, minimal detail"
scribble_suffix = "-scribble"
output_suffix = "-generated"
html_file = os.path.join(image_dir, "preview.html")
image_size = 512
controlnet_strength = 1.0
guidance_scale = 9

# Set device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Load ControlNet Scribble model
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-scribble",
    torch_dtype=torch.float32 if device != torch.device("cuda") else torch.float16
)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    safety_checker=None,
    torch_dtype=torch.float32 if device != torch.device("cuda") else torch.float16
)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)

def get_scribble_map(input_path):
    image = Image.open(input_path).convert("RGB").resize((image_size, image_size))
    quantized_image = image.quantize(colors=8)
    quantized_image = quantized_image.convert("RGB")
    image_np = np.array(quantized_image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 200, 300)
    kernel = np.ones((3, 3), np.uint8)
    scribble = cv2.dilate(edges, kernel, iterations=1)
    scribble = 255 - scribble
    scribble = cv2.GaussianBlur(scribble, (5, 5), 0)
    scribble_rgb = cv2.cvtColor(scribble, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(scribble_rgb), quantized_image

# Store HTML rows
html_rows = []

# Process images
for filename in os.listdir(image_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')) and output_suffix not in filename:
        input_path = os.path.join(image_dir, filename)
        base, _ = os.path.splitext(filename)
        scribble_path = os.path.join(image_dir, f"{base}{scribble_suffix}.png")
        output_path = os.path.join(image_dir, f"{base}{output_suffix}.png")
        quantized_path = os.path.join(image_dir, f"{base}-quantized.png")

        print(f"Processing: {filename}")

        scribble_image, quantized_image = get_scribble_map(input_path)
        scribble_image.save(scribble_path)
        quantized_image.save(quantized_path)

        result = pipe(
            prompt=prompt,
           image=scribble_image,
            num_inference_steps=50,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_strength
        )
        result.images[0].convert("RGB").quantize(colors=8).save(output_path)

        html_rows.append(f'''
        <tr>
            <td><img src="{os.path.basename(filename)}" width="256"></td>
            <td><img src="{os.path.basename(quantized_path)}" width="256"></td>
            <td><img src="{os.path.basename(scribble_path)}" width="256"></td>
            <td><img src="{os.path.basename(output_path)}" width="256"></td>
        </tr>
        ''')

# Write HTML
with open(html_file, "w") as f:
    f.write(f'''
    <html>
    <head>
        <title>ControlNet Scribble Preview</title>
    </head>
    <body>
        <h2>Image Generation Results</h2>
        <table border="1">
    <tr>
        <th>Original</th>
        <th>Quantized</th>
        <th>Scribble</th>
        <th>Generated</th>
    </tr>
            {''.join(html_rows)}
        </table>
    </body>
    </html>
    ''')
