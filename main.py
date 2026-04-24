from PIL import Image
import torch
import numpy as np
from diffusers import StableDiffusionInpaintPipeline
import os

hf_token = ...

os.makedirs("inpaint_results", exist_ok=True)

input_image = Image.open("images/images_.jpg").convert("RGB")
input_image = input_image.resize((512, 512))

image_np = np.array(input_image)
brightness = np.mean(image_np, axis=2)
threshold = 247
mask = (brightness > threshold).astype(np.uint8) * 255
mask_image = Image.fromarray(mask)
mask_image.save("inpaint_results/my_mask.png")

pipe1 = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16,
    safety_checker=None,
    use_auth_token=hf_token
).to("cuda")

result1 = pipe1(
    prompt="a lush green forest, trees, detailed nature background, high quality",
    image=input_image,
    mask_image=mask_image,
    num_inference_steps=50,
    guidance_scale=7.5,
)
result1.images[0].save("inpaint_results/result_model_1_runwayml.png")

pipe2 = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
    use_auth_token=hf_token
).to("cuda")

result2 = pipe2(
    prompt="a lush green forest, trees, detailed nature background, high quality, photorealistic",
    image=input_image,
    mask_image=mask_image,
    num_inference_steps=50,
    guidance_scale=7.5,
)
result2.images[0].save("inpaint_results/result_model_2_v1-5.png")

pipe3 = StableDiffusionInpaintPipeline.from_pretrained(
    "dreamlike-art/dreamlike-photoreal-2.0",
    torch_dtype=torch.float16,
    safety_checker=None,
    use_auth_token=hf_token
).to("cuda")

result3 = pipe3(
    prompt="a lush green forest, trees, detailed nature background, high quality, photorealistic",
    image=input_image,
    mask_image=mask_image,
    num_inference_steps=50,
    guidance_scale=7.5,
)
result3.images[0].save("inpaint_results/result_model_3_dreamlike.png")