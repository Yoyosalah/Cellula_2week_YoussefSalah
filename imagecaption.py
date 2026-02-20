from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained("microsoft/git-base-coco")
model = AutoModelForCausalLM.from_pretrained("microsoft/git-base-coco").to(device)

def get_image_caption(raw_image):
    if raw_image.mode != "RGB":
        raw_image = raw_image.convert("RGB")
    inputs = processor(images=raw_image, return_tensors="pt").to(device)
    generated_ids = model.generate(**inputs, max_length=50)
    caption = processor.batch_decode(generated_ids,skip_special_tokens=True )[0]
    
    return caption