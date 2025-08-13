import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import simple_slice_viewer as ssv
import SimpleITK as sikt
import nibabel as nib
import cv2 

# def load_and_prepare_image(file_path):
#     # Load the NIfTI file
#     img = nib.load(file_path)
    
#     # Get the image data as a NumPy array
#     volume_data = img.get_fdata()
    
#     # Check the shape and type
#     print("Shape:", volume_data.shape)
#     print("Data type:", volume_data.dtype)
#     print("Labels:", np.unique(volume_data))
    
#     # Normalize the image data to 0-1
#     volume_data = (volume_data - np.min(volume_data)) / (np.max(volume_data) - np.min(volume_data))
    
#     # Convert to PyTorch tensor and add batch dimension
#     image_tensor = torch.from_numpy(volume_data).unsqueeze(0).unsqueeze(0)  # Shape: 1*1*H*W*D
    
#     return image_tensor



device = torch.device('cuda:0') # 'cpu', 'cuda'
dtype = torch.bfloat16 # or bfloat16, float16, float32

model_name_or_path = '/home/mamba/ML_project/Testing/Huy/volume_seg/weight/m3d'
proj_out_num = 256
image_np = np.load("/home/mamba/ML_project/Testing/Huy/volume_seg/dataset/m3d_ref_seg/M3D_RefSeg_npy/s0000/ct.npy")
image_tensor = torch.from_numpy(image_np).unsqueeze(0).to(dtype=dtype, device=device)
# Prepare your 3D medical image:
# 1. The image shape needs to be processed as 1*32*256*256, consider resize and other methods.
# 2. The image needs to be normalized to 0-1, consider Min-Max Normalization.
# 3. The image format needs to be converted to .npy 
# 4. Although we did not train on 2D images, in theory, the 2D image can be interpolated to the shape of 1*32*256*256 for input.
# image_path = "./Data/data/examples/example_03.npy"

model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    torch_dtype=dtype,
    device_map=device,
    trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(
    model_name_or_path,
    model_max_length=512,
    padding_side="right",
    use_fast=False,
    trust_remote_code=True
)

model = model.to(device=device)

# image_path = "/home/mamba/ML_project/Testing/Huy/volume_seg/dataset/m3d_ref_seg/M3D_RefSeg/s0000/ct.nii.gz"
# image_tensor = load_and_prepare_image(image_path)[:,:, :292]
print('image_tensor shape:', image_tensor.shape)

question = "Can you provide a caption consists of findings for this medical image?"
# question = "What is liver in this image? Please output the segmentation mask."
# question = "What is liver in this image? Please output the box."

image_tokens = "<im_patch>" * proj_out_num
input_txt = image_tokens + question
input_id = tokenizer(input_txt, return_tensors="pt")['input_ids'].to(device=device)

# image_np = np.load(image_path)
# image_pt = torch.from_numpy(image_np).unsqueeze(0).to(dtype=dtype, device=device)

# generation = model.generate(image_pt, input_id, max_new_tokens=256, do_sample=True, top_p=0.9, temperature=1.0)
generation, seg_logit = model.generate(image_tensor, input_id, seg_enable=True, max_new_tokens=256, do_sample=True, top_p=0.9, temperature=1.0)

generated_texts = tokenizer.batch_decode(generation, skip_special_tokens=True)
# seg_mask = (torch.sigmoid(seg_logit) > 0.2) * 1.0
sigmoid_seg_mask = torch.sigmoid(seg_logit)
# seg_mask = (sigmoid_seg_mask - torch.min(sigmoid_seg_mask)) / (torch.max(sigmoid_seg_mask) - torch.min(sigmoid_seg_mask))


seg_mask = sigmoid_seg_mask.to(dtype=torch.float16).cpu()  # Convert to float32 for saving
print('question', question)
print('generated_texts:', generated_texts[0])

output_img = seg_mask.cpu().numpy()[0, 0]  # Assuming the first channel is the mask
print(np.mean(output_img), np.min(output_img), np.max(output_img))
output_img = (output_img * 255).astype(np.uint8)  # Convert to
# output_img = np.transpose(output_img, (1, 2, 0))  # Transpose to HWC format
# mean_mask = np.mean(output_img, axis = -1)
# print('output_img shape:', mean_mask.shape)
print("seg mask shape:", seg_mask.shape)
# cv2.imwrite('output_mask.png', mean_mask)
seg_res = "./res/"
for i in range(output_img.shape[0]):
    mask = output_img[i, :, :]*255
    print('mask shape:', mask.shape, "mask mean:", np.mean(mask))
    # mask = np.transpose(mask, (1, 0))  # Transpose to HWC format
    cv2.imwrite(seg_res + f"mask_{i}.png", mask)  # Save each slice as a separate image
# image = sikt.GetImageFromArray(image_np)
# ssv.display(image)
# seg = sikt.GetImageFromArray(seg_mask.cpu().numpy()[0])
# ssv.display(seg)