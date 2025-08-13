import pandas as pd 
import torch
import numpy as np
import cv2
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from Bench.eval.metrics import BinaryDice
import os
from tqdm import tqdm
import csv
import os
import evaluate
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score

bleu = evaluate.load("bleu")
meteor = evaluate.load('meteor')

def calculate_rouge_score(reference, hypothesis):
    """
    Calculate the ROUGE score between a reference and a hypothesis.

    Args:
        reference (str): The reference text.
        hypothesis (str): The hypothesis text.

    Returns:
        float: The ROUGE score.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return scores['rouge1'].fmeasure

def print_model_parameters(model):
    """
    Print the number of trainable parameters in the model.
    
    Args:
        model (torch.nn.Module): The model to analyze.
    """
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params / 1e6:.2f}M")

def normalize_min_max(image, min_val=0.0, max_val=1.0):
    """
    Normalize a 3D image to a specified range using min-max normalization.
    
    Args:
        image (np.ndarray): Input 3D image array.
        min_val (float): Minimum value of the normalized range.
        max_val (float): Maximum value of the normalized range.
        
    Returns:
        np.ndarray: Normalized 3D image.
    """
    image_min = np.min(image)
    image_max = np.max(image)
    
    if image_max - image_min == 0:
        return np.zeros_like(image)  # Avoid division by zero
    
    normalized_image = (image - image_min) / (image_max - image_min)
    normalized_image = normalized_image * (max_val - min_val) + min_val
    return normalized_image

def load_image(
    image_path    
):
    
    """
    Load a 3D image from a .npy file and return it as a NumPy array.
    
    Args:
        image_path (str): Path to the .npy file containing the 3D image.
        
    Returns:
        np.ndarray: Loaded 3D image data.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    image_data = np.load(image_path)
    print("Image shape:", image_data.shape)
    # if len(image_data.shape) != 3:
        # raise ValueError(f"Expected a 3D image, but got shape: {image_data.shape}")
    image_data = normalize_min_max(image_data, 0.0, 1.0)  # Normalize to [0, 1]
    image_tensor = torch.from_numpy(image_data).unsqueeze(0).to(dtype=dtype, device=device)
    print("Image tensor shape:", image_tensor.shape)
    return image_tensor

def infer_segmentation_mask(model, text, tokenizer, image_tensor, seg_threshold=0.2, proj_out_num=256, device = "cuda"):
    """
    Run inference using the model on the given image and input IDs.

    Args:
        model (torch.nn.Module): Pretrained M3D model.
        input_ids (torch.Tensor): Tokenized question tensor. Shape: [1, seq_len].
        image_tensor (torch.Tensor): 3D image tensor. Shape: [1, 32, 256, 256].
        seg_threshold (float): Threshold to binarize the segmentation mask.

    Returns:
        Tuple[List[str], np.ndarray]: (Generated texts, segmentation mask as numpy array [D, H, W]).
    """

    input_txt = "<im_patch>" * proj_out_num + text
    input_ids = tokenizer(input_txt, return_tensors="pt")['input_ids'].to(device)
    model.eval()
    model.to(device)
    image_tensor = image_tensor.to(device)  # Add batch dimension

    print("Input IDs shape:", input_ids.shape, "Image tensor shape:", image_tensor.shape)

    with torch.no_grad():
        generation, seg_logit = model.generate(
            image_tensor,
            input_ids,
            seg_enable=True,
            max_new_tokens=256,
            do_sample=True,
            top_p=0.9,
            temperature=1.0
        )

        generated_texts = tokenizer.batch_decode(generation, skip_special_tokens=True)

        # Get segmentation mask
        sigmoid_seg_mask = torch.sigmoid(seg_logit)
        seg_mask = sigmoid_seg_mask > seg_threshold  # Binary mask
        seg_mask = seg_mask.to(dtype=torch.float32).cpu()[0, 0]  # Shape: [D, H, W]

        return generated_texts, seg_mask

def visualize(groundtruth_mask, seg_mask, save_path):

    """
    Visualize the segmentation masks and save them as images.
    
    Args:
        groundtruth_mask (np.ndarray): Ground truth segmentation mask.
        seg_mask (np.ndarray): Predicted segmentation mask.
        save_path (str): Path to save the visualization images.
    """
    os.makedirs(save_path, exist_ok=True)
    
    for i in range(groundtruth_mask.shape[0]):
        gt_slice = groundtruth_mask[i, :, :]
        seg_slice = seg_mask[i, :, :]
        
        gt_image = (gt_slice * 255).astype(np.uint8)
        seg_image = (seg_slice * 255).astype(np.uint8).transpose(1, 0)  # Transpose to match the original orientation
        
        concat_vis_image = np.concatenate((gt_image, seg_image), axis=1)
        cv2.imwrite(os.path.join(save_path, f"slice_{i}.png"), concat_vis_image)
        # cv2.imwrite(os.path.join(save_path, f"gt_slice_{i}.png"), gt_image)
        # cv2.imwrite(os.path.join(save_path, f"seg_slice_{i}.png"), seg_image)

def load_mask(mask_path):
    """
    Load a segmentation mask from a .npy file and return it as a NumPy array.
    
    Args:
        mask_path (str): Path to the .npy file containing the segmentation mask.
        
    Returns:
        np.ndarray: Loaded segmentation mask data.
    """
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    
    mask_data = np.load(mask_path)
    # if len(mask_data.shape) != 3:
        # raise ValueError(f"Expected a 3D mask, but got shape: {mask_data.shape}")

    mask_data = torch.from_numpy(mask_data).unsqueeze(0)
    
    return mask_data

# def load_json(json_path):

csv_dst = "benchmark.csv"
root_npy_image = "/home/mamba/ML_project/Testing/Huy/volume_seg/dataset/m3d_ref_seg/M3D_RefSeg_npy"
df = pd.read_csv("/home/mamba/ML_project/Testing/Huy/volume_seg/dataset/m3d_ref_seg/M3D_RefSeg_test.csv")
model_name_or_path = '/home/mamba/ML_project/Testing/Huy/volume_seg/weight/m3d'
dtype = torch.bfloat16  # or bfloat16, float16, float32
device = torch.device('cuda:0')  # 'cpu', 'cuda'
bin_dice = BinaryDice()
print(df.head(3))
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
print(model)
print_model_parameters(model)


list_dice_score = []
res = []

list_bleu_score = []
list_rouge_score = []
list_meteor_score = []

writer = csv.writer(open(csv_dst, 'w', newline=''))
writer.writerow(['index', 'question', 'generated_texts', "groundtruth", "mask_path", 'dice_score', "bleu_score", "rouge_score", "meteor_score", "visualization_path"])
save_dir = "./res/"
os.makedirs(save_dir, exist_ok=True)

for index, row in df.iterrows():
    image_path = os.path.join(root_npy_image, row['Image'].replace('.nii.gz', '.npy'))
    print("Processing image:", image_path)
    image_tensor = load_image(image_path)
    groundtruth_mask = load_mask(os.path.join(root_npy_image, row['Mask'].replace('.nii.gz', '.npy')))

    question = row['Question']
    groundtruth_text = row['Answer']
    print(f"Processing {index+1}/{len(df)}: {question}")
    
    generated_texts, seg_mask = infer_segmentation_mask(model, question, tokenizer, image_tensor, proj_out_num=256, device=device)
    groundtruth_mask = groundtruth_mask.cpu()[0, 0]  # Convert to numpy array
    rouge_score = calculate_rouge_score(groundtruth_text, generated_texts[0])
    meteor_score_value = meteor.compute(predictions=[generated_texts[0]], references=[[groundtruth_text]])
    bleu_score = bleu.compute(predictions=[generated_texts[0]], references=[[groundtruth_text]])
    
    list_bleu_score.append(bleu_score['bleu'])
    list_rouge_score.append(rouge_score)
    list_meteor_score.append(meteor_score_value['meteor'])

    print("Seg mask:", seg_mask.shape, groundtruth_mask.shape)
    visualize(groundtruth_mask.cpu().numpy(), seg_mask.cpu().numpy(), os.path.join(save_dir, f"visualization_{index}"))

#     # seg_mask = seg_mask# Convert to numpy array
    print("Seg mask:", seg_mask.shape, groundtruth_mask.shape)

    dice_score = bin_dice(seg_mask, groundtruth_mask.cpu())
    
    print(f"Dice Score for index {index}: {dice_score:.4f}")
    list_dice_score.append(dice_score)
    writer.writerow([index, question, generated_texts[0], groundtruth_text, row['Mask'].replace('.nii.gz', '.npy'), dice_score, bleu_score["bleu"], rouge_score, meteor_score_value["meteor"], os.path.join(save_dir, f"visualization_{index}")])

print(f"Average Dice Score: {np.mean(list_dice_score):.4f}")
print(f"Average BLEU Score: {sum(list_bleu_score)/len(list_bleu_score):.4f}")
print(f"Average ROUGE Score: {sum(list_rouge_score)/len(list_rouge_score):.4f}")
print(f"Average METEOR Score: {sum(list_meteor_score)/len(list_meteor_score):.4f}")


# print(f"Average Dice Score: {np.mean(list_dice_score):.4f}")

    # Save segmentation mask
    # mask_save_path = os.path.join("./res/", f"mask_{index}.npy")
    # np.save(mask_save_path, seg_mask)


    
    # Calculate and print binary dice score
    # if 'mask' in row:
        # true_mask_path = os.path.join(root_npy_image, row['mask'])
        # true_mask = np.load(true_mask_path)
        # dice_score = bin_dice(seg_mask, true_mask)
        # print(f"Dice Score for index {index}: {dice_score:.4f}")




# print(df.head(5))
# print("Number of rows:", len(df))
