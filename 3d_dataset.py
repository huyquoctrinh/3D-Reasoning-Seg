import torch
from torch.utils.data import Dataset, DataLoader
import os
import json
import numpy as np

class TotalSegmentatorDataset(Dataset):
    def __init__(self, image_dir, label_dir, text_file, tokenizer, transform=None):
        """
        Args:
            image_dir (str): Directory with all the images.
            label_dir (str): Directory with all the labels.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.text_file = text_file
        self.tokenizer = tokenizer
        self.transform = transform
        with open(text_file, 'r') as f:
            self.text_data = json.load(f)
        # self.list_id = [entry['image_id'] for entry in self.text_data]

    def process_text(self, conversations):
        text = ""
        for conv in conversations:
            if conv['from'] == 'human':
                text += "Human: " + conv['value'] + " "
            elif conv['from'] == 'assistant':
                text += "Assistant: " + conv['value'] + " "
        return text.strip()

    def __len__(self):
        return len(self.text_data)

    def __getitem__(self, idx):
        
        annotations = self.text_data[idx]

        case_id = annotations['image_id']
        conv = annotations['conversations']
        text = self.process_text(conv)

        token_ids = self.tokenizer(text, return_tensors="pt")['input_ids'].squeeze(0)

        img_mask_id = case_id.split("_")[0]
        img_name = os.path.join(self.image_dir, img_mask_id + "_ct.npy")
        label_name = os.path.join(self.label_dir, img_mask_id + "_mask.npy")
        image = np.load(img_name)
        label = np.load(label_name)
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        
        return {
            "image": torch.from_numpy(sample['image']).float(),
            "label": torch.from_numpy(sample['label']).float(),
            "input_ids": token_ids,
            "case_id": case_id
        }
    
def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    input_ids = torch.nn.utils.rnn.pad_sequence([item['input_ids'] for item in batch], batch_first=True, padding_value=0)
    case_ids = [item['case_id'] for item in batch]
    return {
        "image": images,
        "label": labels,
        "input_ids": input_ids,
        "case_id": case_ids
    }

def get_dataloader(image_dir, label_dir, text_file, tokenizer, transform=None, batch_size=4, shuffle=True, num_workers=4):
    dataset = TotalSegmentatorDataset(image_dir, label_dir, text_file, tokenizer, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_fn)
    return dataloader

if __name__ == "__main__":
    from transformers import AutoTokenizer
    image_dir = "/home/mamba/ML_project/Testing/Huy/volume_seg/M3D/total_segmentator_np/images"
    label_dir = "/home/mamba/ML_project/Testing/Huy/volume_seg/M3D/total_segmentator_np/labels"
    text_file = "/home/mamba/ML_project/Testing/Huy/volume_seg/qwen3_8b_results_fixed_v3.json"
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen-7B-Chat", use_fast=False, trust_remote_code=True)
    dataloader = get_dataloader(image_dir, label_dir, text_file, tokenizer, batch_size=2, shuffle=True, num_workers=2)
    for batch in dataloader:
        print(batch['image'].shape, batch['label'].shape, batch['input_ids'].shape, batch['case_id'])
        break