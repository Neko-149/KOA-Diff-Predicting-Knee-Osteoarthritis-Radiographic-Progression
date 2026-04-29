import os
import torch
import numpy as np
from PIL import Image
import csv
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class OAIKneeBase(Dataset):
    def __init__(self, data_root, meta_root, size=None, mode="train", interpolation="bicubic", channel=3, flip=False, mask=False, month="m", MRI_seq=False, MRI_key=None):
        self.data_root = data_root
        self.meta_root = meta_root
        self.size = size
        self.interpolation = {
            "linear": Image.LINEAR,
            "bilinear": Image.BILINEAR,
            "bicubic": Image.BICUBIC,
            "lanczos": Image.LANCZOS,
        }[interpolation]
        # self.flip_transform = transforms.RandomHorizontalFlip(p=0.5)
        self.flip = flip
        self.channel = channel
        self.mask = mask
        self.month = month
        self.MRI_seq = MRI_seq
        if self.MRI_seq:
            assert MRI_key in ["SAG_IW_TSE", "COR_MPR", "SAG_IW_TSE_crop"]
            self.MRI_key = MRI_key
        self.meta_info = self._load_meta_info()
        
        # Extract case IDs that exist in both baseline and xx m folders
        self.valid_cases = self._get_valid_cases(MRI_seq=True)

        assert mode in ["train", "valid", "test"]
        total_cases = len(self.valid_cases)
        print(f"total cases: {total_cases}")
        split_index = total_cases * 4 // 6

        #TODO: define your split strategy here. The current implementation uses the same cases for all modes, which is not ideal for training and evaluation.
        if mode == "train":
            selected_cases = self.valid_cases
        elif mode == "valid":
            selected_cases = self.valid_cases
        elif mode == "test":
            selected_cases = self.valid_cases
        
        self.processed_meta = self._preprocess_meta_info(selected_cases)

        self.examples = []
        for case_id in selected_cases:
            self.examples.append({
                'case_id': case_id["id"],
                'crop': case_id["crop"],
            })
                
        self._length = len(self.examples)

    def _preprocess_meta_info(self, selected_cases):
        """Preprocess meta information, apply min-max normalization to age, bmi, sex, race"""
        processed_meta = {}
        meta_values = {
            'AGE00': [],
            'BMI00': [],
            'RACE': [],
            'SEX': []
        }
        
        # Collect all values for normalization from the entire dataset
        for case_id in self.meta_info:
            meta = self.meta_info[case_id]
            for key in meta_values:
                meta_values[key].append(meta[key])
                
        # Calculate min and max values for each feature
        self.meta_min_max = {}
        for key in meta_values:
            values = np.array(meta_values[key])
            self.meta_min_max[key] = {
                'min': np.min(values),
                'max': np.max(values)
            }
            
        # Normalize meta information for each case
        for case_id in selected_cases:
            meta = self.meta_info[case_id["id"]]
            normalized_features = []
            
            # Normalize each feature in order
            for key in ['AGE00', 'BMI00', 'SEX', 'RACE']:
                value = meta[key]
                min_val = self.meta_min_max[key]['min']
                max_val = self.meta_min_max[key]['max']
                normalized = (value - min_val) / (max_val - min_val)
               
                normalized_features.append(normalized)
                
            processed_meta[case_id["id"]] = np.array([normalized_features], dtype=np.float32)
            
        return processed_meta

    def _load_meta_info(self):
        meta_info = {}
        with open(self.meta_root, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                case_id = row['ID']
                # Check if all fields have values
                age = float(row['AGE00']) if row['AGE00'] else None
                bmi = float(row['BMI00']) if row["BMI00"] else None 
                race = float(row['RACE']) if row['RACE'] != '.' else None
                sex = float(row["SEX"]) if row["SEX"] != '.' else None
                
                # Only add to meta_info if all fields are not None
                if all(x is not None for x in [age, bmi, race, sex]):
                    meta_info[case_id] = {
                        "AGE00": age,
                        "BMI00": bmi,
                        "RACE": race,
                        "SEX": sex
                    }
        return meta_info
    
    def _get_valid_cases(self, MRI_seq=False):
        baseline_dir = os.path.join(self.data_root, "baseline")
        m_dir = os.path.join(self.data_root, self.month)

        # Filter cases that have images ending with "right_crop.png" in both baseline and 48m folders
        case_ids = []
        for case_id in os.listdir(baseline_dir):
            if os.path.isdir(os.path.join(baseline_dir, case_id)) and os.path.isdir(os.path.join(m_dir, case_id)) and case_id in self.meta_info:
                for crop in ["left_crop", "right_crop"]:
                    if self._has_required_images(baseline_dir, m_dir, case_id, crop):
                        case_ids.append({"id": case_id, "crop": crop})

        remove_list = []
        if MRI_seq:
            for case_id in case_ids:
                seq_name = self.MRI_key + "_LEFT" if case_id["crop"] == "left_crop" else self.MRI_key + "_RIGHT"
                MRI_dir_path = os.path.join(self.data_root, "baseline_MRI_" + self.MRI_key, case_id["id"], seq_name)
                if not os.path.exists(MRI_dir_path):
                    # print(f"Path {MRI_dir_path} does not exist.")
                    remove_list.append(case_id)

        for case_id in remove_list:
            case_ids.remove(case_id)
            
        return case_ids

    def _has_required_images(self, baseline_dir, m_dir, case_id, crop):
        # Check for images ending with "right_crop.png" in both baseline and xx m directories
        assert crop in ['left_crop', 'right_crop']
        baseline_imgs = [
            f for f in os.listdir(os.path.join(baseline_dir, case_id))
            if f.endswith(f"{crop}_equalized_new.png")
        ]
        m_imgs = [
            f for f in os.listdir(os.path.join(m_dir, case_id))
            if f.endswith(f"{crop}_equalized_new.png")
        ]
        return len(baseline_imgs) == 1 and len(m_imgs) == 1

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        example = self.examples[idx]
        case_id = example['case_id']
        crop = example['crop']
        # flip = example['flip']

        baseline_img_path = os.path.join(self.data_root, "baseline", case_id)
        m_img_path = os.path.join(self.data_root, self.month, case_id)

        # Build the file name for the corresponding cropped image
        baseline_image_filename = f"{crop}_equalized_new.png"
        m_image_filename = f"{crop}_equalized_new.png"

        # Build the full image path
        baseline_image_path = os.path.join(baseline_img_path, baseline_image_filename)
        m_image_path = os.path.join(m_img_path, m_image_filename)

        # Load and process images
        baseline_image = self._load_and_process_image(baseline_image_path)
        m_image = self._load_and_process_image(m_image_path)

        if self.mask:
            baseline_mask_filename = f"{crop}_equalized_new_mask_big.png"
            baseline_mask_path = os.path.join(baseline_img_path, baseline_mask_filename)
            baseline_mask = self._load_and_process_image(baseline_mask_path)

        # Random flip
        if self.flip:
            if np.random.rand() > 0.5:
                baseline_image = np.fliplr(baseline_image).copy()
                m_image = np.fliplr(m_image).copy()
                if self.mask:
                    baseline_mask = np.fliplr(baseline_mask).copy()
                    # m_mask = np.fliplr(m_mask).copy()
        
        if self.MRI_seq:
            baseline_MRI = self._load_and_process_MRI(self.data_root, case_id, crop)

        result = {
            "baseline": baseline_image,
            self.month: m_image,
            "metainfo": self.processed_meta[case_id],
            "case_id": case_id,
            "crop": crop,
        }
        
        if self.mask:
            result["baseline_mask"] = baseline_mask

        if self.MRI_seq:
            result["MRI"] = baseline_MRI

        return result

    def _load_and_process_image(self, image_path):
        # Load the image and convert it to grayscale
        image = Image.open(image_path).convert("L")

        # Convert grayscale image to multi-channel
        image = np.array(image)

        # Resize the image
        if self.size is not None:
            image = Image.fromarray(image)
            image = image.resize((self.size, self.size), resample=self.interpolation)
            image = np.array(image)

        # Normalize to [-1, 1]
        image = (image / 127.5 - 1.0).astype(np.float32)
        image = np.stack([image] * self.channel, axis=-1)

        return image
   
    def _load_and_process_MRI(self, data_root, case_id, crop):
        seq = self.MRI_key + "_LEFT" if crop == "left_crop" else self.MRI_key + "_RIGHT"
        MRI_dir_path = os.path.join(data_root, "baseline_MRI_" + self.MRI_key, case_id, seq)

        MRI_image_path = os.listdir(MRI_dir_path)
        if self.MRI_key == "SAG_IW_TSE":
            MRI_image_path = sorted(os.listdir(MRI_dir_path))[len(os.listdir(MRI_dir_path)) // 2 - 10:len(os.listdir(MRI_dir_path)) // 2 + 10:2]
        elif self.MRI_key == "SAG_IW_TSE_crop":
            MRI_image_path = sorted(os.listdir(MRI_dir_path))[1:-1]
        elif self.MRI_key == "COR_MPR":
            MRI_image_path = sorted(os.listdir(MRI_dir_path))
        
        image_list = []
        for image_path in MRI_image_path:
            MRI_image = Image.open(os.path.join(MRI_dir_path, image_path)).convert("L")
            MRI_image = MRI_image.resize((224, 224), resample=self.interpolation)
            MRI_image = np.array(MRI_image)
            MRI_image = (MRI_image / 127.5 - 1.0).astype(np.float32)
            image_list.append(MRI_image)

        MRI_images = np.stack(image_list, axis=-1)  # [224,224,n]
        
        return MRI_images
    
class OAIKneeTrain(OAIKneeBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class OAIKneeValidation(OAIKneeBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
