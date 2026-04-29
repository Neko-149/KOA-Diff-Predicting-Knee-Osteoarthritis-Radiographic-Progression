# KOA-Diff

This is the official repository for **KOA-Diff**, an end-to-end multimodal knee radiographs prediction framework for osteoarthritis.

## Environment Setup

Use the provided `environment.yml` to create the conda environment:

```bash
conda env create -f environment.yml
conda activate KOA-Diff
```

## Data Preparation

Organize your data as follows:

```
root_to_data/
├── baseline/
│   └── patients_case_id/
│       ├── left_crop.png
│       ├── right_crop.png
│       ├── left_crop_mask.png
│       └── right_crop_mask.png
├── 24m/...
├── 48m/...
├── 72m/...
├── 96m/...
└── baseline_MRI_SAG_IW_TSE/...
```

## Training

Run training with:

```
python main.py --base {path_to_training_config} -t --gpus 0,1,...
```

## Testing

Run testing with:

```
python main.py --base {path_to_testing_config} --gpus 0,
```

## License

This project is released under the MIT License.

------

## Citation

If you use KOA-Diff in your research, please cite this repository.