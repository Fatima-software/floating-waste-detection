# Deep Learning-Based Detection of Floating Waste on Water Surfaces

CpE 439 Deep Learning, Kuwait University, Fall 2026-2027

**Team:** Fatemah Alhashemi, Batoul Alshammari, Hanan Alhashemi

## Question

Does a fine-tuned YOLOv8n detector outperform a simple OpenCV contour baseline at locating floating waste in water-surface images, and does data augmentation improve detection?

## Results

Test set (158 images, used once):

|Model|mAP@0.5|Precision|Recall|Macro-F1|
|-|-|-|-|-|
|OpenCV baseline|at most 0.033\*|0.0012|0.0181|0.0024|
|YOLOv8n, fine-tuned, augmentation ON|0.3576|0.5048|0.4090|0.4175|

\* The baseline gives no confidence scores, so this is an upper limit: its mean class recall.

Validation set (315 images, seed 0, 50 epochs):

|Configuration|mAP@0.5|mAP@0.5:0.95|Macro-F1|
|-|-|-|-|
|Reference: fine-tuned, augmentation OFF|0.2600|0.0717|0.3488|
|Comparison 1: frozen backbone, augmentation OFF|0.2472|0.0754|0.3040|
|Comparison 2: fine-tuned, augmentation ON|0.4022|0.1277|0.4278|

Precision, recall and Macro-F1 use IoU >= 0.5. YOLOv8n uses a confidence threshold of 0.20, chosen on validation.

## Files

|File|Content|
|-|-|
|`baseline.ipynb`|Data checks, OpenCV baseline, reference YOLOv8n model, early error analysis|
|`experiments.ipynb`|Two controlled comparisons, final test evaluation, final error analysis|
|`best.pt`|Weights of the final model (fine-tuned, augmentation ON, seed 0)|
|`requirements.txt`|Library versions|

## Dataset

Floating Waste and Aquatic Vegetation Dataset, I. F. Radam et al., Mendeley Data V2, licence CC BY 4.0:
https://data.mendeley.com/datasets/j26w4m645z/2

It has 1,577 images and 5,792 boxes in two classes (`floating\_waste`, `river\_vegetation`). We use the original split: 1,104 train, 315 validation, 158 test. The ZIP is 1.64 GB, so it is not stored in this repository.

## Setup

1. Download the dataset ZIP from the link above.
2. Put it in Google Drive at
`MyDrive/CpE439/Dataset/Floating Waste and River Vegetation Dataset.zip`
3. Open the notebooks in Google Colab and select a T4 GPU (Runtime > Change runtime type).
4. The notebooks install Ultralytics. Colab already has the other libraries. To match our versions, run `pip install -r requirements.txt`.

## Reproduce the test result (no training)

1. Put `best.pt` in Google Drive at
`MyDrive/CpE439/Runs/yolov8n\_finetune\_augon\_seed0/weights/best.pt`
2. Open `experiments.ipynb` and run the cells that mount Drive, extract the data, and define these functions:
`opencv\_detect`, `load\_ground\_truth`, `calculate\_iou`, `calculate\_metrics`, `evaluate\_opencv`, `predict\_cache\_safe`, `match\_image`, `evaluate\_cached`.
3. Run the cell that sets `runs\_folder`, `yolo\_yaml`, `IMG\_SIZE`, `BATCH` and `DEVICE` (first cell of section 3, with `RUN\_TRAINING = False`).
4. Run the cell `Cell 3 - FINAL TEST EVALUATION`. It took about one minute on a T4.

## Train again

1. In `baseline.ipynb`, set `RUN\_TRAINING = True` and run the notebook in order. This trains the reference model.
2. In `experiments.ipynb`, run the notebook in order. This trains the two comparison runs.

Each run takes about 35 minutes on a Tesla T4. Training with an existing run name replaces its saved files, so use a new `run\_name` to keep them.

## Settings

|Setting|Value|
|-|-|
|Model|YOLOv8n, COCO-pretrained (`yolov8n.pt`)|
|Input size|416 x 416|
|Epochs, batch size|50, 16|
|Optimiser|AdamW, learning rate 0.001667 (`optimizer=auto`)|
|Seed|0, with `deterministic=True`|
|Frozen run|`freeze=10`|
|OpenCV baseline|minimum area 260, saturation threshold 55, green ratio 0.20|

## Known limits

* Each configuration was trained with one seed only.
* The Ultralytics version was 8.4.215 for the reference model, 8.4.228 for the comparison runs and 8.4.242 for the final test.
* The reference run was later repeated and stopped after 9 epochs. `experiments.ipynb` therefore shows 0.2648 for it. The table above uses the complete 50-epoch result from `baseline.ipynb` (0.2600).
* The final model still misses about 59% of the test objects.

## Credits

* YOLOv8n model, pretrained weights, training and mAP code: [Ultralytics](https://github.com/ultralytics/ultralytics)
* Image processing: OpenCV
* Other libraries: PyTorch, NumPy, pandas, Matplotlib



