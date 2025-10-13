## Fine-tuning workflow for OpenVision (practical guide)

This guide helps you prepare a dataset, fine-tune a pretrained torchvision model,
export it, and serve it with the OpenVision inference server. It's written as a
short step-by-step checklist with copy/paste commands and links to sample data.

Prerequisites
- Python >= 3.11
- PyTorch and torchvision: `pip install torch torchvision`
- Optional but recommended: CUDA-capable GPU and recent NVIDIA drivers
- (Optional) `tqdm` for progress bars during training: `pip install tqdm`

What the server expects (input format)
- Image file types: JPEG, PNG, WebP (multipart form upload field name `file`).
- Images must be RGB (3 channels). The server converts grayscale to RGB, but
  training and evaluation should use RGB images when possible.
- Preprocessing: ImageNet normalization (mean=[0.485,0.456,0.406],
  std=[0.229,0.224,0.225]) and a CenterCrop to `model_input_size` (default 224).
  Set `app/config.py` `model_input_size` to match training input size.

Dataset layout (ImageFolder)
The training script expects data organized like this:

```
data/
  train/
    class1/
      img001.jpg
      img002.jpg
    class2/
      img003.jpg
  val/
    class1/
    class2/
```

Where to get sample datasets (no signup required)
- Oxford-IIIT Pet (animals): https://www.robots.ox.ac.uk/~vgg/data/pets/
- Flowers (Oxford 102): https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- Food-101 (food categories): https://data.vision.ee.ethz.ch/cvl/food-101/
- Kaggle datasets (many domains): https://www.kaggle.com/datasets
- TensorFlow Datasets (catalog of canonical datasets):
  https://www.tensorflow.org/datasets/catalog/overview

Quick download example (Oxford-IIIT Pet)
1. Create directories and download images:

```bash
mkdir -p data/{train,val}
cd data
wget https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
tar xzf images.tar.gz
# images/ will be extracted. You need to split images by class into train/val
```

2. For a quick smoke test you can manually copy a small number of images per
   class into `data/train/<class>` and `data/val/<class>` rather than full splits.

Expected input sizes and backbones
- `model_input_size` (in `app/config.py`) should match training size:
  - EfficientNet-B0 / ResNet50: 224
  - EfficientNet-B4: 380
- Feeding images at a different size than training may reduce accuracy.

Quick fine-tuning (copy/paste)
1. Make sure your dataset follows ImageFolder layout (see above).

2. Run the training script (example uses EfficientNet-B4):

```bash
python scripts/train_finetune.py \
  --data-dir ./data \
  --model efficientnet_b4 \
  --epochs 10 \
  --batch-size 32 \
  --output ./checkpoints \
  --export-torchscript
```

3. After training you'll find a best checkpoint and optionally a TorchScript
   (`.pt`) file in `./checkpoints` (e.g. `efficientnet_b4_best.pt`).

4. Configure the server to use the exported model and restart:
- Set `AppConfig.trained_model_path` (or `APP_TRAINED_MODEL_PATH` env) to the
  exported TorchScript `.pt` file.
- Set `AppConfig.model_input_size` and `AppConfig.model_name` to the values
  used during training.

Example environment and restart (local dev):

```bash
export APP_TRAINED_MODEL_PATH=./checkpoints/efficientnet_b4_best.pt
export APP_MODEL_NAME=efficientnet_b4
export APP_MODEL_INPUT_SIZE=380
# restart server (if using uvicorn locally)
pkill -f "uvicorn app.main:app" || true
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Validate serving with a sample image

```bash
curl -X POST "http://localhost:8000/v1/predict" -F "file=@./some_test_image.jpg"
```

The server response includes `labels`, `confidences`, and `model` fields. Use
a handful of validation images to ensure predictions look reasonable before
routing production traffic to the new model.

Tips, common pitfalls and best practices
- Match `model_input_size` between training and serving exactly.
- If you want CPU inference but need lower latency, consider export to ONNX and
  run on an optimized runtime (ONNX Runtime with OpenVINO, or TensorRT on
  NVIDIA GPUs).
- Quantization (dynamic or static) reduces model size and CPU latency but may
  slightly reduce accuracy — run accuracy checks before enabling in production.
- If your classes are imbalanced, use the weighted sampler helper
  `app/utils/dataset.py:create_weighted_sampler` or add more data for minority
  classes.
- Prefer fine-tuning the final layers first (freeze base) and then unfreeze for
  full fine-tuning if your dataset is small.

Useful references
- TorchVision models and docs: https://pytorch.org/vision/stable/models.html
- ImageFolder dataset docs: https://pytorch.org/vision/stable/datasets.html#imagefolder
- Oxford-IIIT Pet dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Flowers-102 dataset: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- Kaggle datasets: https://www.kaggle.com/datasets
- TFDS catalog: https://www.tensorflow.org/datasets/catalog/overview

Want help bootstrapping?
- I can add a small helper script to download and split Oxford-IIIT Pet into
  `train/val` and prepare a minimal dataset for a quick sanity-check training
  run. Say `yes` and I will add it.


