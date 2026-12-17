# GAN Image Denoiser

Autoencoder and conditional GAN trained from scratch (TensorFlow/Keras) to remove noise from images.
Training happens on Kaggle (`notebooks/denoise_gan_v2.ipynb`), the web app runs locally.

## Setup
1. `pip install -r requirements.txt`  (TensorFlow 2.21.0 matches the Kaggle version)
2. Put the trained files in `models/`:
   - `generator_ae_best.keras`
   - `generator_gan_last.keras`
3. From this folder run: `uvicorn app.main:app --reload`
4. Open http://127.0.0.1:8000

## Folders
- `notebooks/` Kaggle training notebooks
- `models/` trained generators (downloaded from Kaggle)
- `denoise_model.py` generator definition, tiled denoising, sharpening
- `app/` FastAPI backend (`main.py`, `predict.py`) and the web page (`static/`)
- `test_images/` sample noisy images
- `results/` PSNR/SSIM tables, curves, sample grids for the report
