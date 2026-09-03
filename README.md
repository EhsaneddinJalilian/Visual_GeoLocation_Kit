# Geolocation Test Kit

A small evaluation/test kit for comparing image geolocation methods on a common image dataset.

Two ways to use this:
1. **`geoloc_test_kit.py`** — quick single-image test, prints results to console
2. **`evaluate_pipeline.py`** — batch evaluation against a ground-truth Excel/CSV database, outputs accuracy metrics per method (use this one for real evaluation work)

**Methods available: `geoclip`, `streetclip`, `gaea`, `globe`.** Picarta and GeoVista have been removed (Picarta needs a paid/keyed external API; GeoVista needs a Tavily API key). All four remaining methods are fully free — no signup, no token, no paid tier.

All four methods run together, in one call, from a single dedicated conda environment. GLOBE is the exception operationally: its vLLM server runs in a **separate conda environment** because vLLM pins its own PyTorch/CUDA stack.

---

## Repository layout

```text
GeoLocation_testkit/
├── geoloc_test_kit.py
├── evaluate_pipeline.py
├── geoloc_methods.py
├── generate_report.py
├── requirements.txt
├── README.md
├── DATASET_LICENSE_CHECK.md
├── ground_truths/
│   └── ground_truth.example.csv
├── images/
│   └── .gitkeep
└── results/
    └── .gitkeep
```

The public repository is intentionally kept free of benchmark images, private/local datasets, model weights, and generated evaluation results. See **Public repository / security notes** below.

---

## Before you start

You will need:

- Linux or another environment capable of running the required PyTorch/CUDA stack
- Python 3.11
- Conda
- An NVIDIA GPU is strongly recommended for GeoCLIP/GAEA/GLOBE
- An NVIDIA driver/CUDA setup compatible with the PyTorch build you install
- Internet access for the first-time model downloads and Nominatim geocoding
- Git LFS for the GLOBE model

Check your GPU/driver setup with:

```bash
nvidia-smi
```

### Important: model downloads

The first run downloads large model files from Hugging Face:

- GeoCLIP: ~1.7 GB
- GAEA: ~15 GB
- GLOBE: ~15 GB

These weights are **not included in this GitHub repository** and should not be committed to it.

---

## Environment setup (do this first)

Use a fresh, dedicated env — don't reuse an env that has PyTorch Geometric or other packages pinned to an older torch build, since that will conflict with the torch version needed here.

```bash
conda create -n geoloc-eval python=3.11 -y
conda activate geoloc-eval

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 --break-system-packages
pip install "transformers==4.49.0" --break-system-packages
pip install geoclip pillow qwen-vl-utils accelerate peft openai geopy pandas openpyxl --break-system-packages
```

The same dependencies are also listed in `requirements.txt`, but the PyTorch CUDA build should be installed using the PyTorch index as shown above.

Notes:
- `transformers==4.49.0` is required — it's the earliest stable release that supports Qwen2.5-VL (needed by GAEA), and it works fine with GeoCLIP too. Don't install `transformers` from the GitHub main branch — the unreleased/unstable build breaks GeoCLIP.
- `peft` is required by GAEA (LoRA adapter loading) even though it's not in GAEA's own docs.
- Match the CUDA index (`cu121` above) to what your GPU driver supports — check with `nvidia-smi`.
- If your environment does not support `--break-system-packages`, omit that flag.

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from transformers import Qwen2_5_VLForConditionalGeneration; print('OK')"
```

---

## Dataset / ground truth setup

The repository includes:

```text
ground_truths/ground_truth.example.csv
```

This is a **schema/example file**, not the original benchmark ground truth.

Put your actual ground-truth CSV in:

```text
ground_truths/ground_truth.csv
```

and your corresponding images in:

```text
images/
```

The exact CSV columns expected by the evaluation script should be checked against `ground_truth.example.csv` and the `evaluate_pipeline.py` configuration.

**Do not publish the real ground-truth CSV or image dataset until you have confirmed that their licenses permit redistribution.** Exact latitude/longitude values can also be sensitive benchmark information even when they do not contain names or other obvious personal identifiers. See `DATASET_LICENSE_CHECK.md`.

If your dataset is stored somewhere else, pass the appropriate paths using the command-line options supported by `evaluate_pipeline.py`.

---

## Mixed Flickr Dataset

Evaluation of the four supported geolocation methods on a **mixed Flickr-based dataset containing disaster-related and normal images**.

**351 successfully evaluated test images**.

**Methods evaluated:**

- GeoCLIP
- StreetCLIP
- GAEA
- GLOBE

The evaluation measures the geographic distance between each predicted location and its ground-truth coordinates.

> **Important:** These are results from one specific experimental dataset and should not be interpreted as a universal ranking of the methods. Performance can vary depending on image type, geographic distribution, landmarks, image quality, and dataset composition.

### Summary results

| Method | Images | Successful with GT | Successful without GT | Failed / Skipped | Mean error (km) | Median error (km) | Within 1 km | Within 25 km | Within 200 km | Within 750 km | Within 2500 km |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GeoCLIP | 353 | 351 | 2 | 0 | 1,076.89 | 255.81 | 7.4% | 16.0% | 46.4% | 76.4% | 90.3% |
| StreetCLIP | 353 | 351 | 2 | 0 | 1,306.95 | 413.78 | 2.6% | 8.5% | 31.3% | 67.8% | 86.3% |
| GAEA | 353 | 351 | 2 | 0 | 860.15 | 251.20 | 0.9% | 10.8% | 45.9% | 79.8% | 92.9% |
| **GLOBE** | **353** | **348** | **2** | **3** | **778.49** | **167.71** | **4.9%** | **18.7%** | **53.7%** | **82.8%** | **93.1%** |

### Results at a glance

For this **353-image experiment**:

- **GLOBE achieved the best overall performance** among the four evaluated methods.
- GLOBE had the **lowest median error: 167.71 km**.
- GLOBE also had the **lowest mean error: 778.49 km**.
- **4.9%** of GLOBE predictions were within **1 km** of the ground truth.
- **18.7%** of GLOBE predictions were within **25 km** of the ground truth.
- **53.7%** of GLOBE predictions were within **200 km** of the ground truth.
- **82.8%** of GLOBE predictions were within **750 km** of the ground truth.
- **93.1%** of GLOBE predictions were within **2,500 km** of the ground truth.
- GAEA had the second-lowest median error (**251.20 km**) and second-lowest mean error (**860.15 km**).
- GAEA achieved **45.9%** within 200 km, **79.8%** within 750 km, and **92.9%** within 2,500 km.
- GeoCLIP achieved **46.4%** within 200 km, **76.4%** within 750 km, and **90.3%** within 2,500 km.
- StreetCLIP produced the weakest results overall, with a median error of **413.78 km**, a mean error of **1,306.95 km**, and **31.3%** of predictions within 200 km.
- GeoCLIP, StreetCLIP, and GAEA each had **351 successful predictions with ground truth**, **2 successful predictions without ground truth**, and **0 failed or skipped predictions**.
- GLOBE had **348 successful predictions with ground truth**, **2 successful predictions without ground truth**, and **3 failed or skipped predictions**.

### How to interpret the metrics

**Images** is the total number of images processed by each method.

**Successful with GT** is the number of successfully processed images for which a ground-truth location was available for geographic error evaluation.

**Successful without GT** is the number of successfully processed images for which no ground-truth location was available.

**Failed / Skipped** is the number of images that failed processing or were skipped.

**Median error** is the middle prediction error after sorting all prediction errors. It is generally more robust to a small number of very large mistakes than the mean.

**Mean error** is the average geographic distance between predicted and ground-truth locations. It is more strongly affected by extreme outliers.

**Within 1 km** is the percentage of evaluated predictions whose predicted location was no more than 1 km from the ground truth.

**Within 25 km** is the percentage of evaluated predictions whose predicted location was no more than 25 km from the ground truth.

**Within 200 km** is the percentage of evaluated predictions whose predicted location was no more than 200 km from the ground truth.

**Within 750 km** is the percentage of evaluated predictions whose predicted location was no more than 750 km from the ground truth.

**Within 2500 km** is the percentage of evaluated predictions whose predicted location was no more than 2,500 km from the ground truth.

Together, these metrics provide both an indication of typical error and a more intuitive measure of how often a method produces geographically useful predictions at different distance thresholds.

### Accuracy at Distance Thresholds

The curve shows the cumulative percentage of predictions falling within each geographic distance threshold, calculated from the exact per-image errors.

![Accuracy at Distance Thresholds](sources/accuracy_at_distance.png)


### Error spread

Distribution of errors per method, log scale, all points shown.

![Error spread](sources/Error_spread.png)

---

## GeoCLIP

- Installed above. Weights (~1.7GB) download automatically from Hugging Face the first time it runs.
- No server, no key, no login — runs inline inside the pipeline/test-kit script.

---

## StreetCLIP

- Installed above (uses the same `transformers`/`torch`). Weights download automatically on first run.
- License: CC-BY-NC-4.0 (non-commercial).
- No server, no key — runs inline on CPU (GPU optional, not required).
- **Note on accuracy:** StreetCLIP is zero-shot classification against a candidate label list, not a coordinate regressor. This pipeline scores it against a ~195-country list and geocodes the winning country name to a centroid lat/lon via Nominatim — so it only ever gives a country-level guess, coarser than GeoCLIP/GAEA/GLOBE by design. Treat it as a fast, free sanity-check baseline, not a precision method.

---

## GAEA

- Installed above. ~15GB of weights download automatically from Hugging Face on first run.
- GPU with ~16GB VRAM strongly recommended (CPU works but is slow for a 7B model).
- License: CC-BY-NC-SA (non-commercial) — fine for research/eval, flag it if this ever becomes a paid product.
- No server, no key — loads into memory the first time it's called and stays cached for the rest of the run.
- **GPU placement:** if you're also running GLOBE's vLLM server (below), make sure GAEA lands on a *different* GPU with enough free VRAM — check `nvidia-smi` first and set `CUDA_VISIBLE_DEVICES` accordingly when launching `evaluate_pipeline.py`.

---

## GLOBE

### 1. Installation

```bash
git lfs install
git clone https://huggingface.co/globe-project/GLOBE-Qwen2.5VL-7B
pip install vllm==0.8.5 --break-system-packages
```

(`openai` and `geopy` are already installed above — reused by GLOBE.)

- `git lfs install` must be run once per machine before cloning, or the large weight files (`tokenizer.json`, `*.safetensors`) download as small placeholder pointers instead of real data.
- ~15GB of weights, downloaded from Hugging Face.
- `openai` is used as the API client (against your own local server, not OpenAI's); `geopy` converts GLOBE's `country/city` text answer into lat/lon via free OpenStreetMap Nominatim geocoding.
- No key, no login.
- vLLM needs its own separate conda env (`globe-env`) since it pins its own torch/CUDA stack — keep it separate from `geoloc-eval`.

### 2. Activation

Create the GLOBE environment once:

```bash
conda create -n globe-env python=3.11 -y
conda activate globe-env
pip install vllm==0.8.5 --break-system-packages
```

Then, from the directory containing the cloned `GLOBE-Qwen2.5VL-7B` model, start the server:

```bash
CUDA_VISIBLE_DEVICES=5 vllm serve "$(pwd)/GLOBE-Qwen2.5VL-7B" \
    --trust-remote-code --served-model-name qwen2.5-vl \
    --gpu-memory-utilization 0.5 --host 127.0.0.1 --port 8081 --max-model-len 8096
```

- Replace `5` with an actual free GPU index from `nvidia-smi`.
- Use `"$(pwd)/GLOBE-Qwen2.5VL-7B"` (or the full absolute path) rather than typing the path by hand — a typo makes vLLM treat it as a Hugging Face repo ID and fail.
- This blocks the terminal — leave it running in its own pane/tmux window.
- The server is bound to `127.0.0.1`, so it is not exposed on all network interfaces.
- Then pass `--globe-url http://127.0.0.1:8081/v1` to the pipeline (already the default).
- If GLOBE is running on another machine, pass that machine's explicit URL with `--globe-url` and make sure the network/security configuration permits the connection.
- Nominatim (geocoding) needs outbound internet access to `nominatim.openstreetmap.org`, rate-limited to ~1 request/sec — the pipeline respects this automatically.

---

## Running the evaluation

With GLOBE's server (above) up and running in its own terminal, run from a second terminal in `geoloc-eval`:

```bash
conda activate geoloc-eval

python evaluate_pipeline.py \
    --database ./ground_truths/ground_truth.csv \
    --image-dir ./images \
    --output-dir ./results \
    --methods geoclip,streetclip,gaea,globe \
    --globe-url http://127.0.0.1:8081/v1 \
    --limit 3
```

Use `--limit 3` first to sanity-check results before running your full dataset. Drop `--globe-url` (or `globe` from `--methods`) if you're not running the GLOBE server this time.

You can also just edit the `CONFIG` block near the top of `evaluate_pipeline.py` and hit Run/F5 in VS Code — no command-line args needed.

### Output

The evaluation creates generated files under `results/`:

- `results_detailed.xlsx` — every image × every method, predicted coordinates, error in km
- `results_summary.xlsx` — per-method mean/median error and % of predictions within 1/25/200/750/2500 km
- `report.html` — generated evaluation report, when produced by the reporting workflow

These are generated artifacts and are ignored by the repository's `.gitignore`.

---

## Single-image quick test (`geoloc_test_kit.py`)

```bash
python geoloc_test_kit.py your_image.jpg                       # GeoCLIP only
python geoloc_test_kit.py your_image.jpg --methods geoclip,streetclip,gaea
python geoloc_test_kit.py your_image.jpg --methods all          # needs GLOBE server running if included
```

For a public repository checkout, replace `your_image.jpg` with a path to an image that exists on your own machine. Do not commit private/test images unless you have permission to redistribute them.

---

## Reproducibility and caching

The first run may take significantly longer because model weights and other Hugging Face assets need to be downloaded and cached.

For repeatable evaluation:

- Keep the same model versions and Python environment.
- Record the GPU/CUDA environment used for experiments.
- Keep the same ground-truth file and image set when comparing runs.
- Use the same evaluation options/method list.
- Treat generated Excel/HTML files as outputs rather than source files.

Model caches are normally stored outside this repository and should not be copied into Git.

---

## Licenses and attribution

This project combines multiple models/tools with their own licenses and usage conditions. In particular:

- StreetCLIP: CC-BY-NC-4.0 (non-commercial)
- GAEA: CC-BY-NC-SA (non-commercial)
- GLOBE and its model/checkpoint have their own upstream terms
- GeoCLIP and all other dependencies/models retain their respective upstream licenses

Before using this project commercially or redistributing model weights/datasets, review the current upstream licenses and terms for each component.

The repository's `DATASET_LICENSE_CHECK.md` is provided as a checklist for the benchmark data and images.

---

## Troubleshooting

### GeoCLIP or GAEA fails during import/model loading

Confirm the dedicated environment and required versions:

```bash
conda activate geoloc-eval
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import transformers; print(transformers.__version__)"
```

The expected Transformers version is `4.49.0`.

### GLOBE cannot connect

First confirm the vLLM server is running in its own terminal and listening on port `8081`.

Then make sure the evaluation uses:

```text
http://127.0.0.1:8081/v1
```

unless you intentionally configured another host/port.

### vLLM says the model path is not found

Run the command from the directory containing the cloned model and use:

```bash
"$(pwd)/GLOBE-Qwen2.5VL-7B"
```

or provide the correct absolute path.

### CUDA out-of-memory

Check GPU usage:

```bash
nvidia-smi
```

If GAEA and GLOBE are running at the same time, place them on different GPUs when possible and adjust `CUDA_VISIBLE_DEVICES`.

### Nominatim/geocoding errors

GLOBE and StreetCLIP use OpenStreetMap Nominatim for geocoding. The machine needs outbound internet access, and the service is rate-limited. The pipeline includes pacing for the expected request rate.

---

## Notes

This toolkit is intended primarily for research/evaluation and benchmarking. Results from different methods are not necessarily directly comparable in precision: for example, StreetCLIP is a country-level zero-shot baseline, while other methods can produce much finer-grained predictions.

Always verify the licensing and permitted use of third-party models, datasets, images, and geocoding services before distributing or commercializing a project built with this toolkit.
