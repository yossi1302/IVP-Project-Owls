# IVP Project Owls

Read analogue clocks from images using classical image processing.

## Setup

Use Python 3.12. A local `.venv` is already set up; on a fresh clone, create it with `python3.12 -m venv .venv`.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract the Kaggle download into `data/raw/`, preserving the archive's `train/train/` and `test/test/` folders:

```sh
unzip /path/to/ivp-2026.zip -d data/raw
python3 scripts/check_data.py
python3 src/data.py
python3 run_localization.py
```

The loader creates or reuses a fixed 80/20 development/validation split in `data/splits/train_validation.csv` (seed 42). Tune on development images and reserve validation images for evaluation.

`run_localization.py` loads the 80 development images and runs clock detection. It saves circles in original image coordinates, diagnostic scores, the selected method (`primary` or `fallback`), and any failures to `outputs/development_localization.csv`. Finding a circle does not guarantee it is the correct clock face.

Run `python run_pipeline.py` for the full loader, clock detector and hand reader. It evaluates development and validation images separately, processes all 150 test images, and saves predictions and scores in `outputs/`.

If any test readings are missing, no new submission is written. Use `python run_pipeline.py --fallback-time 12:00` to fill missing readings with a fixed guess and write `outputs/submission.csv`. The prediction files keep missing readings separate from these guesses; the summary includes labelled scores with and without them. The CSV writer checks every test ID and time before export.

Run `jupyter lab` for notebooks. The dataset, `.venv`, and generated outputs are excluded from Git.
