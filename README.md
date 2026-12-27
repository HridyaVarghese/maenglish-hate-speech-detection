# MaEnglish

MaEnglish is a planned multilingual hate-speech detection system for Malayalam,
Manglish, English, and mixed-language social media content.

## Project status

This public source release contains the API, frontend, tests, and training
scripts. Downloaded datasets, trained model files, and local analysis records
are intentionally excluded. Prepare the required datasets and train the
baselines locally before relying on model predictions. The hate/non-hate
classifier is English-only; it does not provide hate classification for
Malayalam or Manglish yet.

`POST /api/analyze/source` accepts either text or a public social-media link.
`POST /api/analyze/manual` runs the trained baselines directly.
`POST /api/analyze/manual/demo` returns the explicitly illustrative response.

The current frontend has only two input modes: manual text and social-media
link. It does not display image, audio, or video upload controls. Additional
backend endpoints remain available:

- `POST /api/analyze/image`
- `POST /api/analyze/video`
- `POST /api/analyze/post`
- `GET /api/analyze/{id}`
- `GET /api/analyze/{id}/pdf`

Public-link extraction supports Instagram, Facebook, YouTube, TikTok, X, and
Reddit on a best-effort basis. It analyzes public captions/embed text and, when
the page exposes direct media on an approved platform CDN, runs OCR on images
and sampled video frames. Optional video speech transcription uses Whisper
when enabled. OCR/frame source and video timestamps are kept with each result.
Platforms may hide media behind login, app approval, or other access
restrictions; only accessible media is analyzed.

Reddit can provide public post text, preview media, and up to 20 comments.
YouTube comments/replies can be fetched through the official Data API when
`MAENGLISH_YOUTUBE_API_KEY` is configured in the process environment or in
`maenglish/backend/services/.env`. Pagination and additional reply pages are
retrieved up to `MAENGLISH_MAX_YOUTUBE_COMMENTS` (default 200; maximum 2,000).
Results preserve YouTube comment IDs, parent IDs, and publication timestamps.
If retrieval stops at the configured limit or fails after partial results,
the UI reports that status.
Instagram/Facebook comments are not retrieved without an authorized platform
API integration. The social-link form includes an optional field for manually
pasted comments, one per line. The report shows whether comments were fetched
or manually supplied.

## Technology

- Python, FastAPI, Pydantic, scikit-learn
- React and TypeScript frontend
- EasyOCR and OpenCV for image/video extraction
- ReportLab PDF reports; JSON storage with optional MongoDB
- Optional Whisper transcription; experimental XLM-R/LoRA training

## Dataset cleaning and baseline training

The cleaning script reads the DravidianCodeMix offensive train/dev/test
partitions and the SeLLaI language dataset from `datasets\source` by default.
Place the files in this local layout after obtaining them from their providers:

```text
datasets/source/DravidianCodeMix-2020/DravidianCodeMix/mal_full_offensive_train.csv
datasets/source/DravidianCodeMix-2020/DravidianCodeMix/mal_full_offensive_dev.csv
datasets/source/DravidianCodeMix-2020/DravidianCodeMix/mal_full_offensive_test.csv
datasets/source/Sellai_Mal_Eng_dataset.csv
```

The script normalizes text, preserves predefined offensive splits, removes
duplicate records, and writes cleaned CSV files plus a report under
`datasets/cleaned`. Source datasets and generated files are git-ignored; obtain
and use each dataset according to its provider's terms. Seed examples in
`datasets/seed_examples_pending_review.csv` are not treated as human-labelled
data. Only rows explicitly marked `human_verified` are added to the training
split; they never enter dev/test.

The 17-row `MaEnglish_comments_broad_abuse_labels.csv` input is preserved as
`datasets/review/broad_abuse_review.csv`. This review queue is git-ignored and
is not read by any training command. `broad_abuse_label` is kept separate from
the preserved `provisional_broad_abuse_label`; the review queue carries the
source value in both fields, and `hate_label` is mapped from
`broad_abuse_label`: `Hate/Abusive` becomes `Hate`, and `Non-hate` becomes
`Non-Hate`.
`offensive_label` remains a separate task; `identity_hate_label` is optional
and is never inferred from broad abuse. The queue remains
`pending_human_review`, so mapped labels are not training data until a person
verifies them.

Use `Offensive` / `Non-offensive` / `Uncertain` for offensive language,
`Hate/Abusive` / `Non-hate` / `Uncertain` for broad abuse, and optionally
`Hate` / `Non-Hate` / `Uncertain` for identity-based hate. Mark a row
`human_verified` only after checking its context. Run the language-independent
label mapping with:

```powershell
python -m maenglish.backend.training.prepare_broad_abuse --input datasets\review\broad_abuse_review.csv --output datasets\review\broad_abuse_review.csv
```

Record manually reviewed spelling variants with the same
`spelling_variant_group`; do not create synthetic variants and treat them as
human-labelled data. Expand coverage with reviewed Malayalam-script,
Manglish, and code-mixed comments, including real spelling variations.

```powershell
python -m maenglish.backend.training.clean_datasets
python -m maenglish.backend.training.prepare_hatexplain
python -m maenglish.backend.training.train_baselines
```

The baseline trainer fits word and character TF-IDF with class-weighted
logistic regression for offensive-language, language-identification, and
English hate/non-hate tasks.
Models and held-out test metrics are written under `saved_models/baselines`.
Model artifacts are local outputs and are not published in this repository.

## Text-only hate dataset

The HateXplain source files are not included. Obtain them from the
[HateXplain project](https://github.com/hate-alert/HateXplain) and follow its
data terms and attribution requirements. Place `dataset.json` and
`post_id_divisions.json` in `datasets/raw/hatexplain`. The preparation command
preserves the published train/validation/test split, removes repeated text
across splits, and requires a strict majority among the original annotations.
It preserves the majority source label. `hatespeech` maps through
`broad_abuse_label=Hate/Abusive` to operational `hate_label=Hate`; `normal`
maps through `Non-hate` to `Non-Hate`. The source `offensive` class retains its
separate `offensive_label` and receives no hate target unless broad abuse is
annotated; offensive is not automatically hate. `identity_hate_label` remains
an optional separate annotation.

```powershell
python -m maenglish.backend.training.prepare_hatexplain
python -m maenglish.backend.training.train_baselines --task hate
```

This trains an English-only candidate under `saved_models\baselines\hate`.
The trainer records the label schema in its metrics. The API abstains with
`Uncertain` when the model is missing or its metrics lack the current
operational broad-abuse schema; the existing local model uses the legacy
mapping and is therefore not served as a current hate prediction. Other
languages remain `Uncertain` until a suitable model is trained. Offensive and
hate predictions remain independent. Cite Mathew et al. (AAAI 2021) when
redistributing or publishing results. The downloaded data may contain
offensive language.

The DravidianLangTech@NAACL 2025 Malayalam data is a promising next source,
but its competition page requires login to participate/access data and the
competition has ended. No restricted files were downloaded. Use only the text
transcript after accepting the source terms; this project does not need audio
or image datasets.

Clear direct insults are also handled conservatively by an explicit English
and Manglish policy. This prevents sparse training examples from suppressing
obvious personal insults. It is not a hate-category classifier.

Current results on the original held-out splits:

- Offensive-language detection: 0.800 macro F1. Offensive-class precision is
  0.578 and recall is 0.667, based on only 39 offensive examples in the test
  split. The data is strongly imbalanced, so predictions can be wrong and
  need human review.
- Language identification: 0.967 macro F1 on English, Manglish, and
  Mixed-Code. The SeLLaI file has no Malayalam class; Malayalam script is
  detected by a separate character-range rule. Runtime abstains as `Uncertain`
  below a 0.56 language-confidence threshold; held-out test coverage is 98.9%
  and selective accuracy is 98.3%.
- English HateXplain hate/non-hate candidate: 0.813 macro F1 on its published
  test split (593 hate and 1,323 non-hate examples). Hate-class precision is
  0.724 and recall is 0.769. This is a legacy result from the previous label
  mapping; it does not measure the current broad-abuse target and must not be
  used as its performance claim.

The original offensive train/dev/test partitions are preserved. Duplicate text
records are removed within and across splits (favoring train, then dev, then
test) to prevent leakage. One language row with a malformed label is excluded.
Unverified seed examples are excluded. The binary offensive task merges the
source dataset's insult/offensive classes; it does not separate hate from
non-hateful insults or represent a hate-speech classifier.

## Data needed for hate-speech training

The current hate model covers English only. In this project, the operational
`Hate` label includes broad abuse such as personal insults, theri, profanity,
threats, and targeted abuse; it is not restricted to identity-based hate. To
expand training to Malayalam, Manglish, and code-mixed text, provide a CSV or
Excel file with at least these columns:

```text
text,language,offensive_label,broad_abuse_label,hate_label,identity_hate_label,platform,content_type,annotation_status,annotator_id,notes
```

Keep `offensive_label`, `broad_abuse_label`, and optional
`identity_hate_label` as separate fields. Map `Hate/Abusive` to operational
`hate_label=Hate` and `Non-hate` to `hate_label=Non-Hate`; do not map an
offensive label directly to hate. Mark rows `human_verified` only after a
person has checked the text and labels. Include Malayalam-script,
Manglish/Latin transliteration, English, and code-mixed examples, including
manually checked spelling variants. Keep non-hateful insults, neutral
discussion, quoted/reported language, and identity-targeted hate distinct in
the annotation guidance.
Remove usernames and private/personal information. Where possible, have two
people label each example and resolve disagreements. Keep examples from the
same post/thread in only one split to avoid evaluation leakage. Do not include
generated or unreviewed examples as gold labels.

The XLM-RoBERTa fine-tuning script is available separately:

```powershell
python -m maenglish.backend.training.train_offensive --data datasets\cleaned\offensive_cleaned.csv --output-dir saved_models\transformer\offensive
```

The transformer trainer uses dynamic per-batch padding, class-weighted loss,
LoRA adapters, and chooses the offensive decision threshold using only the
development split. Short smoke runs can use:

```powershell
python -m maenglish.backend.training.train_offensive --data datasets\cleaned\offensive_cleaned.csv --train-samples 64 --dev-samples 32 --test-samples 32 --epochs 1
```

Training requires a Hugging Face model download and suitable PyTorch
installation. Check GPU support with
`python -c "import torch; print(torch.cuda.is_available())"` before expecting
GPU acceleration.

The training runner was successfully run with a real `xlm-roberta-base`
checkpoint on an RTX 3050 using CUDA. The full 3-epoch LoRA run and a corrected
1-epoch retry were both evaluated on the held-out test split:

- Classical TF-IDF baseline: 0.800 macro F1, 26 offensive true positives.
- XLM-R LoRA: 0.488 macro F1, 0 offensive true positives.

These experimental transformer checkpoints are local outputs and are not
included in the public source release.

The XLM-R checkpoints are therefore not connected to the API. The classical
baseline remains active until additional labeled offensive examples or a
different training setup produces a verified improvement.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn maenglish.backend.main:app --host 127.0.0.1 --port 8001
```

API documentation: `http://127.0.0.1:8001/docs`

Start the React interface in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend: `http://127.0.0.1:5173`

For the built frontend:

```powershell
cd frontend
npm run build
python -m http.server 5173 --bind 127.0.0.1 --directory dist
```

## Storage and media

Analysis records use `data\analyses.json` by default. Set
`MAENGLISH_MONGO_URI` and optionally `MAENGLISH_MONGO_DATABASE` to use MongoDB.
EasyOCR is configured for English image and video-frame text extraction; the
installed EasyOCR package does not include Malayalam (`ml`) support. This does
not affect Malayalam text typed or pasted into the text analysis form. Video
OCR works when transcription is disabled. Set
`MAENGLISH_TRANSCRIPTION=1` to enable optional Whisper base-model transcription
for uploaded videos. Without this setting, video OCR remains available and
transcription is explicitly reported as disabled.

For automatic YouTube comment retrieval, set `MAENGLISH_YOUTUBE_API_KEY` in the
backend process environment. The integration uses the official YouTube Data
API, limits retrieval to 200 comments/replies per analysis, and does not require
or store a key in the frontend. Without a key, comment retrieval is reported as
not configured and other available link content can still be analyzed.

In PowerShell, set the key in the same terminal before starting the backend:

```powershell
$env:MAENGLISH_YOUTUBE_API_KEY = "your-restricted-YouTube-Data-API-key"
python -m uvicorn maenglish.backend.main:app --host 127.0.0.1 --port 8001
```

## Core endpoint

`POST /api/analyze/source`

```json
{"text":"Ningal parayunnath sheriyalla"}
```

## Remaining work

1. Collect and verify a genuine hate/non-hate dataset across target languages.
2. Define hate, insult, quoting, and identity-targeting labels before training.
3. Use official platform APIs where full comments or video transcripts are
   required.
4. Evaluate by language and platform before using predictions for moderation.
5. Add deployment, authentication, and human review workflows.
