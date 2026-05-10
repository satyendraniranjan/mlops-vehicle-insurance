# Vehicle Insurance MLOps Project

End-to-end ML system that pulls vehicle-insurance data from **MongoDB Atlas**, validates / transforms it, trains a **RandomForestClassifier** to predict whether a customer wants insurance (`Response`), evaluates the new model against the production model in **AWS S3**, uploads it to S3 if it wins, and serves predictions through a **FastAPI** web app that reads the live model directly from S3. A **GitHub Actions → AWS ECR → self-hosted EC2 runner** pipeline is scaffolded for one-click deploy on every push to `main`.

---

## 1. Status

| # | Component | Status |
|---|---|---|
| 1 | Data Ingestion | ✅ |
| 2 | Data Validation | ✅ |
| 3 | Data Transformation (incl. SMOTEENN) | ✅ |
| 4 | Model Trainer (RandomForest) | ✅ |
| 5 | Model Evaluation (vs. S3 model) | ✅ |
| 6 | Model Pusher (to S3) | ✅ |
| 7 | Prediction pipeline (loads model from S3) | ✅ |
| 8 | FastAPI app (`app.py`) + HTML form | ✅ |
| 9 | `.dockerignore` | ✅ |
| 10 | `Dockerfile` | ⬜ empty (0 bytes) |
| 11 | GitHub Actions workflow `.github/workflows/aws.yaml` | 🟡 scaffolded but **fully commented out** |
| 12 | AWS ECR repo + EC2 self-hosted runner | ⬜ pending |

- `python demo.py` runs all 6 training stages end-to-end. If the new model loses against the S3 production model, the pusher step is skipped.
- `python app.py` starts the prediction web app on `http://0.0.0.0:5000/`.
- `git push origin main` will (once Dockerfile is written and the workflow is uncommented) build → push to ECR → deploy on EC2 automatically.

---

## 2. Architecture

```
                  ┌────────── Training side (demo.py / GET /train) ──────────┐
MongoDB Atlas ──> │ TrainPipeline (src/pipline/training_pipeline.py)         │
                  │  1. DataIngestion       → train.csv, test.csv             │
                  │  2. DataValidation      → report.yaml                     │
                  │  3. DataTransformation  → train.npy, test.npy, prep.pkl  │
                  │  4. ModelTrainer        → model.pkl (preproc + RF)       │
                  │  5. ModelEvaluation     → compare f1 vs S3 model         │
                  │  6. ModelPusher         → upload to S3 if better         │
                  └────────┬─────────────────────────────────┬───────────────┘
                           ▼                                 ▼
                 artifact/<TS>/... + logs/   s3://my-model-mlopsproj-02/model.pkl
                                                                ▲
                  ┌──────── Serving side (app.py) ──────────────┘
                  │ FastAPI on 0.0.0.0:5000
                  │   GET  /        → renders templates/vehicledata.html (form)
                  │   POST /        → VehicleData → DataFrame → VehicleDataClassifier
                  │                   → Proj1Estimator.predict() → "Response-Yes/No"
                  │   GET  /train   → triggers TrainPipeline.run_pipeline()
                  │ Static CSS served from /static
                  └─────────────────────────────────────┬──────────────────────┘
                                                       │ packaged by
                                                       ▼
   ┌────── CI/CD on push to `main` (.github/workflows/aws.yaml) ──────┐
   │  Job 1: Continuous-Integration  (runs-on: ubuntu-latest)         │
   │    checkout → aws-creds → ECR login → docker build → push :latest│
   │  Job 2: Continuous-Deployment   (runs-on: self-hosted, EC2)      │
   │    checkout → aws-creds → ECR login → docker run -p 5000:5000   │
   │              with MONGODB_URL + AWS_* injected as env vars       │
   └─────────────────────────────────────┬───────────────────────────┘
                                         ▼
                          AWS EC2  →  http://<public-ip>:5000  →  user
```

Every training stage takes a `*Config` (inputs/paths) and returns a `*Artifact` (outputs/paths); the next stage consumes the previous artifact. The serving side is decoupled — it only depends on the S3 model object. The CI/CD lane is decoupled too — it only depends on `Dockerfile` + the GitHub Secrets being set.

---

## 3. Folder Structure

```
proj1/
├── demo.py                       # CLI entry: TrainPipeline().run_pipeline()
├── app.py                        # FastAPI app: serves form + /train + /predict
├── template.py                   # one-shot scaffold script
├── setup.py / pyproject.toml     # makes "src" importable
├── requirements.txt
├── Dockerfile                    # ⬜ empty — needs to be filled in
├── .dockerignore                 # excludes artifact/, logs/, notebook/, venv/, demo.py, etc.
│
├── .github/
│   └── workflows/
│       └── aws.yaml              # 🟡 CI→CD scaffold (currently fully commented out)
│
├── config/
│   ├── schema.yaml               # dataset contract (used by validation + transformation)
│   └── model.yaml                # reserved for hyperparams (empty)
├── notebook/
│   ├── data.csv                  # raw dataset
│   ├── mongoDB_demo.ipynb        # one-time loader → MongoDB
│   └── exp-notebook.ipynb        # EDA
├── templates/
│   └── vehicledata.html          # Jinja2 form + result block (rendered by app.py)
├── static/css/                   # client-side CSS for the form
├── logs/                         # auto, timestamped, rotated 5MB×3
├── artifact/                     # auto, timestamped per run
│
└── src/
    ├── constants/        # all literals (paths, file names, hyperparams, env keys, S3 bucket, APP_HOST/PORT)
    ├── logger/           # root logger → file + console
    ├── exception/        # MyException(error, sys) → adds file+line to message
    ├── utils/main_utils  # read/write yaml, save/load object (dill), save/load npy
    ├── configuration/
    │   ├── mongo_db_connection.py    # MongoDBClient (uses MONGODB_URL)
    │   └── aws_connection.py         # S3Client (uses AWS_* env vars; shared boto3 clients)
    ├── data_access/      # Proj1Data → DataFrame
    ├── cloud_storage/
    │   └── aws_storage.py            # SimpleStorageService: upload/download/list/load_model
    ├── entity/
    │   ├── config_entity.py          # *Config dataclasses (incl. VehiclePredictorConfig)
    │   ├── artifact_entity.py        # *Artifact dataclasses (stage outputs)
    │   ├── estimator.py              # MyModel = preprocessor + trained model bundle
    │   └── s3_estimator.py           # Proj1Estimator: save/load/predict via S3
    ├── components/       # one file per training stage (all 6 implemented)
    └── pipline/
        ├── training_pipeline.py      # TrainPipeline (6-stage orchestrator) ✅
        └── prediction_pipeline.py    # VehicleData + VehicleDataClassifier ✅
```

**Pattern to add a new training stage:** add literals to `constants` → add `*Config` to `config_entity` → add `*Artifact` to `artifact_entity` → write `src/components/<stage>.py` with an `initiate_<stage>()` method → wire it into `training_pipeline.py`.

---

## 4. Dataset (`config/schema.yaml`)

Target column: **`Response`** (binary).

| Column | Treatment in transformation |
|---|---|
| `id` / `_id` | dropped |
| `Gender` | mapped Female=0, Male=1 |
| `Vehicle_Age`, `Vehicle_Damage` | one-hot (`get_dummies(drop_first=True)`) → renamed `Vehicle_Age_lt_1_Year`, `Vehicle_Age_gt_2_Years`, `Vehicle_Damage_Yes`, cast to int |
| `Age`, `Vintage` | StandardScaler |
| `Annual_Premium` | MinMaxScaler |
| `Driving_License`, `Region_Code`, `Previously_Insured`, `Policy_Sales_Channel` | passthrough |
| `Response` | target |

Class imbalance handled with **`SMOTEENN(sampling_strategy="minority")`** (currently applied to *both* train and test — flag for review).

---

## 5. Stage Details

### 1) Data Ingestion — `src/components/data_ingestion.py`
Pulls `Proj1.Proj1-Data` collection via `MongoDBClient` (uses `MONGODB_URL` env var + `certifi`), drops `id`, replaces `"na"`→`NaN`, saves full df to `feature_store/data.csv`, then 75/25 split → `ingested/{train,test}.csv`.
**Artifact:** `trained_file_path`, `test_file_path`.

### 2) Data Validation — `src/components/data_validation.py`
Reads `schema.yaml`. Checks (a) column count matches, (b) every numerical & categorical column from schema is present, on both train and test. Writes `{validation_status, message}` JSON to `report.yaml`.
**Artifact:** `validation_status`, `message`, `validation_report_file_path`.

### 3) Data Transformation — `src/components/data_transformation.py`
Aborts if `validation_status` is False. Order of operations on X:
`_map_gender_column` → `_drop_id_column` → `_create_dummy_columns` → `_rename_columns` → `ColumnTransformer` (StandardScaler on `num_features`, MinMaxScaler on `mm_columns`, rest passthrough) → `SMOTEENN` → concat X+y → save `.npy` + `preprocessing.pkl` (dill).
**Artifact:** `transformed_object_file_path`, `transformed_train_file_path`, `transformed_test_file_path`.

### 4) Model Trainer — `src/components/model_trainer.py`
Trains `RandomForestClassifier` with hyperparams from `constants/__init__.py`:
`n_estimators=20, min_samples_split=7, min_samples_leaf=6, max_depth=10, criterion='entropy', random_state=101`.
Computes f1/precision/recall on test. Bundles preprocessor + trained model into `MyModel` (so the saved pickle does scaling + prediction in one call). **Refuses to save if train accuracy < `expected_accuracy=0.6`.**
**Artifact:** `trained_model_file_path`, `metric_artifact (f1, precision, recall)`.

### 5) Model Evaluation — `src/components/model_evaluation.py`
Loads raw test CSV from the ingestion artifact, applies the same custom transforms used in stage 3 (gender map, drop `_id`, dummies, rename), then:
- Loads the locally trained `MyModel` and reads its f1 from the trainer artifact.
- Tries to fetch the production model from `s3://my-model-mlopsproj-02/model.pkl` via `Proj1Estimator` ([`src/entity/s3_estimator.py`](src/entity/s3_estimator.py)). If absent, treats production f1 as `0`.
- Returns `EvaluateModelResponse(trained_f1, best_f1, is_model_accepted, difference)`. **Acceptance rule: `trained_f1 > best_f1`** (the configured `changed_threshold_score=0.02` is defined but not currently enforced).

**Artifact:** `is_model_accepted`, `changed_accuracy`, `s3_model_path`, `trained_model_path`.

### 6) Model Pusher — `src/components/model_pusher.py`
If `is_model_accepted`, uploads `model.pkl` to `s3://my-model-mlopsproj-02/model.pkl` via `Proj1Estimator.save_model()` → `SimpleStorageService.upload_file()`. (`MODEL_PUSHER_S3_KEY="model-registry"` is defined in constants but the configs use `MODEL_FILE_NAME` directly, so the key is just `model.pkl` at the bucket root.)
**Artifact:** `bucket_name`, `s3_model_path`.

`run_pipeline()` short-circuits and skips pushing if `is_model_accepted` is False.

---

## 6. AWS Plumbing

```
constants                        configuration/aws_connection.py
  AWS_ACCESS_KEY_ID_ENV_KEY ──┐    S3Client (boto3.resource + boto3.client,
  AWS_SECRET_ACCESS_KEY_ENV_KEY├──>          shared singletons, region us-east-1)
  REGION_NAME ────────────────┘                       │
  MODEL_BUCKET_NAME = "my-model-mlopsproj-02"          │
  MODEL_FILE_NAME   = "model.pkl"                      ▼
                                cloud_storage/aws_storage.py
                                  SimpleStorageService
                                    .upload_file / .read_object / .read_csv
                                    .load_model (pickle.loads) / .get_bucket
                                    .s3_key_path_available / .upload_df_as_csv
                                            │
                                            ▼
                                entity/s3_estimator.py
                                  Proj1Estimator(bucket_name, model_path)
                                    .is_model_present  .load_model
                                    .save_model        .predict
```

Used by Model Evaluation (load), Model Pusher (save), and the prediction pipeline (load).

---

## 7. Serving — FastAPI App

**Files:** [`app.py`](app.py), [`src/pipline/prediction_pipeline.py`](src/pipline/prediction_pipeline.py), [`templates/vehicledata.html`](templates/vehicledata.html), [`static/css/`](static/css/)

### Endpoints (FastAPI + Uvicorn, host `0.0.0.0`, port `5000`)
| Method | Path | What it does |
|---|---|---|
| `GET`  | `/`        | Renders `vehicledata.html` (input form) |
| `POST` | `/`        | Reads form fields → builds `VehicleData` → calls `VehicleDataClassifier.predict()` → re-renders the page with `Response-Yes` / `Response-No` |
| `GET`  | `/train`   | Triggers `TrainPipeline().run_pipeline()` and returns `"Training successful!!!"` (or the error) |

CORS is wide open (`allow_origins=["*"]`). Static CSS is mounted at `/static`.

### Prediction flow
```
HTML form (vehicledata.html)
        │ POST /
        ▼
DataForm.get_vehicle_data()  ──> VehicleData(...)
                                       │
                                       ▼ get_vehicle_input_data_frame()
                                pandas DataFrame (1 row, 11 cols)
                                       │
                                       ▼
                          VehicleDataClassifier.predict(df)
                                       │
                                       ▼
                       Proj1Estimator(bucket_name=MODEL_BUCKET_NAME,
                                      model_path=MODEL_FILE_NAME)
                                       │
                                       ▼  load_model() → pickle.loads(S3 object)
                              MyModel.predict(df)
                                ├─ preprocessing_object.transform(df)
                                │     (StandardScaler + MinMaxScaler from training)
                                └─ trained_model_object.predict(...)
                                       │
                                       ▼
                                 0 or 1  →  "Response-No" / "Response-Yes"
```

**Important — the form provides already-encoded features.** The 11 form fields match exactly what `MyModel.preprocessing_object` expects: `Gender` is sent as `0/1`, and the dummy columns `Vehicle_Age_lt_1_Year`, `Vehicle_Age_gt_2_Years`, `Vehicle_Damage_Yes` are sent as `0/1` directly. The custom transformations from training (`_map_gender_column`, `_create_dummy_columns`, `_rename_columns`, `_drop_id_column`) are **not** re-applied at predict time — only the saved `ColumnTransformer` runs. The HTML form is the contract.

### Form fields (must match the training feature space)
`Gender, Age, Driving_License, Region_Code, Previously_Insured, Annual_Premium, Policy_Sales_Channel, Vintage, Vehicle_Age_lt_1_Year, Vehicle_Age_gt_2_Years, Vehicle_Damage_Yes`

### Config (`VehiclePredictorConfig` in `entity/config_entity.py`)
```python
model_file_path   = MODEL_FILE_NAME     # "model.pkl"
model_bucket_name = MODEL_BUCKET_NAME   # "my-model-mlopsproj-02"
```
A new `Proj1Estimator` is instantiated **per request** (it caches the loaded model on the instance, but a fresh instance means a fresh S3 fetch each call). If perf becomes an issue, hoist the estimator to module level.

---

## 8. CI/CD — GitHub Actions (scaffolded, not yet active)

**File:** [`.github/workflows/aws.yaml`](.github/workflows/aws.yaml)

Status: the workflow file exists but **every line is commented out**. The `Dockerfile` is also empty. To turn it on: fill the `Dockerfile`, uncomment the workflow, and add the secrets below.

### Trigger
`push` to branch `main`.

### Jobs
**Job 1 — `Continuous-Integration` (runs-on: `ubuntu-latest`)**
1. `actions/checkout@v2`
2. `aws-actions/configure-aws-credentials@v1` — uses `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`
3. `aws-actions/amazon-ecr-login@v1`
4. `docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:latest .`
5. `docker push $ECR_REGISTRY/$ECR_REPOSITORY:latest`

**Job 2 — `Continuous-Deployment` (runs-on: `self-hosted` — i.e. an EC2 instance registered as a GitHub runner; `needs: Continuous-Integration`)**
1. `actions/checkout@v3`
2. AWS creds + ECR login (same as above)
3. `docker run -d -p 5000:5000` the freshly-pushed `:latest` image, injecting **`MONGODB_URL`**, **`AWS_ACCESS_KEY_ID`**, **`AWS_SECRET_ACCESS_KEY`**, **`AWS_DEFAULT_REGION`** as container env vars so the FastAPI app can hit MongoDB and pull the model from S3.

### Required GitHub Secrets
| Secret | Used by | What it is |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | both jobs | IAM user with ECR push + S3 read |
| `AWS_SECRET_ACCESS_KEY` | both jobs | matching secret |
| `AWS_DEFAULT_REGION` | both jobs | e.g. `us-east-1` |
| `ECR_REPO` | both jobs | repository name (NOT the full URI) |
| `MONGODB_URL` | CD only | full Mongo Atlas connection string, injected as env at `docker run` time |

### Bring-up checklist (when ready to enable)
1. **Write the `Dockerfile`.** Suggested base: `python:3.10-slim`. Steps: copy `requirements.txt`, `pip install -r`, `pip install -e .`, copy `src/`, `app.py`, `templates/`, `static/`, `config/`. `EXPOSE 5000`. `CMD ["python", "app.py"]`.
2. **Create an ECR repo** in `us-east-1` (matching the bucket region). Save its name into the `ECR_REPO` secret.
3. **Provision the EC2 instance** (t3.small or larger), install Docker on it, open inbound TCP 5000 (or 5080 if you want to route through Nginx later), then register it as a self-hosted GitHub Actions runner from the repo's `Settings → Actions → Runners`.
4. **Add the 5 secrets above** in `Settings → Secrets and variables → Actions`.
5. **Uncomment** every line in `.github/workflows/aws.yaml` (currently it's all `#`-prefixed) and push to `main`.
6. After the run completes, browse to `http://<EC2_public_ip>:5000/`.

### Why two jobs (and why a self-hosted runner)
- Job 1 runs on GitHub's free `ubuntu-latest` runners — fine for building/pushing the image.
- Job 2 runs on the EC2 box itself (`self-hosted`). That way the deploy step doesn't need SSH into EC2 from outside — the runner already lives on the target host, so `docker run` just needs to be invoked locally. This avoids managing SSH keys in GitHub.

### Known gaps to flag in interviews
- No `docker stop` / `docker rm` of the previous container before the new `docker run`. Second deploy will fail with a port conflict. Fix: precede with `docker ps -q --filter ancestor=... | xargs -r docker stop`, or use `docker compose up -d` with a fixed service name.
- No image tagging strategy beyond `:latest` — can't roll back to a previous version. Fix: tag with `${{ github.sha }}` and keep `:latest` as a moving alias.
- No health check before declaring deploy successful. Fix: a `curl http://localhost:5000/` step after `docker run`.
- No staging environment — every push to `main` goes straight to prod.

---

## 10. Output Layout (per run)

```
artifact/<MM_DD_YYYY_HH_MM_SS>/
├── data_ingestion/feature_store/data.csv
├── data_ingestion/ingested/{train,test}.csv
├── data_validation/report.yaml          # JSON content
├── data_transformation/transformed/{train,test}.npy
├── data_transformation/transformed_object/preprocessing.pkl
└── model_trainer/trained_model/model.pkl   # MyModel(preprocessor + RF)

s3://my-model-mlopsproj-02/model.pkl       # uploaded only if new f1 > production f1
```

A new timestamped folder is produced on every local run — old runs are never overwritten. The S3 object at `model.pkl` is the single live production model that the FastAPI app serves predictions from.

---

## 11. Setup & Run (local)

```powershell
conda create -n vehicle python=3.10 -y
conda activate vehicle
pip install -r requirements.txt
pip install -e .            # makes `src` importable

$env:MONGODB_URL           = "mongodb+srv://<user>:<pass>@cluster..../?retryWrites=true&w=majority"
$env:AWS_ACCESS_KEY_ID     = "<key>"
$env:AWS_SECRET_ACCESS_KEY = "<secret>"
```

(Bash uses `export VAR=...` instead of `$env:VAR=...`.)

**Train (CLI):**
```powershell
python demo.py        # runs all 6 stages; uploads to S3 if new model wins
```

**Serve (web):**
```powershell
python app.py         # http://localhost:5000/
# GET  /        → input form
# POST /        → prediction
# GET  /train   → kicks off TrainPipeline from the browser
```

**Deploy (push to main, once §8 is enabled):**
```powershell
git push origin main  # triggers .github/workflows/aws.yaml → ECR → EC2
```

One-time: run [`notebook/mongoDB_demo.ipynb`](notebook/mongoDB_demo.ipynb) to load `data.csv` into MongoDB. The S3 bucket `my-model-mlopsproj-02` (region `us-east-1`) must exist; the IAM user needs S3 read/write on it.

All three env vars are required for `demo.py`, `app.py`, and the deployed container (injected by the CD job from GitHub Secrets).

---

## 12. Roadmap

1. **Fill the empty `Dockerfile`** (see §8 bring-up checklist for suggested contents).
2. **Stand up AWS infra:** ECR repo, EC2 instance with Docker installed, GitHub self-hosted runner registered on it, inbound port 5000 open.
3. **Add the 5 GitHub Secrets** (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `ECR_REPO`, `MONGODB_URL`).
4. **Uncomment** `.github/workflows/aws.yaml` and push to `main`.
5. **Harden the workflow:** stop/remove the previous container before `docker run`, tag images with `${{ github.sha }}`, add a post-deploy health-check curl.
6. **Add automated CT:** EventBridge cron + drift check that triggers `GET /train` (or runs `demo.py` directly on the EC2 box) when MongoDB collection stats shift.
7. **Enforce the f1 threshold** (`MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE = 0.02`) in the acceptance rule — currently defined but not used.
