# Autonomous Driving Capstone

One Streamlit app, two tabs:

1. **Vehicle Detection:** upload a road image and see every vehicle found, with its type, box and confidence.
2. **Autopilot Safety Dashboard:** what 294 fatal Tesla events show, and do not show, about Autopilot.

**Live app:** https://autonomous-driving-project.streamlit.app/

![Vehicle Detection tab: 19 cars found in a crowded scene](Images/app_tab1_crowded.png)

## Run it on your computer

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy it on Streamlit Community Cloud

The app is deployed at https://autonomous-driving-project.streamlit.app/ from the `main` branch of https://github.com/dheeraj-95/autonomous-driving-capstone. To deploy your own copy:

1. Sign in to https://share.streamlit.io with GitHub.
2. Choose **Create app**, then the repo, branch `main` and file `app.py`.
3. Under **Advanced settings**, pick Python 3.13 (the version this was tested on), then choose **Deploy**. The first start installs TensorFlow and takes several minutes.

The app needs about 1.6 GB of memory. Streamlit lists 2.7 GB as the maximum for a free app.

`.gitignore` keeps the training images, the raw files (which contain victims' names) and the training checkpoints off GitHub.

## Screenshots

**Vehicle Detection:** each vehicle's type, box and confidence, here a bus and a car

![Vehicle Detection tab on the bus sample](Images/app_tab1_bus.png)

**Why this model?** test scores of the three approaches (custom CNN, MobileNetV2, RetinaNet)

![Model comparison inside the Vehicle Detection tab](Images/app_tab1_model_scores.png)

**Autopilot Safety Dashboard:** headline numbers, and Autopilot vs non-Autopilot events

![Autopilot Safety Dashboard, top of the tab](Images/app_tab2_top.png)

**When and where:** events per year and month, by weekday, and by US state

![Autopilot Safety Dashboard, when and where](Images/app_tab2_when_where.png)

## Part 1: vehicle detection

5,626 road images, 17,967 labelled boxes, 11 classes. Two thirds of the boxes are cars. Split by image into 3,938 training, 844 validation and 844 test images.

| Model | Accuracy | Macro F1 | Mean IoU | IoU ≥ 0.5 | mAP@0.5 | mAP@0.5:0.95 | ms per image (CPU) |
|---|---|---|---|---|---|---|---|
| Custom CNN | 0.61 | 0.21 | 0.07 | 2% | – | – | 73 |
| MobileNetV2 | 0.65 | 0.38 | 0.17 | 11% | – | – | 137 |
| **RetinaNet (deployed)** | **0.71** | **0.38** | **0.59** | **68%** | **0.28** | **0.17** | 852 |

Accuracy, macro F1 and IoU are measured on the largest vehicle of each test image. For RetinaNet that means its most confident box, which is sometimes a different vehicle, so these scores understate it. mAP covers every box.

**Strong:** buses (AP 0.71) and cars (0.59). **Weak:** work vans, single-unit trucks and non-motorized vehicles (AP 0.05 or less), which have few examples. At the app's default threshold, about 80% of the boxes shown are correct and about 56% of labelled vehicles are found (120 validation images). This is a learning project, not a safety system.

## Part 2: Autopilot and road safety

- 294 fatal events and 353 deaths, from April 2013 to January 2023.
- Autopilot was claimed or verified in 37 events (13%) and verified in 16.
- Those events were about as deadly as the rest: 1.24 deaths per event against 1.19. No tested difference between the groups is statistically significant.
- **Limit:** the file has fatal events only, with no miles driven. It cannot show whether Autopilot is safer or more dangerous.

## Files

| Path | What it is |
|---|---|
| `app.py` | The two-tab app |
| `detector.py`, `coco_retinanet.py` | Prediction function and detector architecture, used by Tab 1 |
| `tesla_charts.py` | Charts, shared by Tab 2 and notebook 07 |
| `training_utils.py` | Data pipeline and training helpers for the notebooks |
| `notebooks/` | 01 data, 02 to 04 the three models, 05 evaluation, 06 inference, 07 Tesla analysis |
| `models/best_model.keras` | The deployed model |
| `outputs/` | Scores, training logs and figures |

To repeat the training, install `requirements-train.txt`, put `Images.zip`, `labels.csv` and `Tesla-Deaths.csv` in `data/raw/`, and run the notebooks in order.
Pretrained weights: MobileNetV2 (ImageNet) and RetinaNet (COCO, from [keras-retinanet](https://github.com/fizyr/keras-retinanet), Apache-2.0).
