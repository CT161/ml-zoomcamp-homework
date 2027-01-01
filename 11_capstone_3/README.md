# CAPSTONE PROJECT - TOMATO DISEASE CLASSIFIER
# IDENTIFY TOMATO LEAF DISEASE FROM IMAGES

## PROBLEM DESCRIPTION
1. Tomatos are one of the most commonly grown vegetable garden plants, however they are susceptible to disease.
2. Identifying and treating these diseases can not only prevent plants from dying, but it can also improve plant yields.
3. This project attempts to interpret pictures of tomato plant leaves and identify whether the plant is healthy or diseased.  When diseased, the pictures are used to identify the disease.
4. A gardener can use this information to research treatments for the diseases in their garden.

## INSTRUCTIONS
1. All work in this project is intended to be reproduced.  The names of the various notebook files identify their purpose.  Given that all machine learning models need to be periodically refreshed, tuned, and enhanced, effort has been made to include inline comments so that anyone tasked with these tasks will understand exactly how it is intended to work.

## DIRECTORY STRUCTURE
  |-- data_raw
  |     |-- tomato_yolo_dataset
  |           |-- images
  |           |     |-- train
  |           |     |-- val
  |           |
  |           |-- labels
  |                 |-- train
  |                 |-- val
  |
  |-- data
  |     |-- tomato_yolo_dataset
  |           |-- train
  |           |     |-- images
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |           |     |
  |           |     |-- labels
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |           |     |
  |           |-- val
  |           |     |-- images
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |           |     |
  |           |     |-- labels
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |           |
  |           |-- test
  |           |     |-- images
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |           |     |  
  |                 |-- labels
  |           |     |     |-- Tomato___healthy
  |           |     |     |-- Tomato__Bacterial_spot
  |           |     |     |-- Tomato__Late_blight
  |           |     |     |-- Tomato__Leaf_Mold
  |           |     |     |-- Tomato__Septoria_leaf_spot
  |           |     |     |-- Tomato__Spider_mites Two-spotted_spider_mite
  |           |     |     |-- Tomato__Target_Spot
  |           |     |     |-- Tomato__Tomato_mosaic_virus
  |           |     |     |-- Tomato__Tomato_Yellow_Leaf_Curl_Virus
  |           |     |     |-- Tomato_Early_blight
  |
  |-- development
  |     |-- checkpoints
  |     |-- training summaries
  |     |-- 01_tomato_dataset_prep.ipynb
  |     |-- 02_tomato_eda.ipynb
  |     |-- 03_tomato_model_selection.ipynb
  |     |-- 04_tomato_model_tuning.ipynb
  |     |-- 05_tomato_model_serving.ipynb
  |     |-- 06_tomato_deployment.ipynb
  |     |-- train.py
  |     |-- predict.py
  |
  |-- service
  |     |-- .venv            (child directories and files not listed here)
  |     |-- src              (child directories and files not listed here)
  |     |
  |     |-- .python-version
  |     |-- Dockerfile
  |     |-- predict.py
  |     |-- pyproject.toml
  |     |-- README.md
  |     |-- tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth
  |     |-- uv.lock
  |
  |-- success_images
        |-- venv__successful_build.png
        |-- venv__fastapi_launch.png
        |-- venv__swagger_ui_test_success.png
        |-- docker__build_success.png
        |-- docker__fastapi_launch.png
        |-- docker__swagger_ui_test.png



  
## GRADING NOTES

| CRITERIA | ARTIFACTS |
|----------|----------|
| README File |  |
| -- Problem Description | README.md |
| -- Instructions to run the project | Value 2  |
| DATA |  |
| -- Clear instructions to get data | 01_Tomato_Dataset_Prep.ipynb |
| -- Notebook | 01_Tomato_Dataset_Prep.ipynb  |
| -- Data prep and cleaning | 01_tomato_dataset_prep.ipynb |
| EDA |  |
| --  Feature Importance | 02_tomato_eda.ipynb |
| --  Analysis | 02_tomato_eda.ipynb |
| MODEL  |  |
| -- Model Selection | 03_tomato_model_selection.ipynb |
| -- Model Tuning | 04_tomato_model_tuning.ipynb |
| -- training script | 04_tomato_model_tuning.ipynb |
| -- Training final model | 04_tomato_model_tuning.ipynb |
| -- Saving with pickle | 04_tomato_model_tuning.ipynb |
| -- Loading the Model | 04_tomato_model_tuning.ipynb |
| -- Basic test | 04_tomato_model_tuning.ipynb |
| MODEL SERVING |  |
| -- Virtualization | 05_tomato_model_serving.ipynb |
| -- Dockerfile | 05_tomato_model_serving.ipynb |
| -- Serving the model | 05_tomato_model_serving.ipynb |
| DEPLOYMENT |  |
| -- Video | 06_tomato_deployment.ipynb |
\
\
**NOTE:** 1. The work for this project was created using Jupyter Lab and Anaconda.  Code review was performed using AI.