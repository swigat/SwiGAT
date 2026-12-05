# SwiGAT

**SwiGAT: A Gaze-Guided Swin Transformer with Graph-Based Relational Reasoning for Chest X-ray Classification**

## Overview

Chest X-ray classification remains challenging because subtle radiographic patterns and overlapping anatomical structures can obscure diagnostically relevant evidence. Moreover, disease-related findings may be distributed across spatially separated regions.

SwiGAT is a **gaze-guided graph-based framework** that incorporates radiologist gaze maps as continuous spatial priors and performs relational reasoning among regional visual features.

## Architecture

![SwiGAT architecture](fig/model.png)

## Data Preparation

SwiGAT is evaluated on two gaze-annotated chest X-ray datasets:

- **EGD-CXR**  
  A gaze-annotated subset of MIMIC-CXR containing Normal, Congestive Heart Failure (CHF), and Pneumonia cases. We use 976 images for training and 107 images for testing.

- **SIIM-ACR**  
  A binary chest X-ray classification dataset for distinguishing pneumothorax from normal cases. We use 1,000 images for training and 250 images for testing.

The repository does not redistribute chest X-ray images or radiologist gaze data. Please obtain the datasets from their respective official sources and comply with their licenses and data-use requirements.

## Training and Evaluation

`main.py` is the single entry point for both training and evaluation.


## Results

![SwiGAT result](fig/perform.png) 

The reported results are averaged over three runs with different random seeds.


