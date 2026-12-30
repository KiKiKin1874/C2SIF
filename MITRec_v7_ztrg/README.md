# MITRec：Modality Intertwined Tensorization Decomposition for Multimodal Recommendation

## Overview

The following content presents the structure of our model:
<p align="center">
   <img src="img/framework.png" width="900">
</p>

## Dataset

Download from Google Drive: [Baby/Sports/Clothing](https://drive.google.com/drive/folders/1BxObpWApHbGx9jCQGc8z52cV3t9_NE0f)
. The data contains text and image features extracted from Sentence-Transformers and VGG-16.Please refer to their official repository to download the pre-processed dataset, which should be placed in the data directory.

## Requirements

+ Linux
+ Python 3.7
+ torch==1.12.1+cu113
+ torchmetrics==0.11.4
+ dgl==1.0.2+cu113
+ shortuuid==1.0.11

## RUN

```bash
# Run the following command:
python main.py --gpu 0 --seed 1 --dataset $DATASET --result_dir results --method MITRec
# Note: $DATASET can be 'baby', 'sports', or 'clothing'.
```
