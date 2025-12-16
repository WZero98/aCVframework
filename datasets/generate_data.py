import os
import torch
import numpy as np
import pandas as pd
import cv2
from torch.utils.data import Dataset, ConcatDataset
import albumentations as A
from .dataset import BrainTumorDataset


def get_original_dataset():
    train_df = pd.read_csv('datasets/annotation_files_train.csv')
    train_df = train_df.loc[train_df['class_labels'] != 9, :]
    train_df = train_df.reset_index(drop=True)
    transform_pipeline = A.Compose([
        # resize to (256, 256)
        A.Resize(256, 256, p=1)
    ],
        bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.3),
    )
    train_dataset = BrainTumorDataset(train_df, 'datasets/train/images', transform=transform_pipeline)
    return train_dataset


def get_augmented_dataset():
    train_df = pd.read_csv('datasets/annotation_files_train.csv')
    train_df = train_df.loc[train_df['class_labels'] != 9, :]
    train_df = train_df.reset_index(drop=True)
    transform_pipeline = A.Compose([
        # geometric transforms
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=(-30, 30), p=0.7),
        A.RandomResizedCrop(size=(512, 512), scale=(0.7, 1), p=0.7),
        # pixel level transforms
        A.RandomBrightnessContrast((-0.1, 0.2), (-0.3, 0.3), p=0.5),
        A.ShotNoise((0.05, 0.1), 0.5),
        # resize to (256, 256)
        A.Resize(256, 256, p=1)
    ],
        bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.3),
        seed=128
    )
    augmented_dataset = BrainTumorDataset(train_df, 'datasets/train/images', transform_pipeline)
    return augmented_dataset


def get_val_dataset():
    val_df = pd.read_csv('datasets/annotation_files_valid.csv')
    val_df = val_df.loc[val_df['class_labels'] != 9, :]
    val_df = val_df.reset_index(drop=True)
    transform_pipeline = A.Compose([
        # resize to (256, 256)
        A.Resize(256, 256, p=1)
    ],
        bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.3),
    )
    val_dataset = BrainTumorDataset(val_df, 'datasets/valid/images', transform=transform_pipeline)
    return val_dataset


train_data = ConcatDataset([get_original_dataset(), get_augmented_dataset()])
val_data = get_val_dataset()

if __name__ == '__main__':
    x, y = train_data[0]
    print(x.shape)
    print(y)
