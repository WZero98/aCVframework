# Author: Wang Pengyu
# Create Date: 2025/11/19

import os
import torch
import numpy as np
import pandas as pd
import cv2
from torch.utils.data import Dataset
import albumentations as A
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def getimagelabel(path: str) -> str:
    """
    Get the corresponding image labels
    :param
    path: the txt file pathname
    :return:
    str: raw label with 5 values: Classes x_center, y_center, width, height(normalized)
    """
    with open(path, 'r+') as f:
        raw_lbs = f.readline()
    return raw_lbs


def get_annotations_files(image_path: str, label_path: str) -> pd.DataFrame:
    image_names = [i.split('.')[0] for i in os.listdir(image_path)]
    label_files = [i for i in os.listdir(label_path)]
    raw_labels = []

    for image_name in image_names:
        file = label_path + '/' + image_name + '.txt'
        if image_name + '.txt' in label_files:
            raw_labels.append(getimagelabel(file))
        else:
            raw_labels.append('9')  # 9 means that there is no corresponding label for that image (missing value).

    df = pd.DataFrame(
        {
            'image_names': [name + '.jpg' for name in image_names],
            'raw_labels': raw_labels,
            'class_labels': [label.split(' ')[0] for label in raw_labels]
        }
    )
    return df


def show_image(img, bbox=None, label=None, cmap=None):
    fig, ax = plt.subplots(1, 1)
    if cmap is not None:
        ax.imshow(img, cmap=cmap)
    else:
        ax.imshow(img)
    if bbox is not None:
        xc, yc, bw, bh = bbox
        width, height = img.shape[0], img.shape[1]
        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        rect = patches.Rectangle(
            (x1, y1),
            np.abs((x2 - x1)),
            np.abs((y2 - y1)),
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )
        ax.add_patch(rect)

        if label:
            ax.text(
                x1,
                y1 - 5,
                f"{label}",
                color="red",
                fontsize=10
            )
    ax.set_axis_off()
    return fig


class BrainTumorDataset(Dataset):
    def __init__(self, annotation_files: pd.DataFrame, path: str, transform: A.BasicTransform | A.BaseCompose = None):
        """
        :param annotation_files: a dataframe of images and their labels.
        :param path: the path where original images locate.
        :param transform: image transform functions
        """
        super().__init__()
        self.annotation_files = annotation_files
        self.path = path
        self.transform = transform

    def __len__(self):
        return len(self.annotation_files)

    def __getitem__(self, idx):
        img_name = self.annotation_files.loc[idx, 'image_names']
        label = self.annotation_files.loc[idx, 'class_labels']
        label = np.array([label])
        # an image only have one bbox
        bbox = [float(i) for i in self.annotation_files.loc[idx, 'raw_labels'].split()[1:]]
        bbox = np.array(bbox).reshape((1, -1))
        img_path = os.path.join(self.path, img_name)
        # opencv load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # if transform is not None
        if self.transform:
            augmented = self.transform(image=img, bboxes=bbox, labels=label)
            img = augmented['image']
            label = augmented['labels']
            bbox = augmented['bboxes']

        img = np.transpose(img, (2, 0, 1))

        if len(bbox) == 0:
            bbox = np.zeros((1, 4))
            label = np.zeros((1, ))

        # print(idx, label, bbox)

        # dtype to float
        img = img.astype(np.float32)
        label = label.astype(np.float32)
        bbox = bbox.astype(np.float32)

        return img, {
            'label': label,
            'bbox': bbox
        }


if __name__ == '__main__':
    train_df = pd.read_csv('datasets/annotation_files_train.csv')
    # train_df = get_annotations_files(
    #     'datasets/train/images',
    #     'datasets/train/labels'
    # )
    # train_df.to_csv('datasets/annotation_files_train.csv', encoding='utf_8_sig', index=False)
    val_df = pd.read_csv('datasets/annotation_files_valid.csv')

    # val_df = get_annotations_files(
    #     'datasets/valid/images',
    #     'datasets/valid/labels'
    # )
    # val_df.to_csv('datasets/annotation_files_valid.csv', encoding='utf_8_sig', index=False)

    train_dataset = BrainTumorDataset(train_df, 'datasets/train/images', transform=None)
    data = train_dataset[0]
    x = data[0].permute(1, 2, 0).numpy()
    y = data[1]
    print(np.max(x))
    img_uint8 = x.astype(np.uint8)
    # plot = show_image(img_uint8, bbox=y['bbox'][0], label=['negative', 'positive'][y['label'][0]])
    # plot.savefig('output.png', bbox_inches='tight')
    # cv2.imwrite("output.png", img_uint8)

    transform_pipeline = A.Compose([
        # geometric transforms
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=(-30, 30), p=0.7),
        A.RandomResizedCrop(size=(512, 512), scale=(0.7, 1), p=0.7),
        # pixel level transforms
        A.RandomBrightnessContrast((-0.1, 0.2), (-0.3, 0.3), p=0.5),
        A.ShotNoise((0.05, 0.1), 0.5),
        # resize to (512, 512)
        A.Resize(512, 512, p=1)
    ],
        bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.3),
        seed=128
    )

    augmented_dataset = BrainTumorDataset(train_df, 'datasets/train/images', transform_pipeline)
    data = augmented_dataset[156]
    x = data[0].permute(1, 2, 0).numpy()
    y = data[1]
    img_uint8 = x.astype(np.uint8)
    plot = show_image(img_uint8, bbox=y['bbox'][0], label=['negative', 'positive'][y['label'][0]])
    plot.savefig('output2.png', bbox_inches='tight')
