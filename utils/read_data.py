#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from collections import Counter
from glob import escape as glob_escape, glob
import json
import os
import cv2
import matplotlib.pyplot as plt

try:
    from utils.logging_config import get_logger
except ImportError:
    from logging_config import get_logger

logger = get_logger(__name__)


class ReadData:
    def __init__(self, img_dir, anno_dir):
        self.img_dir = img_dir
        self.anno_dir = anno_dir

        self.images, self.shape_labels, \
        self.orientation_labels, \
        self.image_locations = self.read_data(self.img_dir, self.anno_dir)

        self.ori_label_dic = self.get_label_dic(self.orientation_labels)
        self.shape_label_dic = self.get_label_dic(self.shape_labels)
    
    @staticmethod
    def get_label_dic(label_li):
        return dict(Counter(label_li))

    @staticmethod
    def read_data(image_folder_location, annotations_location):
        """
        Created on 10/2/23 2:54 pm

        @author: melih
        """
        if not os.path.isdir(image_folder_location):
            raise FileNotFoundError(
                f"Image directory not found: {image_folder_location}"
            )
        if not os.path.isfile(annotations_location):
            raise FileNotFoundError(
                f"Annotations file not found: {annotations_location}"
            )

        image_locations = sorted(
            glob(os.path.join(glob_escape(image_folder_location), "*.png"))
        )
        with open(annotations_location, encoding="utf-8") as f:
            annotations = json.load(f)

        if not isinstance(annotations, dict):
            raise ValueError(
                f"Expected JSON object in annotations file: {annotations_location}"
            )

        images = []
        shape_labels = []
        orientation_labels = []

        for loc in image_locations:
            im = cv2.imread(loc)
            if im is None:
                raise ValueError(f"Failed to read image file: {loc}")
            if len(im.shape) == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
            else:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

            image_name = os.path.basename(loc)
            if image_name not in annotations:
                raise KeyError(
                    f"Missing annotation entry for image: {image_name}"
                )
            entry = annotations[image_name]
            if "shape" not in entry or "orientation" not in entry:
                raise KeyError(
                    f"Annotation for '{image_name}' must contain 'shape' and 'orientation' keys"
                )
            shape_label = entry["shape"]
            orientation_label = entry["orientation"]
            images.append(im)
            shape_labels.append(shape_label)
            orientation_labels.append(orientation_label)

        logger.info(
            "Loaded dataset images and annotations",
            extra={
                "event_name": "dataset_loaded",
                "image_count": len(images),
            },
        )
        return images, shape_labels, orientation_labels, image_locations

    def plot_data(self):
        fig = plt.figure()
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.bar(list(self.ori_label_dic.keys()), list(self.ori_label_dic.values()), width=0.3)
        ax1.set_title('Orientation feature')
        ax1.set_ylim([0, len(self.orientation_labels)])
        ax1.bar_label(ax1.containers[0], label_type='edge')
        fig.tight_layout(pad=2.5)

        ax2 = fig.add_subplot(2, 1, 2)
        ax2.bar(list(self.shape_label_dic.keys()), list(self.shape_label_dic.values()), width=0.6)
        ax2.set_title('Shape feature')
        ax2.set_ylim([0, len(self.shape_labels)])
        ax2.bar_label(ax2.containers[0], label_type='edge')
        # Save the full figure...
        fig.savefig('Feature.png')
        plt.close(fig)

    @staticmethod
    def get_img_sz_range(images):
        if not images:
            logger.warning(
                "No images provided to compute size range",
                extra={"event_name": "image_size_range_empty"},
            )
            return None, None
        width = [float("inf"), 0]
        height = [float("inf"), 0]
        for img in images:
            width[0] = min(width[0], img.shape[0])
            width[1] = max(width[1], img.shape[0])
            height[0] = min(height[0], img.shape[1])
            height[1] = max(height[1], img.shape[1])
        logger.info(
            "Computed image size range",
            extra={
                "event_name": "image_size_range",
                "width_range": width,
                "height_range": height,
            },
        )
        return width, height


if __name__ == '__main__':
    image_folder_location = 'data/tech_task_data' 
    annotations_location = 'data/annotations.json'

    dataset = ReadData(image_folder_location, annotations_location)
    images, shape_label, orientation_label, image_locations = dataset.read_data(image_folder_location, annotations_location)

    dataset.get_img_sz_range(images)

    # dataset.plot_data()
    print(dataset.ori_label_dic)
    print(dataset.shape_label_dic)

    # plot_data(shape_label)
    print('total images number:', len(images))
    print('total irregular number', shape_label.count('irregular'))
    print('total oval number', shape_label.count('oval'))
    print('total round number', shape_label.count('round'))
    print('total parallel number', orientation_label.count('parallel'))
    print('total not_parallel number', orientation_label.count('not_parallel'))

