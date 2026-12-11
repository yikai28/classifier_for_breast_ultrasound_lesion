import numpy as np
from skmultilearn.model_selection.iterative_stratification import iterative_train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import albumentations as A

try:
    from utils.logging_config import get_logger
except ImportError:
    from logging_config import get_logger

logger = get_logger(__name__)


class PrepareData:
    def __init__(self, imgs, shape_labels, orientation_labels, img_locations, resize_width=224, resize_height=224):
        if not (len(imgs) == len(shape_labels) == len(orientation_labels) == len(img_locations)):
            raise ValueError(
                "imgs, shape_labels, orientation_labels, and img_locations must have equal lengths"
            )
        if resize_width <= 0 or resize_height <= 0:
            raise ValueError("resize_width and resize_height must be positive integers")

        self.imgs = imgs
        self.img_locations = img_locations
        self.shape_labels = shape_labels
        self.orientation_labels = orientation_labels
        self.labels = [[self.shape_labels[i], self.orientation_labels[i]] for i in range(len(self.shape_labels))]
        self.resize_width = resize_width
        self.resize_height = resize_height

        self.mlb = MultiLabelBinarizer(classes=['oval', 'round', 'irregular', 'parallel', 'not_parallel'])
        self.get_unique_label()
        self.get_label_cats()

        # set the resize transformation
        self.resize = A.Compose([
                A.LongestMaxSize(max_size=max(self.resize_height, self.resize_width), interpolation=1),
                A.PadIfNeeded(min_height=self.resize_height, min_width=self.resize_width, border_mode=0, value=(0, 0, 0)),
        ])
        # Specify data augmentations here
        self.transformations = A.Compose([
                A.OneOf([
                    A.RandomRotate90(p=0.5),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomBrightnessContrast(p=0.2),
                ]),
        ])

    def get_unique_label(self):
        # get the category type deterministically
        self.cats_dic_default = {}
        unique_shape_labels = sorted(set(self.shape_labels))
        unique_orientation_labels = sorted(set(self.orientation_labels))
        for shape_label in unique_shape_labels:
            for orientation_label in unique_orientation_labels:
                self.cats_dic_default.setdefault((shape_label, orientation_label), 0)

    def get_label_cats(self):
        self.cats_dic = {}
        cat_id = 0
        for key in self.cats_dic_default.keys():
            self.cats_dic[key] = cat_id
            cat_id += 1
        logger.info(
            "Initialized label category mapping",
            extra={"event_name": "label_cats_initialized", "category_count": len(self.cats_dic)},
        )

    @staticmethod
    def normalize(pixels):
        mean, std = pixels.mean(), pixels.std()
        if std == 0:
            return np.full_like(pixels, 0.5, dtype=np.float32)
        pixels = (pixels - mean) / std
        pixels = np.clip(pixels, -1.0, 1.0)
        pixels = (pixels + 1.0) / 2.0

        return pixels

    def count_label(self, cats_dic_default):
        for label in self.labels:
            cats_dic_default[tuple(label)] += 1
        logger.info(
            "Counted label combinations",
            extra={"event_name": "label_counts_computed", "total_labels": len(self.labels)},
        )
        return cats_dic_default

    def covert_onehot_label(self, labels):
        labels = self.mlb.inverse_transform(labels)
        labels_encode = [self.cats_dic[tuple(label)] for label in labels]
        return labels_encode

    def train_val_test_split(self):
        if not self.imgs:
            raise ValueError("Cannot split an empty dataset.")

        # multi-label stratification methods to split train, val, test 0.8, 0.1, 0.1
        mlb_label = self.mlb.fit_transform(self.labels)
        feature_names = list(self.mlb.classes_)
        logger.info(
            "Prepared multi-label features for stratified split",
            extra={"event_name": "split_start", "features": feature_names, "sample_count": len(self.imgs)},
        )
        indices = np.arange(len(self.imgs)).reshape(-1, 1)
        y = np.array(mlb_label)
        # get the different features number
        feature_nums = np.count_nonzero(y, axis=0)
        # calculate the different features number dictionary
        feature_dic = {}
        for feature_name, feature_num in zip(feature_names, feature_nums):
            feature_dic[feature_name] = int(feature_num)
        # set the random seeds
        random_state = 42
        np.random.seed(random_state)
        # split the data to train, val, test 0.8, 0.1, 0.1 using indices
        idx_train, y_train, idx_val_test, y_val_test = iterative_train_test_split(indices, y, 0.2)
        idx_val, y_val, idx_test, y_test = iterative_train_test_split(idx_val_test, y_val_test, 0.5)

        # resize images for each split
        X_train = np.array([self.resize(image=self.imgs[int(i)])["image"] for i in idx_train.ravel()])
        X_val = np.array([self.resize(image=self.imgs[int(i)])["image"] for i in idx_val.ravel()])
        X_test = np.array([self.resize(image=self.imgs[int(i)])["image"] for i in idx_test.ravel()])

        return X_train, y_train, X_val, y_val, X_test, y_test, feature_dic

if __name__ == '__main__':
    from read_data import ReadData
    image_folder_location = 'data/tech_task_data' 
    annotations_location = 'data/annotations.json'
    dataset = ReadData(image_folder_location, annotations_location)
    print(dataset.image_locations[:10])
    data_prepare = PrepareData(dataset.images, dataset.shape_labels, dataset.orientation_labels, dataset.image_locations, 
                                resize_width=224, resize_height=224)
    X_train, y_train, X_val, y_val, X_test, y_test, feature_dic = data_prepare.train_val_test_split()
    
    print(X_train.shape, X_val.shape, X_test.shape)
    print(y_train.shape, y_val.shape, y_test.shape)
    print(feature_dic)






