import argparse
import json
import os
import sys
import numpy as np
from utils.logging_config import get_logger
from utils.read_data import ReadData
from utils.prep_data import PrepareData
from models.cnn import ConvNN
import keras_tuner as kt
from keras_tuner import Objective
import tensorflow as tf

logger = get_logger(__name__)

VALID_MODES = ['parameter_search', 'train', 'test', 'pred']
DEFAULT_BATCH_SIZE = 32


def compute_class_weights(feature_dic):
    """Compute inverse-frequency class weights safely without division by zero."""
    return [
        round(100.0 / value, 2) if value > 0 else 0.0
        for value in feature_dic.values()
    ]


def preprocessing(image_folder_location, annotations_location):
    dataset = ReadData(image_folder_location, annotations_location)
    data_prepare = PrepareData(
        dataset.images,
        dataset.shape_labels,
        dataset.orientation_labels,
        dataset.image_locations,
        resize_width=224,
        resize_height=224,
    )
    return data_prepare


def parameter_search(X_train, y_train, X_val, y_val, weights, hp):
    model = ConvNN(batch_size=DEFAULT_BATCH_SIZE, nb_labels=5, epochs=30, weights=weights)
    objective = Objective('val_macro_f1', direction='max')
    tuner = kt.RandomSearch(
        hypermodel=model.parameter_search,
        objective=objective,
        max_trials=100,
        executions_per_trial=2,
        overwrite=True,
        directory="results",
        project_name="parameter_search",
    )
    tuner.search_space_summary()
    tuner.search(
        X_train,
        y_train,
        epochs=100,
        validation_data=(X_val, y_val),
        callbacks=[tf.keras.callbacks.EarlyStopping('val_macro_f1', mode="max", patience=15)],
    )
    # Get the best hyperparameters from the tuner
    best_hps = tuner.get_best_hyperparameters(1)[0]
    # Convert the best hyperparameters object to a dictionary
    best_hps_dict = best_hps.get_config()
    # Write the dictionary to a JSON file
    with open('best_hps.json', 'w', encoding='utf-8') as f:
        json.dump(best_hps_dict, f, indent=4)


def train(X_train, y_train, X_val, y_val, weights):
    model = ConvNN(batch_size=DEFAULT_BATCH_SIZE, nb_labels=5, epochs=100, weights=weights)
    model.setup(units=448, dropout_rate=0.4, lr=1e-4)
    model.fit(X_train, y_train, X_val, y_val)


def test(X_test, y_test, weights, feature_names, best_model_path="weights_best.h5", eval_save_dir='results'):
    if not os.path.isfile(best_model_path):
        raise FileNotFoundError(f"Trained weights file not found: {best_model_path}")
    batch_size = min(DEFAULT_BATCH_SIZE, max(1, X_test.shape[0]))
    model = ConvNN(batch_size=batch_size, nb_labels=5, epochs=100, weights=weights)
    model.setup(units=448, dropout_rate=0.4, lr=1e-4)
    model.load_trained_weights(best_model_path)
    model.evaluate(X_test, y_test, feature_names, eval_save_dir)


def predict(X, img_names, weights, feature_names, best_model_path="weights_best.h5", pred_save_dir='predictions'):
    if not os.path.isfile(best_model_path):
        raise FileNotFoundError(f"Trained weights file not found: {best_model_path}")
    batch_size = min(DEFAULT_BATCH_SIZE, max(1, len(img_names)))
    model = ConvNN(batch_size=batch_size, nb_labels=5, epochs=100, weights=weights)
    model.setup(units=448, dropout_rate=0.4, lr=1e-4)
    model.load_trained_weights(best_model_path)
    logger.info(
        "Running inference on input batch",
        extra={"event_name": "predict_start", "input_shape": list(X.shape), "batch_size": batch_size},
    )
    model.predict(X, img_names, feature_names, pred_save_dir)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Breast ultrasound lesion shape and orientation classifier.'
    )
    parser.add_argument(
        "--mode", help="Execution mode: parameter_search, train, test, pred",
        type=str, choices=VALID_MODES, required=False, default='parameter_search',
    )
    parser.add_argument(
        "--img-dir", help="Directory of images.",
        type=str, required=False, default='data/tech_task_data',
    )
    parser.add_argument(
        "--annotations", help="Input json annotation file",
        type=str, required=False, default='data/annotations.json',
    )
    parser.add_argument(
        "--eval-save-dir", help="results save directory",
        type=str, required=False, default='results',
    )
    parser.add_argument(
        "--pred-save-dir", help="extra predictions save directory",
        type=str, required=False, default='predictions',
    )
    parser.add_argument(
        "--weights-path", help="Path to trained model weights (.h5)",
        type=str, required=False, default='weights_best.h5',
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logger.info(
        "Starting classifier pipeline",
        extra={"event_name": "pipeline_start", "mode": args.mode},
    )

    try:
        data_prepare = preprocessing(args.img_dir, args.annotations)

        if args.mode == 'pred':
            os.makedirs(args.pred_save_dir, exist_ok=True)
            feature_names = list(data_prepare.mlb.classes)
            weights = [1.0] * len(feature_names)
            X = np.array([data_prepare.resize(image=img)["image"] for img in data_prepare.imgs])
            img_names = [os.path.basename(location) for location in data_prepare.img_locations]
            predict(
                X,
                img_names,
                weights,
                feature_names,
                best_model_path=args.weights_path,
                pred_save_dir=args.pred_save_dir,
            )
            return

        X_train, y_train, X_val, y_val, X_test, y_test, feature_dic = data_prepare.train_val_test_split()
        feature_names = list(feature_dic.keys())
        weights = compute_class_weights(feature_dic)
        hp = kt.HyperParameters()

        if args.mode == 'parameter_search':
            os.makedirs(args.eval_save_dir, exist_ok=True)
            parameter_search(X_train, y_train, X_val, y_val, weights, hp)
        elif args.mode == 'train':
            train(X_train, y_train, X_val, y_val, weights)
        elif args.mode == 'test':
            os.makedirs(args.eval_save_dir, exist_ok=True)
            test(
                X_test,
                y_test,
                weights,
                feature_names,
                best_model_path=args.weights_path,
                eval_save_dir=args.eval_save_dir,
            )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error(
            "Pipeline failed due to invalid input or missing file",
            extra={"event_name": "pipeline_error", "mode": args.mode, "error": str(exc)},
        )
        sys.exit(1)


if __name__ == '__main__':
    main()