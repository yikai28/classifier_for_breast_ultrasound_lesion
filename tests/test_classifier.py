import json
import logging
import os
import sys
import tempfile
import types
import unittest
import warnings
from unittest import mock

import numpy as np


def _install_stub_modules():
    """Install lightweight stubs for optional heavy ML dependencies when absent."""
    stubs = {}

    if "cv2" not in sys.modules:
        cv2_mod = types.ModuleType("cv2")
        cv2_mod.COLOR_GRAY2RGB = 1
        cv2_mod.COLOR_BGR2RGB = 2
        cv2_mod.imread = mock.MagicMock()
        cv2_mod.cvtColor = lambda img, code: (
            np.stack([img, img, img], axis=-1) if img.ndim == 2 else img
        )
        stubs["cv2"] = cv2_mod

    if "albumentations" not in sys.modules:
        albu_mod = types.ModuleType("albumentations")

        class _Compose:
            def __init__(self, transforms):
                self.transforms = transforms

            def __call__(self, image):
                return {"image": np.zeros((224, 224, 3), dtype=np.uint8)}

        albu_mod.Compose = _Compose
        albu_mod.LongestMaxSize = lambda **kwargs: None
        albu_mod.PadIfNeeded = lambda **kwargs: None
        albu_mod.OneOf = lambda transforms: None
        albu_mod.RandomRotate90 = lambda **kwargs: None
        albu_mod.HorizontalFlip = lambda **kwargs: None
        albu_mod.VerticalFlip = lambda **kwargs: None
        albu_mod.RandomBrightnessContrast = lambda **kwargs: None
        stubs["albumentations"] = albu_mod

    if "skmultilearn" not in sys.modules:
        skm = types.ModuleType("skmultilearn")
        skm_ms = types.ModuleType("skmultilearn.model_selection")
        skm_is = types.ModuleType("skmultilearn.model_selection.iterative_stratification")

        def _fake_split(X, y, test_size):
            n = len(X)
            split_idx = max(1, int(round(n * (1 - test_size))))
            if split_idx >= n and n > 1:
                split_idx = n - 1
            return X[:split_idx], y[:split_idx], X[split_idx:], y[split_idx:]

        skm_is.iterative_train_test_split = _fake_split
        skm_ms.iterative_stratification = skm_is
        skm.model_selection = skm_ms
        stubs["skmultilearn"] = skm
        stubs["skmultilearn.model_selection"] = skm_ms
        stubs["skmultilearn.model_selection.iterative_stratification"] = skm_is

    if "tensorflow" not in sys.modules:
        tf_mod = types.ModuleType("tensorflow")
        tf_mod.function = lambda fn: fn

        keras_mod = types.ModuleType("tensorflow.keras")
        keras_mod.Input = mock.MagicMock()
        keras_mod.Sequential = mock.MagicMock()
        keras_mod.Model = mock.MagicMock()

        losses_mod = types.ModuleType("tensorflow.keras.losses")

        class _Loss:
            def __init__(self, *args, **kwargs):
                pass

        losses_mod.Loss = _Loss
        keras_mod.losses = losses_mod

        opt_mod = types.ModuleType("tensorflow.keras.optimizers")
        opt_mod.Adam = mock.MagicMock()

        app_mod = types.ModuleType("tensorflow.keras.applications")
        app_mod.MobileNetV2 = mock.MagicMock()
        app_mod.mobilenet_v2 = mock.MagicMock()

        layers_mod = types.ModuleType("tensorflow.keras.layers")
        layers_mod.Dense = mock.MagicMock()
        layers_mod.Dropout = mock.MagicMock()
        exp_mod = types.ModuleType("tensorflow.keras.layers.experimental")
        prep_mod = types.ModuleType("tensorflow.keras.layers.experimental.preprocessing")
        prep_mod.RandomFlip = mock.MagicMock()
        prep_mod.RandomRotation = mock.MagicMock()

        cb_mod = types.ModuleType("tensorflow.keras.callbacks")

        class _Callback:
            def __init__(self):
                self.model = types.SimpleNamespace(stop_training=False)

        cb_mod.Callback = _Callback
        cb_mod.EarlyStopping = mock.MagicMock()
        cb_mod.ModelCheckpoint = mock.MagicMock()

        tf_mod.keras = keras_mod
        stubs["tensorflow"] = tf_mod
        stubs["tensorflow.keras"] = keras_mod
        stubs["tensorflow.keras.losses"] = losses_mod
        stubs["tensorflow.keras.optimizers"] = opt_mod
        stubs["tensorflow.keras.applications"] = app_mod
        stubs["tensorflow.keras.layers"] = layers_mod
        stubs["tensorflow.keras.layers.experimental"] = exp_mod
        stubs["tensorflow.keras.layers.experimental.preprocessing"] = prep_mod
        stubs["tensorflow.keras.callbacks"] = cb_mod

    if "keras_tuner" not in sys.modules:
        kt_mod = types.ModuleType("keras_tuner")

        class _HyperModel:
            pass

        kt_mod.HyperModel = _HyperModel
        kt_mod.Objective = mock.MagicMock()
        kt_mod.RandomSearch = mock.MagicMock()
        kt_mod.HyperParameters = mock.MagicMock()
        stubs["keras_tuner"] = kt_mod

    for name, module in stubs.items():
        sys.modules[name] = module


_install_stub_modules()

from utils.logging_config import JsonFormatter, SERVICE_NAME, get_logger  # noqa: E402
from utils.read_data import ReadData  # noqa: E402
from utils.prep_data import PrepareData  # noqa: E402
from models.customCallbacks import MyEarlyStopping  # noqa: E402
from models.cnn import ConvNN  # noqa: E402
import main as main_module  # noqa: E402


class TestStructuredLogging(unittest.TestCase):
    def test_json_formatter_includes_required_fields(self):
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test event occurred",
            args=(),
            exc_info=None,
        )
        record.event_name = "unit_test_event"
        record.request_id = "req-123"
        record.sample_count = 42

        output = json.loads(formatter.format(record))
        self.assertEqual(output["service_name"], SERVICE_NAME)
        self.assertEqual(output["event_name"], "unit_test_event")
        self.assertEqual(output["level"], "INFO")
        self.assertEqual(output["request_id"], "req-123")
        self.assertEqual(output["sample_count"], 42)
        self.assertEqual(output["message"], "Test event occurred")

    def test_get_logger_is_idempotent(self):
        logger = get_logger("test.idempotent.logger")
        handler_count = len(logger.handlers)
        logger_again = get_logger("test.idempotent.logger")
        self.assertIs(logger, logger_again)
        self.assertEqual(len(logger_again.handlers), handler_count)


class TestReadData(unittest.TestCase):
    def test_get_label_dic_counts(self):
        counts = ReadData.get_label_dic(["oval", "round", "oval", "irregular"])
        self.assertEqual(counts, {"oval": 2, "round": 1, "irregular": 1})

    def test_read_data_missing_dir_raises(self):
        with self.assertRaises(FileNotFoundError):
            ReadData.read_data("/nonexistent/dir", "/nonexistent/annotations.json")

    def test_read_data_missing_annotations_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                ReadData.read_data(tmpdir, os.path.join(tmpdir, "missing.json"))

    def test_read_data_sorted_and_validated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for fname in ("b.png", "a.png"):
                with open(os.path.join(tmpdir, fname), "wb") as f:
                    f.write(b"fake")
            anno_path = os.path.join(tmpdir, "annotations.json")
            with open(anno_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "a.png": {"shape": "oval", "orientation": "parallel"},
                        "b.png": {"shape": "round", "orientation": "not_parallel"},
                    },
                    f,
                )

            fake_img = np.zeros((16, 16, 3), dtype=np.uint8)
            with mock.patch("utils.read_data.cv2.imread", return_value=fake_img):
                images, shapes, oris, locs = ReadData.read_data(tmpdir, anno_path)

            self.assertEqual(len(images), 2)
            self.assertEqual([os.path.basename(p) for p in locs], ["a.png", "b.png"])
            self.assertEqual(shapes, ["oval", "round"])
            self.assertEqual(oris, ["parallel", "not_parallel"])

    def test_read_data_unreadable_image_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "bad.png"), "wb") as f:
                f.write(b"corrupt")
            anno_path = os.path.join(tmpdir, "annotations.json")
            with open(anno_path, "w", encoding="utf-8") as f:
                json.dump({"bad.png": {"shape": "oval", "orientation": "parallel"}}, f)

            with mock.patch("utils.read_data.cv2.imread", return_value=None):
                with self.assertRaises(ValueError):
                    ReadData.read_data(tmpdir, anno_path)

    def test_read_data_missing_annotation_key_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "unlisted.png"), "wb") as f:
                f.write(b"fake")
            anno_path = os.path.join(tmpdir, "annotations.json")
            with open(anno_path, "w", encoding="utf-8") as f:
                json.dump({}, f)

            fake_img = np.zeros((8, 8, 3), dtype=np.uint8)
            with mock.patch("utils.read_data.cv2.imread", return_value=fake_img):
                with self.assertRaises(KeyError):
                    ReadData.read_data(tmpdir, anno_path)

    def test_get_img_sz_range_empty_and_nonempty(self):
        self.assertEqual(ReadData.get_img_sz_range([]), (None, None))
        imgs = [np.zeros((10, 20, 3)), np.zeros((30, 15, 3))]
        w, h = ReadData.get_img_sz_range(imgs)
        self.assertEqual(w, [10, 30])
        self.assertEqual(h, [15, 20])


class TestPrepareData(unittest.TestCase):
    def test_init_validates_lengths_and_dimensions(self):
        with self.assertRaises(ValueError):
            PrepareData([np.zeros((10, 10, 3))], ["oval"], [], ["a.png"])
        with self.assertRaises(ValueError):
            PrepareData([], [], [], [], resize_width=0, resize_height=224)

    def test_normalize_constant_image_no_nan(self):
        zeros = np.zeros((8, 8, 3), dtype=np.float32)
        result = PrepareData.normalize(zeros)
        self.assertFalse(np.isnan(result).any())
        self.assertTrue(np.allclose(result, 0.5))

    def test_count_label_instance_method_and_deterministic_cats(self):
        imgs = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(3)]
        shapes = ["round", "oval", "oval"]
        oris = ["parallel", "not_parallel", "not_parallel"]
        locs = ["1.png", "2.png", "3.png"]

        prep = PrepareData(imgs, shapes, oris, locs)
        counts = prep.count_label(dict(prep.cats_dic_default))
        self.assertEqual(counts[("oval", "not_parallel")], 2)
        self.assertEqual(counts[("round", "parallel")], 1)
        self.assertEqual(list(prep.cats_dic.keys()), sorted(prep.cats_dic.keys()))

    def test_train_val_test_split_handles_inhomogeneous_shapes_and_single_sample_splits(self):
        imgs = [
            np.zeros((10 + i * 2, 12 + i, 3), dtype=np.uint8)
            for i in range(10)
        ]
        shapes = ["oval", "round", "irregular", "oval", "round"] * 2
        oris = ["parallel", "not_parallel", "parallel", "not_parallel", "parallel"] * 2
        locs = [f"{i}.png" for i in range(10)]

        prep = PrepareData(imgs, shapes, oris, locs)
        X_train, y_train, X_val, y_val, X_test, y_test, feature_dic = prep.train_val_test_split()
        self.assertEqual(X_train.ndim, 4)
        self.assertEqual(X_val.ndim, 4)
        self.assertEqual(X_test.ndim, 4)
        self.assertEqual(len(X_val), 1)
        self.assertEqual(len(X_test), 1)
        self.assertEqual(len(X_train) + len(X_val) + len(X_test), 10)
        self.assertEqual(feature_dic["oval"], 4)

    def test_train_val_test_split_empty_raises(self):
        prep = PrepareData([], [], [], [])
        with self.assertRaises(ValueError):
            prep.train_val_test_split()


class TestMyEarlyStopping(unittest.TestCase):
    def test_unknown_mode_warns_and_falls_back(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb = MyEarlyStopping(mode="invalid_mode")
        self.assertEqual(cb.mode, "auto")
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_on_epoch_end_missing_metrics_warns_without_crashing(self):
        cb = MyEarlyStopping(patience=2)
        cb.on_train_begin()
        self.assertEqual(cb.best, np.inf)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb.on_epoch_end(0, logs=None)
            cb.on_epoch_end(1, logs={"loss": 0.5})
        self.assertEqual(len(caught), 2)
        self.assertFalse(cb.model.stop_training)

    def test_on_epoch_end_stops_after_patience(self):
        cb = MyEarlyStopping(patience=1, verbose=1)
        cb.on_train_begin()
        cb.on_epoch_end(0, logs={"val_loss": 0.5, "loss": 0.5})
        cb.on_epoch_end(1, logs={"val_loss": 0.6, "loss": 0.6})
        cb.on_epoch_end(2, logs={"val_loss": 0.7, "loss": 0.7})
        self.assertTrue(cb.model.stop_training)
        self.assertEqual(cb.stopped_epoch, 2)
        cb.on_train_end()


class TestConvNNHelpers(unittest.TestCase):
    def test_post_process_pred_breaks_ties_safely(self):
        model = ConvNN(batch_size=2, nb_labels=5, epochs=1, weights=[1.0] * 5)
        # Tied probabilities in both shape (:3) and orientation (-2:)
        y_pred = np.array([
            [0.5, 0.5, 0.1, 0.5, 0.5],
            [0.1, 0.9, 0.2, 0.2, 0.8],
        ], dtype=np.float32)
        processed = model.post_process_pred(y_pred)
        # Each sample must have exactly 1 shape and 1 orientation selected
        self.assertTrue(np.all(processed[:, :3].sum(axis=1) == 1))
        self.assertTrue(np.all(processed[:, -2:].sum(axis=1) == 1))

        names = ["oval", "round", "irregular", "parallel", "not_parallel"]
        pairs = model.get_shape_orientation(processed, names)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "nested_preds")
            model.write_preds_to_json(["0.png", "1.png"], pairs, out_dir)
            with open(os.path.join(out_dir, "predictions.json"), encoding="utf-8") as f:
                saved = json.load(f)
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[1]["shape"], "round")
        self.assertEqual(saved[1]["orientation"], "not_parallel")

    def test_calculate_f1_and_write_metrics_json_serializable(self):
        model = ConvNN(batch_size=2, nb_labels=5, epochs=1, weights=[1.0] * 5)
        with self.assertRaises(ValueError):
            model.calculate_f1(np.empty((0, 5)), np.empty((0, 5)))

        y_true = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1]], dtype=np.float32)
        y_pred = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1]], dtype=np.float32)
        metrics = model.calculate_f1(y_true, y_pred)
        names = ["oval", "round", "irregular", "parallel", "not_parallel"]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "nested_results")
            results = model.write_metrics_to_json(*metrics, names, out_dir)
            with open(os.path.join(out_dir, "eval_metric_results.json"), encoding="utf-8") as f:
                loaded = json.load(f)
        self.assertEqual(loaded["shape acc"], 1.0)
        self.assertEqual(loaded["ori acc"], 1.0)
        self.assertEqual(results["average total"], loaded["average total"])

    def test_load_trained_weights_missing_file_raises(self):
        model = ConvNN(batch_size=2, nb_labels=5, epochs=1, weights=[1.0] * 5)
        model.model = mock.MagicMock()
        with self.assertRaises(FileNotFoundError):
            model.load_trained_weights("/nonexistent/weights.h5")


class TestMainCLI(unittest.TestCase):
    def test_compute_class_weights_handles_zero(self):
        weights = main_module.compute_class_weights({"oval": 10, "round": 0, "irregular": 4})
        self.assertEqual(weights, [10.0, 0.0, 25.0])

    def test_arg_parser_rejects_invalid_mode(self):
        parser = main_module.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--mode", "invalid"])
        args = parser.parse_args(["--mode", "pred", "--weights-path", "custom.h5"])
        self.assertEqual(args.mode, "pred")
        self.assertEqual(args.weights_path, "custom.h5")

    def test_predict_loads_trained_weights_and_bounds_batch_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = os.path.join(tmpdir, "weights_best.h5")
            with open(weights_path, "wb") as f:
                f.write(b"fake-weights")

            X = np.zeros((100, 224, 224, 3), dtype=np.uint8)
            img_names = [f"{i}.png" for i in range(100)]
            feature_names = ["oval", "round", "irregular", "parallel", "not_parallel"]

            with mock.patch.object(main_module, "ConvNN") as mock_cnn_cls:
                mock_instance = mock_cnn_cls.return_value
                main_module.predict(
                    X,
                    img_names,
                    [1.0] * 5,
                    feature_names,
                    best_model_path=weights_path,
                    pred_save_dir=tmpdir,
                )
                mock_cnn_cls.assert_called_once()
                _, kwargs = mock_cnn_cls.call_args
                self.assertEqual(kwargs["batch_size"], main_module.DEFAULT_BATCH_SIZE)
                mock_instance.load_trained_weights.assert_called_once_with(weights_path)
                mock_instance.predict.assert_called_once_with(X, img_names, feature_names, tmpdir)

    def test_predict_and_test_raise_on_missing_weights(self):
        X = np.zeros((2, 224, 224, 3), dtype=np.uint8)
        y = np.zeros((2, 5), dtype=np.int8)
        with self.assertRaises(FileNotFoundError):
            main_module.predict(X, ["0.png", "1.png"], [1.0] * 5, [], best_model_path="/missing.h5")
        with self.assertRaises(FileNotFoundError):
            main_module.test(X, y, [1.0] * 5, [], best_model_path="/missing.h5")


if __name__ == "__main__":
    unittest.main()
