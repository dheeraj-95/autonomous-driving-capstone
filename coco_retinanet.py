"""RetinaNet (ResNet-50 + FPN) for KerasHub, started from COCO weights published on GitHub.

KerasHub's own preset downloads from Kaggle. This module loads the equivalent COCO detector from the
keras-retinanet project (Apache-2.0) instead, which needs no account:
https://github.com/fizyr/keras-retinanet/releases/tag/0.5.1
"""
import h5py
import keras
import keras_hub
import numpy as np
from keras import layers

URL = "https://github.com/fizyr/keras-retinanet/releases/download/0.5.1/resnet50_coco_best_v2.1.0.h5"
BLOCKS = {2: 3, 3: 4, 4: 6, 5: 3}
# Starting point of each class: the closest class among COCO's 80 (person 0, bicycle 1, car 2, motorcycle 3, bus 5, truck 7)
COCO_START = {"articulated_truck": 7, "bicycle": 1, "bus": 5, "car": 2, "motorcycle": 3, "motorized_vehicle": 2,
              "non-motorized_vehicle": 7, "pedestrian": 0, "pickup_truck": 7, "single_unit_truck": 7, "work_van": 7}


@keras.saving.register_keras_serializable(package="capstone")
class ResNet50Encoder(keras_hub.models.Backbone):
    """The original ResNet-50, with the stride in the first 1x1 convolution, as these weights expect."""

    def __init__(self, image_shape=(None, None, 3), **kwargs):
        def conv_bn(x, filters, kernel, stride, suffix):
            if kernel > 1:
                x = layers.ZeroPadding2D(kernel // 2)(x)
            x = layers.Conv2D(filters, kernel, strides=stride, use_bias=False, name=f"res{suffix}")(x)
            return layers.BatchNormalization(epsilon=1e-5, name=f"bn{suffix}")(x)

        inputs = layers.Input(image_shape)
        x = layers.ReLU()(conv_bn(inputs, 64, 7, 2, "_conv1"))
        x = layers.MaxPooling2D(3, 2, padding="same")(x)
        outputs = {}
        for stage, n in BLOCKS.items():
            for b in range(n):
                tag, stride = f"{stage}{'abcdef'[b]}", 2 if b == 0 and stage > 2 else 1
                f = 64 * 2 ** (stage - 2)
                y = layers.ReLU()(conv_bn(x, f, 1, stride, f"{tag}_branch2a"))
                y = layers.ReLU()(conv_bn(y, f, 3, 1, f"{tag}_branch2b"))
                y = conv_bn(y, 4 * f, 1, 1, f"{tag}_branch2c")
                if b == 0:
                    x = conv_bn(x, 4 * f, 1, stride, f"{tag}_branch1")
                x = layers.ReLU()(layers.Add()([x, y]))
            outputs[f"P{stage}"] = x
        super().__init__(inputs=inputs, outputs=x, **kwargs)
        self.pyramid_outputs, self.image_shape = outputs, image_shape

    def get_config(self):
        return super().get_config() | {"image_shape": self.image_shape}


def build_detector(class_names, size, weights_path):
    """KerasHub RetinaNetObjectDetector with COCO weights everywhere, including a warm start for the new class layer."""
    n = len(class_names)
    # these weights expect 0-255 pixels minus the ImageNet mean
    converter = keras_hub.layers.RetinaNetImageConverter(
        image_size=(size, size), bounding_box_format="xyxy", scale=1.0, offset=[-123.68, -116.779, -103.939])
    backbone = keras_hub.models.RetinaNetBackbone(ResNet50Encoder(), min_level=3, max_level=7, use_p5=True)
    model = keras_hub.models.RetinaNetObjectDetector(
        backbone=backbone, num_classes=n, bounding_box_format="xyxy",
        preprocessor=keras_hub.models.RetinaNetObjectDetectorPreprocessor(image_converter=converter),
        prediction_decoder=keras_hub.layers.NonMaxSuppression(
            bounding_box_format="xyxy", from_logits=True, confidence_threshold=0.05, iou_threshold=0.5, max_detections=100))

    with h5py.File(weights_path) as f:
        w = f["model_weights"]
        get = lambda name, part, group=None: w[group or name][name][f"{part}:0"][()]
        for layer in backbone.image_encoder.layers:
            if layer.name.startswith("res"):
                kernel = get("conv1" if "conv1" in layer.name else layer.name, "kernel")
                layer.set_weights([kernel[:, :, ::-1] if "conv1" in layer.name else kernel])   # BGR to RGB
            elif layer.name.startswith("bn"):
                name = "bn_conv1" if "conv1" in layer.name else layer.name
                layer.set_weights([get(name, p) for p in ("gamma", "beta", "moving_mean", "moving_variance")])
        fpn, both = backbone.feature_pyramid, lambda name, group=None: [get(name, "kernel", group), get(name, "bias", group)]
        for i in (3, 4, 5):
            fpn.lateral_conv_layers[f"P{i}"].set_weights(both(f"C{i}_reduced"))
        for i in range(3, 8):
            fpn.output_conv_layers[f"P{i}"].set_weights(both(f"P{i}"))
        for head, kind in ((model.classification_head, "classification"), (model.box_head, "regression")):
            for i, conv in enumerate(head.conv_layers):
                conv.set_weights(both(f"pyramid_{kind}_{i}", f"{kind}_submodel"))

        # class layer: copy the closest COCO class for each of the 9 anchors
        k, b = both("pyramid_classification", "classification_submodel")
        start = [COCO_START[c] for c in class_names]
        model.classification_head.prediction_layer.set_weights(
            [k.reshape(3, 3, 256, 9, 80)[..., start].reshape(3, 3, 256, -1), b.reshape(9, 80)[:, start].ravel()])

        # box layer: these weights predict corner shifts (x1, y1, x2, y2); KerasHub wants centre shift and log size
        k, b = both("pyramid_regression", "regression_submodel")
        mix = 0.2 * np.array([[.5, 0, -1, 0], [0, .5, 0, -1], [.5, 0, 1, 0], [0, .5, 0, 1]], dtype="float32")
        bias = b.reshape(9, 4) @ mix
        for a in range(9):                                   # KerasHub anchors sit half a cell up and left
            ratio, side = (0.5, 1.0, 2.0)[a // 3], 4 * 2 ** ((a % 3) / 3)
            bias[a, 0] += 0.5 / (side / ratio ** 0.5)
            bias[a, 1] += 0.5 / (side * ratio ** 0.5)
        model.box_head.prediction_layer.set_weights([(k.reshape(3, 3, 256, 9, 4) @ mix).reshape(3, 3, 256, 36), bias.ravel()])
    return model
