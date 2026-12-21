import cv2
import numpy as np
import paddle
from paddle import nn


class AODNet(nn.Layer):
    """Five-layer K estimator and image reconstruction from Li et al. (2017)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2D(3, 3, 1)
        self.conv2 = nn.Conv2D(3, 3, 3, padding=1)
        self.conv3 = nn.Conv2D(6, 3, 5, padding=2)
        self.conv4 = nn.Conv2D(6, 3, 7, padding=3)
        self.conv5 = nn.Conv2D(12, 3, 3, padding=1)
        # Start near the identity while keeping gradients through the earlier layers.
        nn.initializer.KaimingNormal()(self.conv5.weight)
        with paddle.no_grad():
            self.conv5.weight.set_value(self.conv5.weight * 0.05)
        nn.initializer.Constant(1.0)(self.conv5.bias)
        self.relu = nn.ReLU()

    def estimate(self, image):
        first = self.relu(self.conv1(image))
        second = self.relu(self.conv2(first))
        third = self.relu(self.conv3(paddle.concat([first, second], axis=1)))
        fourth = self.relu(self.conv4(paddle.concat([second, third], axis=1)))
        features = paddle.concat([first, second, third, fourth], axis=1)
        return self.relu(self.conv5(features))

    def forward(self, image):
        return self.relu(self.estimate(image) * (image - 1.0) + 1.0)


def tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0


def fit(image, longest):
    height, width = image.shape[:2]
    ratio = min(1, longest / max(height, width))
    if ratio == 1:
        return image
    return cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                      interpolation=cv2.INTER_AREA)


def restore(estimate, bgr, longest=640):
    # Estimate K at the processing resolution, then apply it to the original pixels.
    low = fit(bgr, longest)
    k = estimate(tensor(low)[None])[0].transpose(1, 2, 0)
    if low.shape != bgr.shape:
        k = cv2.resize(k, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    clean = np.rint(np.clip(k * (rgb - 1) + 1, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(clean, cv2.COLOR_RGB2BGR)
