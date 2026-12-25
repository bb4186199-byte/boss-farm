"""Makes models/*.onnx from EasyOCR's models. Only needed once, and not by people who just use the app.

    pip install easyocr onnx        then        python tools/convert_models.py
"""
import json
import sys
from pathlib import Path

import easyocr
import torch

OUT = Path(__file__).resolve().parent.parent / "models"


class Detector(torch.nn.Module):
    """Picture in (bytes, height x width x 3), text and link scores out."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, picture):
        x = picture.permute(2, 0, 1).unsqueeze(0).to(self.mean.dtype)
        return self.net((x - self.mean) / self.std)[0][0].float()


class Recognizer(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, lines):
        x = self.net.FeatureExtraction(lines)
        x = x.permute(0, 3, 1, 2).mean(3)          # the same as its average pooling to width 1
        return self.net.Prediction(self.net.SequenceModeling(x)).float()


def main():
    reader = easyocr.Reader(["en"], gpu=False, quantize=False, verbose=False)
    OUT.mkdir(exist_ok=True)
    options = dict(opset_version=17, dynamo=False, do_constant_folding=True)
    torch.onnx.export(Detector(reader.detector).eval(), torch.zeros(544, 960, 3, dtype=torch.uint8),
                      str(OUT / "detector.onnx"), input_names=["picture"], output_names=["scores"],
                      dynamic_axes={"picture": {0: "h", 1: "w"}, "scores": {0: "h2", 1: "w2"}}, **options)
    torch.onnx.export(Recognizer(reader.recognizer).eval(), torch.zeros(2, 1, 64, 320),
                      str(OUT / "recognizer.onnx"), input_names=["lines"], output_names=["letters"],
                      dynamic_axes={"lines": {0: "n", 3: "w"}, "letters": {0: "n", 1: "t"}}, **options)
    ignored = sorted(set(reader.character) - set(reader.lang_char))
    (OUT / "letters.json").write_text(json.dumps(
        {"letters": reader.character, "ignored": "".join(ignored)}), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
