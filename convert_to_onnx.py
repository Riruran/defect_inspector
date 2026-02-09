import torch
from torchvision import models
import os

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("model/model.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

onnx_path = "model/model.onnx"
os.makedirs("model", exist_ok=True)

torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=10,  # ✅ ここはOK
    operator_export_type=torch.onnx.OperatorExportTypes.ONNX  # ✅ ←追加！
)

print(f"✅ ONNX変換成功！ → {onnx_path}")
