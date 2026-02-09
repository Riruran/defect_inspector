# defect_inspector（PyTorch 学習 → ONNX 変換 → C++ 推論）

画像から良品 / 不良品を2クラス分類するモデルを学習し、ONNXに変換して C++（ONNX Runtime）で推論できるところまで通したサンプルです。  
C++側は OpenCV で前処理して NCHW（1x3x224x224）で入力します。

## 構成
- `train.py`：学習（PyTorch）
- `convert_to_onnx.py`：ONNX 変換
- `model/model.onnx`：変換後モデル
- `onnx_infer_cpp/`：C++ 推論（ONNX Runtime + OpenCV）
- `data/sample/good`, `data/sample/defect`：動作確認用のサンプル画像

## C++ 推論（Windows / vcpkg）
OpenCV は vcpkg で入れます。

### 依存
- Visual Studio 2022
- CMake
- vcpkg（opencv4）
- ONNX Runtime（このリポジトリ内の `onnxruntime-win-x64-1.21.0` を使用）

### ビルド
```powershell
cd onnx_infer_cpp
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:\dev\vcpkg\scripts\buildsystems\vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Debug
```
### 実行
```powershell
.\build\Debug\onnx_infer.exe ..\model\model.onnx ..\data\sample\good\00001.jpg

出力例（動作確認）

good サンプル：

good: 99.99% 前後

defect: 0.00% 前後

defect サンプル：

defect: 100% 近い

good: 0.00% 近い

※ confidence が極端に張り付く場合は、学習時の transforms と推論側前処理（RGB/BGR、Normalize の有無、入力サイズ）を優先的に確認します。