import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
from torchvision.transforms import InterpolationMode

print("🔄 画像前処理の準備中...")
# データ前処理
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),  # ← 必ずここでテンソルに変換
        transforms.Normalize([0.485, 0.456, 0.406],  # 平均（ImageNet準拠）
                             [0.229, 0.224, 0.225])  # 標準偏差（ImageNet準拠）
    ])
}


data_dir = "data"

print("📂 データセットを読み込み中...")
train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), data_transforms["train"])
print(f"✅ 読み込み完了！画像数: {len(train_dataset)} 枚")

print("📦 DataLoader を準備中...")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
print(f"✅ DataLoader 準備完了（バッチ数: {len(train_loader)}）")

print("🧠 ResNet18 モデルを準備中...")
model = models.resnet18(pretrained=True)  # 警告気にしなくてOK
model.fc = nn.Linear(model.fc.in_features, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("🚀 学習を開始します！")

for epoch in range(20):
    print(f"\n--- Epoch {epoch+1} / 20 ---")
    model.train()
    running_loss = 0.0

    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 進捗を10バッチごとに表示
        if (i + 1) % 10 == 0:
            print(f"  🟢 バッチ {i+1}/{len(train_loader)} - 損失: {loss.item():.4f}")

    print(f"✅ Epoch {epoch+1} 完了 - 合計Loss: {running_loss:.4f}")

# モデル保存
save_path = "model/model.pth"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
torch.save(model.state_dict(), save_path)
print(f"\n✅ モデルを保存しました！ → {save_path}")
