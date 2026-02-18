# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# %%
accelerator = torch.accelerator.current_accelerator()
device = accelerator.type if accelerator is not None else "cpu"
print(f"Using {device} device")

# %%
train_data = datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]
            ),
        ]
    ),
)
val_data = datasets.CIFAR10(
    root="data",
    train=False,
    download=True,
    transform=transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]
            ),
        ]
    ),
)
# %%

batch_size = 128
train_dataloader = DataLoader(
    train_data, batch_size=batch_size, shuffle=True, num_workers=2
)
val_dataloader = DataLoader(val_data, batch_size=batch_size, num_workers=2)

# %%
n = 9  # ResNet56 for CIFAR-10


class Block(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class ResnetCIFAR10(nn.Module):
    def __init__(self, n):
        super(ResnetCIFAR10, self).__init__()
        self.in_planes = 16

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, n, stride=1)
        self.layer2 = self._make_layer(32, n, stride=2)
        self.layer3 = self._make_layer(64, n, stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 10)

    def _make_layer(self, planes, n, stride):
        strides = [stride] + [1] * (n - 1)
        layers = []
        for s in strides:
            layers.append(Block(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


resnet = ResnetCIFAR10(n).to(device)

# %%
# He (Kaiming) initialization
for m in resnet.modules():
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

total_params = sum(p.numel() for p in resnet.parameters())
print(f"ResNet-{6 * n + 2} | Total parameters: {total_params:,}")

# %%
num_epochs = 182
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(resnet.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[91, 137], gamma=0.1)

# %%
train_losses = []
train_accs = []
val_losses = []
val_accs = []


def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return running_loss / total, 100.0 * correct / total


for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(
        resnet, train_dataloader, criterion, optimizer
    )
    val_loss, val_acc = evaluate(resnet, val_dataloader, criterion)
    scheduler.step()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    current_lr = optimizer.param_groups[0]["lr"]
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"LR: {current_lr:.4f} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

print(f"\nBest Val Acc: {max(val_accs):.2f}% at epoch {np.argmax(val_accs) + 1}")

# %%

epochs = np.arange(1, num_epochs + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs, train_losses, label="Train Loss", linewidth=1.5)
axes[0].plot(epochs, val_losses, label="Val Loss", linewidth=1.5)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_title("ResNet-56 on CIFAR-10: Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, train_accs, label="Train Accuracy", linewidth=1.5)
axes[1].plot(epochs, val_accs, label="Val Accuracy", linewidth=1.5)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_title("ResNet-56 on CIFAR-10: Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 5))
train_errors = [100.0 - a for a in train_accs]
val_errors = [100.0 - a for a in val_accs]
ax.plot(epochs, train_errors, label="Train Error", linewidth=1.5, linestyle="--")
ax.plot(epochs, val_errors, label="Test Error", linewidth=1.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Error (%)")
ax.set_title("ResNet-56 on CIFAR-10: Error Rate (Paper Fig. 6 Style)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.savefig("error_rate.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 3))
lrs = []
temp_optimizer = optim.SGD(resnet.parameters(), lr=0.1, momentum=0.9)
temp_scheduler = optim.lr_scheduler.MultiStepLR(
    temp_optimizer, milestones=[91, 137], gamma=0.1
)
for _ in range(num_epochs):
    lrs.append(temp_optimizer.param_groups[0]["lr"])
    temp_scheduler.step()
ax.plot(range(1, num_epochs + 1), lrs, linewidth=2, color="tab:red")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning Rate")
ax.set_title("Learning Rate Schedule")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
plt.savefig("lr_schedule.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
cifar10_classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

fig, axes = plt.subplots(5, 10, figsize=(20, 10))
fig.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=14)
mean = np.array([0.4914, 0.4822, 0.4465])
std = np.array([0.2023, 0.1994, 0.2010])

indices = np.random.choice(len(val_data), 50, replace=False)
for i, idx in enumerate(indices):
    row, col = divmod(i, 10)
    img, label = val_data[idx]
    img_display = img.numpy().transpose(1, 2, 0) * std + mean
    img_display = np.clip(img_display, 0, 1)

    with torch.no_grad():
        pred = resnet(img.unsqueeze(0).to(device)).argmax(1).item()

    axes[row, col].imshow(img_display)
    color = "green" if pred == label else "red"
    axes[row, col].set_title(
        f"P:{cifar10_classes[pred]}\nT:{cifar10_classes[label]}",
        fontsize=7,
        color=color,
    )
    axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150, bbox_inches="tight")
plt.show()
