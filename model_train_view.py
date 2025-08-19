"""
    pytorch 模型训练 + 损失可视化
"""

import copy
import time
import torch
from torchvision.datasets import ImageFolder
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import GoogLeNet, Inception
import torch.nn as nn
import pandas as pd
from torch.utils.tensorboard import SummaryWriter  # ✅ 新增

def train_val_data_process():
    ROOT_TRAIN = r'./data/train'

    normalize = transforms.Normalize([0.162, 0.151, 0.138], [0.058, 0.052, 0.047])

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])

    train_data = ImageFolder(ROOT_TRAIN, transform=train_transform)
    print(train_data.class_to_idx)

    train_data, val_data = Data.random_split(train_data, [
        round(0.8 * len(train_data)),
        round(0.2 * len(train_data))
    ])

    train_dataloader = Data.DataLoader(dataset=train_data, batch_size=64, shuffle=True, num_workers=4)
    val_dataloader = Data.DataLoader(dataset=val_data, batch_size=64, shuffle=True, num_workers=4)

    return train_dataloader, val_dataloader

def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    model = model.to(device)
    best_model_wts = copy.deepcopy(model.state_dict())

    best_acc = 0.0
    train_loss_all = []
    val_loss_all = []
    train_acc_all = []
    val_acc_all = []
    since = time.time()

    writer = SummaryWriter(log_dir="./runs/DogCat")  # ✅ 初始化 TensorBoard

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch, num_epochs - 1))
        print("-" * 10)

        train_loss = 0.0
        train_corrects = 0
        val_loss = 0.0
        val_corrects = 0
        train_num = 0
        val_num = 0

        for step, (b_x, b_y) in enumerate(train_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.train()

            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * b_x.size(0)
            train_corrects += torch.sum(pre_lab == b_y.data)
            train_num += b_x.size(0)

        for step, (b_x, b_y) in enumerate(val_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.eval()

            with torch.no_grad():
                output = model(b_x)
                pre_lab = torch.argmax(output, dim=1)
                loss = criterion(output, b_y)

            val_loss += loss.item() * b_x.size(0)
            val_corrects += torch.sum(pre_lab == b_y.data)
            val_num += b_x.size(0)

        train_loss_epoch = train_loss / train_num
        val_loss_epoch = val_loss / val_num
        train_acc_epoch = train_corrects.double().item() / train_num
        val_acc_epoch = val_corrects.double().item() / val_num

        train_loss_all.append(train_loss_epoch)
        val_loss_all.append(val_loss_epoch)
        train_acc_all.append(train_acc_epoch)
        val_acc_all.append(val_acc_epoch)

        print(f"{epoch} train loss: {train_loss_epoch:.4f} train acc: {train_acc_epoch:.4f}")
        print(f"{epoch} val loss:   {val_loss_epoch:.4f} val acc:   {val_acc_epoch:.4f}")

        # ✅ 写入 TensorBoard
        writer.add_scalar("Loss/train", train_loss_epoch, epoch)
        writer.add_scalar("Loss/val", val_loss_epoch, epoch)
        writer.add_scalar("Accuracy/train", train_acc_epoch, epoch)
        writer.add_scalar("Accuracy/val", val_acc_epoch, epoch)

        if val_acc_epoch > best_acc:
            best_acc = val_acc_epoch
            best_model_wts = copy.deepcopy(model.state_dict())

        time_use = time.time() - since
        print("训练和验证耗费的时间 {:.0f}m {:.0f}s".format(time_use // 60, time_use % 60))

    writer.close()  # ✅ 关闭 TensorBoard 写入器

    model.load_state_dict(best_model_wts)
    torch.save(best_model_wts, "./Dog_Cat_best_model.pth")

    train_process = pd.DataFrame(data={
        "epoch": range(num_epochs),
        "train_loss_all": train_loss_all,
        "val_loss_all": val_loss_all,
        "train_acc_all": train_acc_all,
        "val_acc_all": val_acc_all,
    })

    return train_process

def matplot_acc_loss(train_process):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process['epoch'], train_process.train_loss_all, "ro-", label="Train loss")
    plt.plot(train_process['epoch'], train_process.val_loss_all, "bs-", label="Val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process.train_acc_all, "ro-", label="Train acc")
    plt.plot(train_process['epoch'], train_process.val_acc_all, "bs-", label="Val acc")
    plt.xlabel("epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()

if __name__ == '__main__':
    GoogLeNet = GoogLeNet(Inception)
    train_data, val_data = train_val_data_process()
    train_process = train_model_process(GoogLeNet, train_data, val_data, num_epochs=50)
    matplot_acc_loss(train_process)
