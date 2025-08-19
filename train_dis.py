"""
    实际的训练脚本
"""

"""
    分布式训练的模式
    # 例如两台机器，每台一张卡
    # master 节点
    set MASTER_ADDR=主机IP
    set MASTER_PORT=29500
    set RANK=0
    set WORLD_SIZE=2
    python train_dis.py

    # worker 节点
    set MASTER_ADDR=主机IP
    set MASTER_PORT=29500
    set RANK=1
    set WORLD_SIZE=2
    python train_dis.py
"""
import os
import copy
import time
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.datasets import ImageFolder
from torchvision import transforms
import torch.utils.data as Data
from torch.utils.data.distributed import DistributedSampler
import matplotlib.pyplot as plt
from model import GoogLeNet, Inception
import torch.nn as nn
import pandas as pd
import torch.distributed as dist

# 强制设定，避免 fallback 到 host.docker.internal
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29500"
RANK = "0"
WORLD_SIZE = "2"

os.environ["MASTER_ADDR"] = MASTER_ADDR
os.environ["MASTER_PORT"] = MASTER_PORT
os.environ["RANK"] = RANK
os.environ["WORLD_SIZE"] = WORLD_SIZE


def setup_distributed():
    pass

if torch.cuda.is_available() and torch.backends.cudnn.is_available():
    backend = 'nccl'
else:
    backend = 'gloo'
print(f"Using backend: {backend}")
try:
    # 显式指定 init_method
    dist.init_process_group(
        backend="gloo",
        init_method=f'env://',
        rank=int(RANK),
        world_size=int(WORLD_SIZE)
    )
except Exception as e:
    print(f"Failed to initialize process group: {e}")
    raise

def cleanup_distributed():
    dist.destroy_process_group()

def train_val_data_process():
    ROOT_TRAIN = r'./data/train'
    normalize = transforms.Normalize([0.162,0.151,0.138],[0.058,0.052,0.047])
    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        normalize
    ])
    train_data = ImageFolder(ROOT_TRAIN, transform=train_transform)
    train_len = round(0.8 * len(train_data))
    val_len = len(train_data) - train_len
    train_data, val_data = Data.random_split(train_data, [train_len, val_len])

    # 分布式采样器
    train_sampler = DistributedSampler(train_data)
    val_sampler = DistributedSampler(val_data)

    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        sampler=train_sampler
    )
    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        sampler=val_sampler
    )
    return train_dataloader, val_dataloader, train_sampler, val_sampler

def train_model_process(model, train_dataloader, val_dataloader, train_sampler, val_sampler, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model = DDP(model, device_ids=[device.index] if torch.cuda.is_available() else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    train_loss_all, val_loss_all = [], []
    train_acc_all, val_acc_all = [], []
    since = time.time()

    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)
        train_loss, train_corrects, train_num = 0.0, 0, 0
        val_loss, val_corrects, val_num = 0.0, 0, 0

        for b_x, b_y in train_dataloader:
            b_x, b_y = b_x.to(device), b_y.to(device)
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

        for b_x, b_y in val_dataloader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            model.eval()
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)
            val_loss += loss.item() * b_x.size(0)
            val_corrects += torch.sum(pre_lab == b_y.data)
            val_num += b_x.size(0)

        # 只在主进程统计和保存
        if dist.get_rank() == 0:
            train_loss_all.append(train_loss / train_num)
            train_acc_all.append(train_corrects.double().item() / train_num)
            val_loss_all.append(val_loss / val_num)
            val_acc_all.append(val_corrects.double().item() / val_num)
            print(f"{epoch} train loss:{train_loss_all[-1]:.4f} train acc: {train_acc_all[-1]:.4f}")
            print(f"{epoch} val loss:{val_loss_all[-1]:.4f} val acc: {val_acc_all[-1]:.4f}")
            if val_acc_all[-1] > best_acc:
                best_acc = val_acc_all[-1]
                best_model_wts = copy.deepcopy(model.module.state_dict())
            time_use = time.time() - since
            print(f"训练和验证耗费的时间{time_use//60:.0f}m{time_use%60:.0f}s")

    if dist.get_rank() == 0:
        model.module.load_state_dict(best_model_wts)
        torch.save(best_model_wts, "./Dog_Cat_best_model.pth")
        train_process = pd.DataFrame(data={
            "epoch": range(num_epochs),
            "train_loss_all": train_loss_all,
            "val_loss_all": val_loss_all,
            "train_acc_all": train_acc_all,
            "val_acc_all": val_acc_all,
        })
        return train_process
    else:
        return None

def matplot_acc_loss(train_process):
    if train_process is None:
        return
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
    plt.ylabel("acc")
    plt.legend()
    plt.show()

if __name__ == '__main__':
    setup_distributed()
    GoogLeNet_model = GoogLeNet(Inception)
    train_data, val_data, train_sampler, val_sampler = train_val_data_process()
    train_process = train_model_process(GoogLeNet_model, train_data, val_data, train_sampler, val_sampler, num_epochs=50)
    matplot_acc_loss(train_process)
    cleanup_distributed()