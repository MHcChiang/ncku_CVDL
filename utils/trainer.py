import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import OrderedDict
import torch
import torchvision
from torch import nn
from torch import optim
from torchvision.transforms import v2
from tensorboardX import SummaryWriter


class Trainer:
    def __init__(self):
        # Train setting
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"use device: {self.device}")
        self.max_epoch = 100
        self.batch_size = 32
        self.learning_rate = 0.005
        self.transform = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(30),
            v2.ToTensor(),
            v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.net = torchvision.models.vgg19_bn(num_classes=10).to(self.device)
        self.loss = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(
            self.net.parameters(),
            lr=self.learning_rate,
            momentum=0.9
        )

    def load_train_data(self):
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                                download=True, transform=self.transform)
        train_loader = torch.utils.data.DataLoader(trainset, batch_size=self.batch_size,
                                                  shuffle=True, num_workers=4)
        testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                               download=True, transform=self.transform)
        test_loader = torch.utils.data.DataLoader(testset, batch_size=self.batch_size,
                                                 shuffle=False, num_workers=4)
        return train_loader, test_loader

    def train(self):
        train_loader, test_loader = self.load_train_data()
        best_val_acc = None
        writer = SummaryWriter('./model')
        train_logs = []

        for epoch in range(self.max_epoch):
            print(f"At epoch {epoch}, training...\n")
            self.net.train()

            running_loss = 0.0
            correct = 0
            total = 0
            n_batch = 0
            for inputs, labels in train_loader:
                n_batch += 1
                print('At batch: %d ' % n_batch, end='\r')
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                # make prediction
                outputs = self.net(inputs)   #.to(self.device)
                loss = self.loss(outputs, labels)

                # backward and update net by loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

                # predict result
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                train_loss = running_loss / len(train_loader)
                train_accuracy = 100.0 * correct / total

            val_loss, val_accuracy = self.do_validation(test_loader)

            print(f"Epoch {epoch + 1}/{self.max_epoch}, "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%")

            if best_val_acc is None or val_accuracy > best_val_acc:
                # save model
                file_path = './model/epoch_%d.pth' % epoch
                torch.save(self.net.state_dict(), file_path)
                # update best
                print(f"best validation accuracy update: {best_val_acc}>{val_accuracy}")
                best_val_acc = val_accuracy

            # save logging
            writer.add_scalar('TrainingLoss', train_loss, epoch)
            writer.add_scalar('ValidationLoss', val_loss, epoch)
            writer.add_scalar('TrainingAccuracy', train_accuracy, epoch)
            writer.add_scalar('ValidationAccuracy', val_accuracy, epoch)

        return train_logs

    def do_validation(self, test_loader):
        self.net.eval()
        running_loss = 0.0
        correct = 0.
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                # make prediction
                outputs = self.net(inputs)
                loss = self.loss(outputs, labels)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        val_loss = running_loss / len(test_loader)
        val_accuracy = 100.0 * correct / total
        return val_loss, val_accuracy

if __name__ == '__main__':
    trainer = Trainer()
    # trainer.train()
    train_loader, test_loader = trainer.load_train_data()

    # print(len(test_loader))
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    print(images.shape)
    print(labels)