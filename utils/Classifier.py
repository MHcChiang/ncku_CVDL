import os
import numpy as np
from PIL import Image, ImageQt
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torchvision.transforms import v2
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torchsummary import summary


class Q5VGG:
    def __init__(self, net_path):
        self.imgs = []
        self.class_name = ['airplane', 'automobile', 'bird','cat', 'deer',
                           'dog', 'frog','horse', 'ship', 'truck']

        # Training Set
        self.net = torchvision.models.vgg19_bn(num_classes=10)
        self.net.load_state_dict(torch.load(net_path, map_location=torch.device('cpu')))

    def augmented_img(self, path):
        imgs, label = self.load_imgs(path)

        # do augmented
        transforms = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(30),
        ])
        aug_imgs = []
        for i in range(len(imgs)):
            out = transforms(imgs[i])
            aug_imgs.append(np.array(out))

        # plot
        fig, ax = plt.subplots(3, 3)
        for j in range(3):
            for i in range(3):
                ax[j, i].imshow(aug_imgs[3 * j + i])
                ax[j, i].set_title(label[3 * j + i])
        plt.show()

    def load_imgs(self, path):
        imgs_name = os.listdir(path)
        imgs = []
        label = []
        for img_name in imgs_name:
            img_path = path + '/' + img_name
            img = self.load_img(img_path)
            imgs.append(img)
            label.append(img_name[:-4])
        return imgs, label

    def load_img(self, path):
        return Image.open(path)

    def show_struct(self):
        summary(self.net, (3, 224, 224))

    def show_history(self, path='./utils/model'):
        event_file = path
        event_acc = EventAccumulator(event_file)
        event_acc.Reload()

        keys = event_acc.scalars.Keys()
        data = {}

        for key in keys:
            key_data = event_acc.scalars.Items(key)
            # print([(i.step, i.value) for i in key_data])
            data[key] = [i.value for i in key_data]

        print(data['ValidationAccuracy'])
        fig, ax = plt.subplots(2)

        ax[0].plot(data['TrainingLoss'], label='Training')
        ax[0].plot(data['ValidationLoss'], label='Validation')
        ax[1].set_ylabel("loss")
        ax[0].set_title('Loss')
        ax[0].legend()

        ax[1].plot(data['TrainingAccuracy'])
        ax[1].plot(data['ValidationAccuracy'])
        ax[1].set_title('Accuracy')
        ax[1].set_xlabel("epoch")
        ax[1].set_ylabel("accuracy(%)")

        plt.tight_layout()
        plt.show()

    def Inference(self, input):
        self.net.eval()
        transform = v2.Compose([
            v2.ToTensor(),
            v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        input = transform(input).unsqueeze(0)
        output = self.net(input)
        _, pred_class = output.max(1)
        prob = nn.functional.softmax(output[0], dim=0).detach().numpy()
        plt.figure(figsize=(8, 8))
        plt.bar(self.class_name, prob)
        plt.xlabel('Class')
        plt.ylabel('Probability')
        plt.title('probability of each class')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return self.class_name[pred_class], plt


if __name__ == '__main__':
    file_path = "../Dataset_CvDl_Hw1/Q5_Image/Q5_1"
    # print(os.listdir(file_path))
    # model = torchvision.models.vgg19_bn()
    a = Q5VGG('./model/epoch_91.pth')
    a.augmented_img(file_path)
    # a.show_struct()
    a.show_history()

    # test_img_path = "../Dataset_CvDl_Hw1/Q5_Image/Q5_4/cat.png"
    # input_img = a.load_img(test_img_path)
    # pred, plt = a.Inference(input_img)
    # print(pred)
    # plt.show()




