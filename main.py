import sys
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap
import os
import cv2
import numpy as np

from utils.Calibration import ChessBoardCalibration
from utils.Stereo import StereoCam
from utils.Classifier import Q5VGG


class Demo(QWidget):

    def __init__(self):
        super().__init__()
        print("Initializing...")
        self.done_calibrate = False
        self.vgg = Q5VGG('./utils/model/epoch_91.pth')
        # ===========
        # GUI SETTING
        # ===========
        self.setWindowTitle('P46114361 CMH Demo')
        self.all_layout = QGridLayout()
        # load btn
        self.groupbox_0 = QGroupBox('Load Image', self)
        self.v0_layout = QVBoxLayout()
        self.btn_load_folder = QPushButton('Load Folder', self)
        self.btn_load_imgL = QPushButton('Load Image_L', self)
        self.btn_load_imgR = QPushButton('Load Image_R', self)

        # Q1
        self.groupbox_1 = QGroupBox('1. Calibration', self)
        self.v1_layout = QVBoxLayout()
        self.btn_find_corner = QPushButton('1.1 Find corner', self)
        self.btn_find_intrinsic = QPushButton('1.2 Find Intrinsic', self)
        self.groupbox_1_3 = QGroupBox('Load Image', self)
        self.p1_3_layout = QVBoxLayout()
        self.box_extrinsic_num = QComboBox()
        self.box_extrinsic_num.addItems([str(i) for i in range(15)])
        self.btn_find_extrinsic = QPushButton('1.3 Find Extrinsic', self)
        self.btn_find_distortion = QPushButton('1.4 Find Distortion', self)
        self.btn_show = QPushButton('1.5 Show Result', self)

        # Q2
        self.groupbox_2 = QGroupBox('2. Augmented Reality', self)
        self.v2_layout = QVBoxLayout()
        self.text_input_box = QLineEdit()
        self.btn_show_words_on_board = QPushButton('2.1 Show Words on Board', self)
        self.btn_show_words_ver = QPushButton('2.2Show Words Vertically', self)

        # Q3
        self.groupbox_3 = QGroupBox('3. Stereo disparity map', self)
        self.v3_layout = QVBoxLayout()
        self.btn_stereo_disparity_map = QPushButton('3.1 stereo disparity map', self)

        # Q4
        self.groupbox_4 = QGroupBox('SIFT', self)
        self.v4_layout = QVBoxLayout()
        self.btn_load_img1 = QPushButton('Load Image 1', self)
        self.btn_load_img2 = QPushButton('Load Image 2', self)
        self.btn_Keypoints = QPushButton('Keypoints', self)
        self.btn_Match_Keypoints = QPushButton('Matched Keypoints', self)

        # Q5
        self.groupbox_5 = QGroupBox('VGG19', self)
        self.v5_layout = QVBoxLayout()
        self.btn_load_img_Q5 = QPushButton('Load Image', self)
        self.btn_show_aug_img = QPushButton('1. Show Augmented Images', self)
        self.btn_show_mdl_struct = QPushButton('2. Show Model Structure', self)
        self.btn_show_acc_loss = QPushButton('3. Show Accuracy and loss', self)
        self.btn_inference = QPushButton('4. Inference', self)

        # Q5 disp
        self.groupbox_5d = QGroupBox(self)
        self.v5d_layout = QVBoxLayout()
        self.img_disp = QLabel(self)
        self.pred_disp = QLabel('Predicted: ', self)

        self.layout_init()
        self.func_assign()

    def func_assign(self):
        # function
        # 0
        self.btn_load_folder.clicked.connect(self.load_folder)
        self.btn_load_imgL.clicked.connect(self.load_img_L)
        self.btn_load_imgR.clicked.connect(self.load_img_R)
        # Q1
        self.btn_find_corner.clicked.connect(self.find_corners)
        self.btn_find_intrinsic.clicked.connect(self.btn_intrinsic)
        self.btn_find_extrinsic.clicked.connect(self.btn_extrinsic)
        self.btn_find_distortion.clicked.connect(self.btn_dist)
        self.btn_show.clicked.connect(self.btn_show_result)
        # Q2
        self.btn_show_words_on_board.clicked.connect(self.q2_show_word_on_board)
        self.btn_show_words_ver.clicked.connect(self.q2_show_word_ver)
        # Q3
        self.btn_stereo_disparity_map.clicked.connect(self.q3_show_disparity_map)
        # Q4
        self.btn_load_img1.clicked.connect(self.load_img1)
        self.btn_load_img2.clicked.connect(self.load_img2)
        self.btn_Keypoints.clicked.connect(self.q4_key_points)
        self.btn_Match_Keypoints.clicked.connect(self.q4_match_keypoints)
        # Q5
        self.btn_load_img_Q5.clicked.connect(self.q5_load_img)
        self.btn_show_aug_img.clicked.connect(self.q5_show_aug)
        self.btn_show_mdl_struct.clicked.connect(self.q5_show_struct)
        self.btn_show_acc_loss.clicked.connect(self.q5_show_history)
        self.btn_inference.clicked.connect(self.q5_inference)

    def layout_init(self):
        # v0
        self.v0_layout.addWidget(self.btn_load_folder)
        self.v0_layout.addWidget(self.btn_load_imgL)
        self.v0_layout.addWidget(self.btn_load_imgR)
        self.groupbox_0.setLayout(self.v0_layout)

        # Q1
        self.v1_layout.addWidget(self.btn_find_corner)
        self.v1_layout.addWidget(self.btn_find_intrinsic)

        self.p1_3_layout.addWidget(self.box_extrinsic_num)
        self.p1_3_layout.addWidget(self.btn_find_extrinsic)
        self.groupbox_1_3.setLayout(self.p1_3_layout)
        self.v1_layout.addWidget(self.groupbox_1_3)

        self.v1_layout.addWidget(self.btn_find_distortion)
        self.v1_layout.addWidget(self.btn_show)
        self.groupbox_1.setLayout(self.v1_layout)

        # Q2
        self.v2_layout.addWidget(self.text_input_box)
        self.v2_layout.addWidget(self.btn_show_words_on_board)
        self.v2_layout.addWidget(self.btn_show_words_ver)
        self.groupbox_2.setLayout(self.v2_layout)

        # Q3
        self.v3_layout.addWidget(self.btn_stereo_disparity_map)
        self.groupbox_3.setLayout(self.v3_layout)

        # Q4
        self.v4_layout.addWidget(self.btn_load_img1)
        self.v4_layout.addWidget(self.btn_load_img2)
        self.v4_layout.addWidget(self.btn_Keypoints)
        self.v4_layout.addWidget(self.btn_Match_Keypoints)
        self.groupbox_4.setLayout(self.v4_layout)

        # Q5
        self.v5_layout.addWidget(self.btn_load_img_Q5)
        self.v5_layout.addWidget(self.btn_show_aug_img)
        self.v5_layout.addWidget(self.btn_show_mdl_struct)
        self.v5_layout.addWidget(self.btn_show_acc_loss)
        self.v5_layout.addWidget(self.btn_inference)
        self.groupbox_5.setLayout(self.v5_layout)

        # Q5 display
        self.v5d_layout.addWidget(self.img_disp)
        self.v5d_layout.addWidget(self.pred_disp)
        self.groupbox_5d.setLayout(self.v5d_layout)

        # all
        self.all_layout.addWidget(self.groupbox_0, 0, 0)
        self.all_layout.addWidget(self.groupbox_1, 0, 1)
        self.all_layout.addWidget(self.groupbox_2, 0, 2)
        self.all_layout.addWidget(self.groupbox_3, 0, 3)
        self.all_layout.addWidget(self.groupbox_4, 1, 0)
        self.all_layout.addWidget(self.groupbox_5, 1, 1)
        # self.all_layout.addWidget(self.img_disp_layout, 2,1)
        self.all_layout.addWidget(self.groupbox_5d, 1, 2)
        self.setLayout(self.all_layout)

    def load_folder(self):
        # filePath, filterType = QFileDialog.getOpenFileNames(filter='BMP (*.bmp)')
        imgs = []
        filePath = QFileDialog.getExistingDirectory()
        print(f"loading images from {filePath}...")
        img_list = os.listdir(filePath)
        for img_name in img_list:
            img_path = filePath + '/' + img_name
            imgs.append(cv2.imread(img_path,0))
        print("Success, all the images are loaded.")
        self.calibration = ChessBoardCalibration(imgs)

    def load_img_L(self):
        self.img_L = cv2.imread('./Dataset_CvDl_Hw1/Q3_Image/imL.png')
        print("load imL.png success")

    def load_img_R(self):
        self.img_R = cv2.imread('./Dataset_CvDl_Hw1/Q3_Image/imR.png')
        print("load imR.png success")

    def load_img1(self):
        self.img1 = cv2.imread('./Dataset_CvDl_Hw1/Q4_Image/Left.jpg')
        print("load Left.jpg success")

    def load_img2(self):
        self.img2 = cv2.imread('./Dataset_CvDl_Hw1/Q4_Image/Right.jpg')
        print("load Right.jpg success")

    def find_corners(self):
        try:
            self.calibration.find_corners()
            self.done_calibrate = True
        except:
            print("Please load a chess board images first.(Use botton \"load folder\")")

    def btn_intrinsic(self):
        print(f"Intrinsic:\n{self.calibration.intrinsic}") if self.done_calibrate else print("You need to find corner first")

    def btn_extrinsic(self):
        if self.done_calibrate:
            i = self.box_extrinsic_num.currentIndex()
            print(f"Extrinsic matrix of image {i}:\n "
                  f"{np.hstack((cv2.Rodrigues(self.calibration.rvecs[i])[0], self.calibration.tvecs[i]))}")
        else:
            print("You need to find corner first")

    def btn_dist(self):
        print(f"Distortion coef:{self.calibration.distortion}") if self.done_calibrate else print("You need to find corner first")

    def btn_show_result(self):
        i = self.box_extrinsic_num.currentIndex()
        self.calibration.undist_img(i)
        cv2.destroyAllWindows()

    def q2_show_word_on_board(self):
        if self.done_calibrate:
            word = self.text_input_box.text()
            index = np.random.randint(0, len(self.calibration.imgs), 5)
            for j in index:
                self.calibration.draw_word(j, word, 0)
                cv2.destroyWindow('AR')
        else:
            print("You need to find corner first")

    def q2_show_word_ver(self):
        if self.done_calibrate:
            word = self.text_input_box.text()
            index = np.random.randint(0, len(self.calibration.imgs), 5)
            for j in index:
                self.calibration.draw_word(j, word, 1)
                cv2.destroyWindow('AR')
        else:
            print("You need to find corner first")

    def q3_show_disparity_map(self):
        try:
            self.Q3 = StereoCam(self.img_L, self.img_R)
        except:
            print("Have not load image yet, load images as default")
            self.load_img_L()
            self.load_img_R()
            self.Q3 = StereoCam(self.img_L, self.img_R)
        self.Q3.run_dis()

    def q4_key_points(self):
        try:
            self.Q4 = StereoCam(self.img1, self.img2)
        except:
            print("Have not load image yet, load images as default")
            self.load_img1()
            self.load_img2()
            self.Q4 = StereoCam(self.img1, self.img2)
        self.Q4.key_points(disp=True)

    def q4_match_keypoints(self):
        try:
            self.Q4 = StereoCam(self.img1, self.img2)
        except:
            print("Have not load image yet, load images as default")
            self.load_img1()
            self.load_img2()
            self.Q4 = StereoCam(self.img1, self.img2)
        self.Q4.match()

    def q5_load_img(self):
        filePath = QFileDialog.getOpenFileName()[0]
        pix_map = QPixmap(filePath)
        self.img_disp.setPixmap(pix_map.scaled(128, 128))
        self.q5_img = self.vgg.load_img(filePath)
        self.pred_disp.setText('Predict:')

    def q5_show_aug(self):
        self.vgg.augmented_img("./Dataset_CvDl_Hw1/Q5_Image/Q5_1")

    def q5_show_struct(self):
        self.vgg.show_struct()

    def q5_show_history(self):
        self.vgg.show_history('./utils/model')

    def q5_inference(self):
        try:
            pred, plt = self.vgg.Inference(self.q5_img)
            self.pred_disp.setText(f"Predict: {pred}")
            plt.show()
        except:
            print("please load a image first")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    r = Demo()
    r.show()
    sys.exit(app.exec_())
