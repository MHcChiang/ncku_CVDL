import cv2
import numpy as np

class ChessBoardCalibration:

    def __init__(self, imgs):
        self.imgs = imgs
        self.n_row = 11
        self.n_col = 8
        self.size = self.imgs[0].shape
        self.criteria = cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001

        self.disp_size = (int(self.imgs[0].shape[1] / 4), int(self.imgs[0].shape[0] / 4))

        on_board_lib_path = './Dataset_CvDl_Hw1/Q2_Image/Q2_lib/alphabet_lib_onboard.txt'
        ver_lib_path = './Dataset_CvDl_Hw1/Q2_Image/Q2_lib/alphabet_lib_vertical.txt'
        self.alphabet_lib_ob = cv2.FileStorage(on_board_lib_path, cv2.FILE_STORAGE_READ)
        self.alphabet_lib_ver = cv2.FileStorage(ver_lib_path, cv2.FILE_STORAGE_READ)
        self.LOC = np.array([[7, 5, 0], [4, 5, 0], [1, 5, 0], [7, 2, 0], [4, 2, 0], [1, 2, 0]])

    def find_corners(self):
        obj_points = []  # 3d point in real world space
        img_points = []  # 2d points in image plane.

        for img in self.imgs:
            objps, corners_pt = self.find_corner_show(img, 'corners')
            obj_points.append(objps)
            img_points.append(corners_pt)
        cv2.destroyWindow("corners")
        ret, self.intrinsic, self.distortion, self.rvecs, self.tvecs = \
            cv2.calibrateCamera(obj_points, img_points, self.size, None, None)

    def find_corner_show(self, img, win_name):
        objp = np.zeros((self.n_row * self.n_col, 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.n_row, 0:self.n_col].T.reshape(-1, 2)

        ret, corners = cv2.findChessboardCorners(img, (self.n_row, self.n_col), None)
        if not ret:
            print("cannot find corner")
            return None
        else:
            # objpoints.append(objp)
            _img = img.copy()
            corners_pt = cv2.cornerSubPix(_img, corners, winSize=(5, 5),
                                          zeroZone=(-1, -1), criteria=self.criteria)
            corner_img = cv2.drawChessboardCorners(_img, (self.n_row, self.n_col), corners_pt, ret)
            self.disp_window(win_name)
            cv2.imshow(win_name, corner_img)
            cv2.waitKey(100)
            return objp, corners_pt

    def undist_img(self, img_n):
        un_dist = cv2.undistort(self.imgs[img_n], self.intrinsic, self.distortion, None)
        # prepare for show
        show = np.hstack((self.imgs[img_n], un_dist))
        # cv2.putText(show, "Original", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255))
        # cv2.putText(show, "Undistort", (700, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0))
        cv2.namedWindow('result', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('result', self.disp_size[0]*2, self.disp_size[1])
        cv2.imshow('result', show)
        cv2.waitKey()

    def draw_word(self, img_n, word, draw_ver):
        img_plot = cv2.cvtColor(self.imgs[img_n], cv2.COLOR_GRAY2RGB)
        word = word.upper()
        for i in range(len(word)):
            img_plot = self.draw_alphabet(img_plot,img_n, word[i], i, draw_ver)
        self.disp_window('AR')
        cv2.imshow('AR', img_plot)
        cv2.waitKey(500)

    def draw_alphabet(self, img, img_n, alphabet, loc_n, draw_ver):
        alphabet_info = self.get_alphabet_info(alphabet, draw_ver)
        offset = np.array([(self.LOC[loc_n]) for _ in range(len(alphabet_info))])
        org = alphabet_info[:, 0] + offset
        des = alphabet_info[:, 1] + offset
        org = np.float32(org.reshape(-1, 3))
        des = np.float32(des.reshape(-1, 3))
        org_pix, jac = cv2.projectPoints(org, self.rvecs[img_n], self.tvecs[img_n], self.intrinsic, self.distortion)
        des_pix, jac = cv2.projectPoints(des, self.rvecs[img_n], self.tvecs[img_n], self.intrinsic, self.distortion)
        img = self.draw(img, org_pix, des_pix)
        return img

    def get_alphabet_info(self, alphabet, draw_ver=0):
        if not draw_ver:
            return self.alphabet_lib_ob.getNode(alphabet).mat()
        else:
            return self.alphabet_lib_ver.getNode(alphabet).mat()

    def draw(self, img, org, des):
        org = org.reshape(-1, 2).astype(int)
        des = des.reshape(-1, 2).astype(int)
        for i in range(org.shape[0]):
            img = cv2.line(img, org[i], des[i], (0, 0, 255), 15)
        return img

    def disp_window(self, win_name):
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, self.disp_size[0], self.disp_size[1])



if __name__ == '__main__':
    path = '../Dataset_CvDl_Hw1/Q1_Image/'
    imgs = []
    for i in range(15):
        img_path = path + "%d.bmp" % (i + 1)
        img = cv2.imread(img_path, 0)
        # img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
        imgs.append(img)

    cb = ChessBoardCalibration(imgs)
    cb.find_corners()
    cb.undist_img(0)
    cb.draw_word(0, 'DAnNY', 1)