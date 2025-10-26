import cv2
import numpy as np


class StereoCam:
    """ This class are used to solve q3 q4 """
    def __init__(self, imgL, imgR):
        # set image
        self.imgL, self.imgR = imgL, imgR
        self.gray_imgL = cv2.cvtColor(imgL, cv2.COLOR_RGB2GRAY)
        self.gray_imgR = cv2.cvtColor(imgR, cv2.COLOR_RGB2GRAY)

        # set display
        self.disp_size = (int(self.gray_imgL.shape[1] / 4), int(self.gray_imgL.shape[0] / 4))
        self.disparity = None

    def show_disparity(self):
        # cal disparity
        self.stereo = cv2.StereoBM_create(numDisparities=256, blockSize=25)
        disparity = self.stereo.compute(self.gray_imgL, self.gray_imgR)
        self.disparity = cv2.normalize(disparity, disparity, alpha=0, beta=255,
                                       norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # disp
        cv2.namedWindow('disparity', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('disparity', self.disp_size[0], self.disp_size[1])
        cv2.imshow('disparity', self.disparity)

    def run_dis(self):
        if self.disparity is None:
            self.show_disparity()
        self.show_org_imgL()
        self.show_org_imgR()
        print("Start Checking, use left click to check disparity and corresponding point.\n"
              "(You can press any key to leave)")
        # set mouse event
        cv2.setMouseCallback('imgL', self.map)
        cv2.waitKey()
        cv2.destroyAllWindows()

    def map(self, event, x, y, flags, userdata):
        if event == 1:
            if self.disparity[y, x] == 0:
                print("Failure Case")
            else:
                print(f"at pix: {(x,y)}, dis={self.disparity[y,x]}")
                x_cor = int(x - self.disparity[y, x])
                r_cor = self.imgR.copy()
                r_cor = cv2.circle(r_cor, (x_cor, y), 15, (0, 255, 0), -1)
                cv2.imshow("imgR", r_cor)

    def key_points(self, img=None, disp=False):
        if img is None:
            img = self.gray_imgL
        # Initiate SIFT detector
        sift = cv2.SIFT_create()

        # find the keypoints and descriptors with SIFT
        kp, des = sift.detectAndCompute(img, None)

        # disp
        if disp:
            kp_img = cv2.drawKeypoints(img, kp, None, color=(0, 255, 0))
            self.show_org_imgL()
            cv2.namedWindow('keypoints', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('keypoints', self.disp_size[0], self.disp_size[1])
            cv2.imshow('keypoints', kp_img)
            cv2.waitKey()
            cv2.destroyAllWindows()
            return None
        return kp, des

    def match(self):
        print("Looking for match, pleas wait...")
        kp1, des1 = self.key_points(self.gray_imgL)
        kp2, des2 = self.key_points(self.gray_imgR)

        # matcher
        matcher = cv2.BFMatcher_create()
        matches = matcher.knnMatch(des1, des2, k=2)
        # Apply ratio test
        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append([m])
        # cv.drawMatchesKnn expects list of lists as matches.
        result_img = cv2.drawMatchesKnn(self.gray_imgL, kp1, self.gray_imgR, kp2, good, None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        cv2.namedWindow('match', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('match', 960, 540)
        cv2.imshow('match', result_img)
        cv2.waitKey()
        cv2.destroyAllWindows()

    def show_org_imgL(self):
        cv2.namedWindow('imgL', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('imgL', self.disp_size[0], self.disp_size[1])
        cv2.imshow('imgL', self.imgL)

    def show_org_imgR(self):
        cv2.namedWindow('imgR', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('imgR', self.disp_size[0], self.disp_size[1])
        cv2.imshow('imgR', self.imgR)

    def show_pix(self, event, x, y, flags, userdata):
        if event == 1:
            print(f"at pix {(x, y)}")





if __name__ == '__main__':
    # q3
    img_L = cv2.imread('../Dataset_CvDl_Hw1/Q3_Image/imL.png')
    img_R = cv2.imread('../Dataset_CvDl_Hw1/Q3_Image/imR.png')
    stereo_map = StereoCam(img_L, img_R)
    # stereo_map.show_disparity()
    stereo_map.run_dis()

    # img1 = cv2.imread('../Dataset_CvDl_Hw1/Q4_Image/Left.jpg')
    # img2 = cv2.imread('../Dataset_CvDl_Hw1/Q4_Image/Right.jpg')
    # stereo_q4 = StereoCam(img1, img2)
    # stereo_q4.key_points(disp=True)
    # stereo_q4.match()
    # stereo_map.match()




