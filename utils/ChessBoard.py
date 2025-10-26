import cv2
import numpy as np


criteria = cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001
on_board_lib_path = '../Dataset_CvDl_Hw1/Q2_Image/Q2_lib/alphabet_lib_onboard.txt'
on_board_lib_path = './Dataset_CvDl_Hw1/Q2_Image/Q2_lib/alphabet_lib_onboard.txt'
ver_lib_path = './Dataset_CvDl_Hw1/Q2_Image/Q2_lib/alphabet_lib_vertical.txt'
alphabet_lib_ob = cv2.FileStorage(on_board_lib_path, cv2.FILE_STORAGE_READ)
alphabet_lib_ver = cv2.FileStorage(ver_lib_path, cv2.FILE_STORAGE_READ)
LOC = np.array([[7, 5, 0], [4, 5, 0], [1, 5, 0], [7, 2, 0], [4, 2, 0], [1, 2, 0]])


def find_corner_show(img):
    n_row = 11
    n_col = 8
    objp = np.zeros((n_row * n_col, 3), np.float32)
    objp[:, :2] = np.mgrid[0:n_row, 0:n_col].T.reshape(-1, 2)

    ret, corners = cv2.findChessboardCorners(img, (n_row, n_col), None)
    if not ret:
        print("cannot find corner")
        return None
    else:
        # objpoints.append(objp)
        _img = img.copy()
        corners_pt = cv2.cornerSubPix(_img, corners, winSize=(5, 5),
                                    zeroZone=(-1, -1), criteria=criteria)
        corner_img = cv2.drawChessboardCorners(_img, (n_row, n_col), corners_pt, ret)
        cv2.imshow("Find_Corners", corner_img)
        cv2.waitKey(10)
        return objp, corners_pt


def draw_word(img, word, draw_ver, rvecs, tvecs, intrinsic, distortion):
    img_plot = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for i in range(len(word)):
        img_plot = draw_alphabet(img_plot, word[i], i, draw_ver,
                                 rvecs, tvecs, intrinsic, distortion)
    cv2.imshow('AR', img_plot)
    cv2.waitKey(1000)


def draw_alphabet(img, alphabet, loc_n, draw_ver, rvecs, tvecs, intrinsic, distortion):
    alphabet_info = get_alphabet_info(alphabet, draw_ver)
    offset = np.array([(LOC[loc_n]) for _ in range(len(alphabet_info))])
    org = alphabet_info[:, 0] + offset
    des = alphabet_info[:, 1] + offset
    org = np.float32(org.reshape(-1, 3))
    des = np.float32(des.reshape(-1, 3))
    org_pix, jac = cv2.projectPoints(org, rvecs, tvecs, intrinsic, distortion)
    des_pix, jac = cv2.projectPoints(des, rvecs, tvecs, intrinsic, distortion)
    img = draw(img, org_pix, des_pix)
    return img


def draw(img, org, des):
    org = org.reshape(-1,2).astype(int)
    des = des.reshape(-1,2).astype(int)
    for i in range(org.shape[0]):
        img = cv2.line(img, org[i], des[i], (0, 0, 255), 3)
    return img


def get_alphabet_info(alphabet, draw_ver=0):
    if not draw_ver:
        return alphabet_lib_ob.getNode(alphabet).mat()
    else:
        return alphabet_lib_ver.getNode(alphabet).mat()


if __name__ == '__main__':
    path = '../Dataset_CvDl_Hw1/Q1_Image/'
    imgs = []
    for i in range(15):
        img_path = path + "%d.bmp" %(i+1)
        img = cv2.imread(img_path,0)
        img = cv2.resize(img, (640,640), interpolation=cv2.INTER_AREA)
        imgs.append(img)
    print(len(imgs))
    # Test 1
    obj_points = []
    img_points = []
    origins_pix = []
    for i in range(15):
        objps, corners_pt = find_corner_show(imgs[i])
        obj_points.append(objps)
        img_points.append(corners_pt)
        origins_pix.append(corners_pt[0])

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, imgs[0].shape, None, None)

    # 2.1
    img_plot = cv2.cvtColor(imgs[0], cv2.COLOR_GRAY2RGB)
    word = 'DANNY'
    for i in range(len(word)):
        img_plot = draw_alphabet(img_plot, word[i], i, rvecs[0], tvecs[0], mtx, dist)
    cv2.imshow('plot', img_plot)
    cv2.waitKey()








