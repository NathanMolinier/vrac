from vrac.data_management.image import Image
import cv2
import numpy as np

def main():
    img_path = '/Users/nathan/Desktop/sub-005_acq-highresSag_T2w.nii.gz'

    img = Image(img_path).change_orientation('RSP')
    ma = np.percentile(img.data, 95)
    mi = np.percentile(img.data, 5)

    inv_img = ma - img.data
    shape = inv_img.shape

    cv2.imwrite('test.png', inv_img[shape[0]//2, :, :].astype(np.uint8))

if __name__ == "__main__":
    main()