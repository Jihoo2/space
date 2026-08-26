import cv2
import numpy as np
from numpy.matrixlib.defmatrix import matrix

x = cv2.imread("./images/abc.png")

# pixel = [100,100,100]
# row=[]
# for i in range(100):
#     row.append(pixel)

matrix = np.full((300, 300, 3), (0, 255, 0), dtype=np.uint8)
# matrix[100:200,100:200]=(0,0,0)
# cv2.circle(matrix,(150,150),50,(100,255,100),-1)
# cv2.rectangle(matrix, (100, 100), (200, 200),(100, 50, 0), -1)
cv2.rectangle(matrix, (100,200),(200,300),(0,0,0),-1)

cv2.imwrite("./images/result.png", matrix)

cv2.imshow("읽어온이미지", matrix)
cv2.waitKey(0)
cv2.destroyAllWindows()
