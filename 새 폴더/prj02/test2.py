import cv2
import numpy as np

img =cv2.imread('./images/24.jpg')
img =cv2.resize(img,(500,500))

#김치위치
center=(350,270)
radius=(55)
radius1=(50)
radius2=(45)

cv2.circle(img,center,radius,(0,0,255),5)
cv2.circle(img,center,radius1,(0,255,255),5)
cv2.circle(img,center,radius2,(255,0,0),5)

crop = img[0:70,370:480]

cv2.imshow('crop', crop)

cv2.imshow('result',img)
cv2.waitKey(0)
cv2.destroyAllWindows()