import cv2
# ORB Feature Matching Code
img1 = cv2.imread("savedImage.jpg")
img2 = cv2.imread("rotatedimage.jpg")
if img1 is None or img2 is None:
    print("they are not here") 
else:
    print("they are here")

orb = cv2.ORB_create(500)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)
matches = sorted(matches, key=lambda x: x.distance)
result = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None, flags=2)
cv2.imshow('ORB Matches', result)
cv2.waitKey(0)
cv2.destroyAllWindows()



# SIFT Feature Matching Cod

sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)
bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
 if m.distance < 0.75 * n.distance:
    good.append(m)

result = cv2.drawMatches(img1, kp1, img2, kp2,
good, None, flags=2)
cv2.imshow('SIFT Matches', result)
cv2.waitKey(0)
cv2.destroyAllWindows()
