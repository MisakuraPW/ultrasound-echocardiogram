import cv2

video_path = r'../../../data/raw/EchoNet-Dynamic/EchoNet-Dynamic/Videos/0X1A0A263B22CCD966.avi'
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if ret:
        cv2.imshow('frame', frame)
        key = cv2.waitKey(25)
        if key == ord('q'):
            cap.release()
            break
    else:
        cap.release()
cv2.destroyAllWindows()
