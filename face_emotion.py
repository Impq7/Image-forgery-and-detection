import cv2
import matplotlib.pyplot as plt
from deepface import DeepFace
import dlib

i = 1
detector = dlib.get_frontal_face_detector()
font = cv2.FONT_HERSHEY_SIMPLEX

def detect1(color_img):
    try:
        # 关键修复：加 enforce_detection=False 防止没人脸报错
        prediction = DeepFace.analyze(color_img, enforce_detection=False)
        
        # 情感
        cv2.putText(color_img, "emotion:"+prediction[0]['dominant_emotion'], (25, 50), font, 0.7,(225, 255, 255), 2, cv2.LINE_4)
        # 年龄
        cv2.putText(color_img, "age:"+str(prediction[0]['age']), (25, 100), font, 0.7,(255, 255, 255), 2, cv2.LINE_4)
        # 种族
        cv2.putText(color_img, "race:"+prediction[0]['dominant_race'], (25, 150), font,0.7,(255, 255, 255), 2, cv2.LINE_4)
        # 性别
        cv2.putText(color_img, "gender:"+prediction[0]['gender'], (25, 200), font, 0.7,(255, 255, 255), 2, cv2.LINE_4)
    except:
        cv2.putText(color_img, "Analyzing...", (25, 50), font, 0.7, (0,255,0), 2)

    # 画人脸框
    gray = cv2.cvtColor(src=color_img, code=cv2.COLOR_BGR2GRAY)
    rects = detector(gray)
    for index, face in enumerate(rects):
        left = face.left()
        top = face.top()
        right = face.right()
        bottom = face.bottom()
        cv2.rectangle(color_img, (left, top), (right, bottom), (255,182,193), 3)
    return color_img

def img_detect(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = detect1(img)
    plt.imshow(img)
    plt.show()

def video_detect(window_name, camera_idx):
    cv2.namedWindow(window_name)
    global i
    cap = cv2.VideoCapture(camera_idx)
    cap.set(3, 480)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # 直接处理，不再重复判断人脸，避免卡死
        frame = detect1(frame)

        cv2.imshow(window_name, frame)
        k = cv2.waitKey(10)

        if k == ord('s'):
            cv2.imwrite("saved/task2_real_time" + str(i) + '.jpg', frame)
            i += 1
            print("Saved!")

        if k == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # img_detect("test_img/emo4.jpg")
    video_detect("camera", 0)