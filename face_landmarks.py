import cv2
import dlib
import numpy as np

# 初始化 dlib 的人脸检测器和 landmarks 预测器
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# 打开摄像头（0通常是内置摄像头）
cap = cv2.VideoCapture(0)

print("按 'q' 键退出程序")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 可选：缩小图像加速处理
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

    # 检测人脸
    faces = detector(gray)

    for face in faces:
        # 获取原始尺寸的坐标（因为我们缩小了图像）
        x = face.left() * 2
        y = face.top() * 2
        w = face.width() * 2
        h = face.height() * 2

        # 画人脸矩形框
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 预测68个关键点（注意输入的是缩小后的gray图像）
        shape = predictor(gray, face)
        
        # 转换为numpy数组并放大坐标
        landmarks = np.array([[p.x * 2, p.y * 2] for p in shape.parts()])

        # 在图像上画关键点
        for (lx, ly) in landmarks:
            cv2.circle(frame, (int(lx), int(ly)), 2, (0, 0, 255), -1)

    # 显示结果
    cv2.imshow("Real-time Face Landmarks", frame)

    # 按 q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()