import cv2
from keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import cvlib
import tkinter as tk
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk
import threading

emotion_model = load_model('Emotion1.h5')
#gender_model = load_model('Gender1.h5')


#gerder_labels = ['Male', 'Female']
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

root = tk.Tk()
root.geometry('1050x620')
root.resizable(False, False)
root.title('Học viện hàng không Việt Nam')

icon = PhotoImage(file='1.png')
root.iconphoto(True, icon)

is_running = False


def use_camera():
    global is_running
    is_running = True
    start_button.config(state="disabled")
    stop_button.config(state="normal")
    exit_button.config(state="normal")

    worker_thread = threading.Thread(target=camera_worker)
    worker_thread.start()


def quit_program():
    answer = messagebox.askyesno("Quit", "Do you want to exit")
    if answer:
        root.destroy()


def cancel_feed():
    global is_running
    is_running = False
    start_button.config(state="normal")
    stop_button.config(state="disabled")


def camera_worker():
    capture = cv2.VideoCapture(0)

    while is_running:
        ret, frame = capture.read()
        if not ret:
            continue

        faces, confidences = cvlib.detect_face(frame)

        for face, confidence in zip(faces, confidences):

            (startX, startY) = face[0], face[1]
            (endX, endY) = face[2], face[3]

            # Giới hạn bounding box trong frame
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(frame.shape[1], endX), min(frame.shape[0], endY)

            face_crop = frame[startY:endY, startX:endX]

            # Bỏ qua nếu khuôn mặt quá nhỏ hoặc rỗng
            if face_crop.size == 0 or face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                continue

            # Resize và chuẩn hóa
            face_crop = cv2.resize(face_crop, (48, 48))
            face_crop = face_crop.astype("float") / 255.0
            face_crop = img_to_array(face_crop)
            face_crop = np.expand_dims(face_crop, axis=0)

            # Predict cảm xúc
            conf_model_emotion = emotion_model.predict(face_crop, verbose=0)[0]
            idx_model_emotion = np.argmax(conf_model_emotion)
            label_model_emotion = emotion_labels[idx_model_emotion]

            # Vẽ bounding box và nhãn
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)
            Y = startY - 10 if startY - 10 > 10 else startY + 10
            label_with_prob = f"{label_model_emotion} ({conf_model_emotion[idx_model_emotion] * 100:.1f}%)"
            cv2.putText(frame, label_with_prob, (startX, Y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            print(f"Cảm xúc dự đoán: {label_model_emotion}, Xác suất: {conf_model_emotion[idx_model_emotion]:.2f}")

        # Hiển thị ảnh trong tkinter
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = image.resize((640, 480), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=image)
        image_label.configure(image=imgtk)
        image_label.image = imgtk

    capture.release()
    cv2.destroyAllWindows()


main_frame = tk.Frame(root, bg='#faf79b')
main_frame.pack(side=tk.LEFT)
main_frame.pack_propagate(False)
main_frame.configure(width=1050, height=620)

label_title = tk.Label(main_frame, text='PREDICT EMOTTON BASED ON HUMAN FACES',
                       font=("Arial", 20),
                       fg="red",
                       bg='#faf79b')

label_title2 = tk.Label(main_frame, text='Trí tuệ nhân tạo trong xử lý ảnh và thị giác máy tính',
                        font=("Arial", 15),
                        fg="blue",
                        bg='#faf79b')

label_title3 = tk.Label(main_frame, text='NHÓM 10 ',
                        font=("Arial", 15),
                        fg="blue",
                        bg='#faf79b')

image_label = tk.Label(main_frame, bg='#D9EAF4')
image_label.place(x=180, y=110, width=750, height=450)

start_button = tk.Button(main_frame, text="START",
                         font=('Bold', 15),
                         fg='white',
                         bd=0,
                         bg='blue',
                         command=use_camera,
                         state='normal')
start_button.place(x=400, y=570, width=80, height=35)

stop_button = tk.Button(main_frame, text="STOP",
                        font=('white', 15),
                        fg='white',
                        bd=0,
                        bg='red',
                        command=cancel_feed,
                        state='disabled')
stop_button.place(x=500, y=570, width=80, height=35)

exit_button = tk.Button(main_frame, text="EXIT",
                        font=('Bold', 15),
                        fg='white',
                        bd=0,
                        bg='green',
                        command=quit_program,
                        state='normal')
exit_button.place(x=600, y=570, width=80, height=35)

label_title.pack()
label_title2.pack()
label_title3.pack()

root.mainloop()


