# import cv2
# from keras.models import model_from_json
# import numpy as np
# # from keras_preprocessing.image import load_img
# json_file = open("./emotiondetection.json", "r")
# model_json = json_file.read()
# json_file.close()
# model = model_from_json(model_json)

# model.load_weights("emotiondetection.h5")
# haar_file=cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# face_cascade=cv2.CascadeClassifier(haar_file)

# def extract_features(image):
#     feature = np.array(image)
#     feature = feature.reshape(1,48,48,1)
#     return feature/255.0

# webcam=cv2.VideoCapture(0)
# labels = {0 : 'angry', 1 : 'disgust', 2 : 'fear', 3 : 'happy', 4 : 'neutral', 5 : 'sad', 6 : 'surprise'}
# while True:
#     i,im=webcam.read()
#     gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
#     faces=face_cascade.detectMultiScale(im,1.3,5)
#     try: 
#         for (p,q,r,s) in faces:
#             image = gray[q:q+s,p:p+r]
#             cv2.rectangle(im,(p,q),(p+r,q+s),(255,0,0),2)
#             image = cv2.resize(image,(48,48))
#             img = extract_features(image)
#             pred = model.predict(img)
#             prediction_label = labels[pred.argmax()]
#             # print("Predicted Output:", prediction_label)
#             # cv2.putText(im,prediction_label)
#             cv2.putText(im, '% s' %(prediction_label), (p-10, q-10),cv2.FONT_HERSHEY_COMPLEX_SMALL,2, (0,0,255))
#         cv2.imshow("Output",im)
#         cv2.waitKey(27)
#     except cv2.error:
#         pass



# import cv2
# from keras.models import model_from_json
# import numpy as np

# # Load the model
# json_file = open("./emotiondetection.json", "r")
# model_json = json_file.read()
# json_file.close()
# model = model_from_json(model_json)
# model.load_weights("emotiondetection.h5")

# # Load Haar Cascade
# haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# face_cascade = cv2.CascadeClassifier(haar_file)

# # Extract features
# def extract_features(image):
#     feature = np.array(image)
#     feature = feature.reshape(1, 48, 48, 1)
#     return feature / 255.0

# # Emotion labels
# labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

# # Initialize webcam
# webcam = cv2.VideoCapture(0)

# while True:
#     i, im = webcam.read()
#     gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
#     faces = face_cascade.detectMultiScale(im, 1.3, 5)

#     # Draw a "Quit" button
#     cv2.rectangle(im, (10, 10), (100, 50), (0, 0, 255), -1)
#     cv2.putText(im, 'Quit', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

#     try:
#         for (p, q, r, s) in faces:
#             image = gray[q:q+s, p:p+r]
#             cv2.rectangle(im, (p, q), (p+r, q+s), (255, 0, 0), 2)
#             image = cv2.resize(image, (48, 48))
#             img = extract_features(image)
#             pred = model.predict(img)
#             prediction_label = labels[pred.argmax()]
#             cv2.putText(im, '% s' % prediction_label, (p-10, q-10), cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 255))

#     except cv2.error:
#         pass

#     # Display the output
#     cv2.imshow("Output", im)

#     # Check if mouse is clicked on the "Quit" button
#     def mouse_click(event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN:
#             if 10 <= x <= 100 and 10 <= y <= 50:
#                 webcam.release()
#                 cv2.destroyAllWindows()
#                 exit()

#     cv2.setMouseCallback("Output", mouse_click)

#     # Exit loop when 'q' key is pressed
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Release resources
# webcam.release()
# cv2.destroyAllWindows()



from flask import Flask, jsonify, render_template, Response, send_file
import cv2
from keras.models import model_from_json
import numpy as np
import os

app = Flask(__name__)

# Load the model
json_path = "./emotiondetection.json"
weights_path = "./emotiondetection.h5"
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Load model architecture
with open(json_path, "r") as json_file:
    model_json = json_file.read()
model = model_from_json(model_json)
model.load_weights(weights_path)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(haar_file)

# Labels for emotions
labels = {0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy', 4: 'Neutral', 5: 'Sad', 6: 'Surprise'}

# Initialize global variables
frame_with_prediction = None

# Preprocess image
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

def detect_emotions(frame):
    global frame_with_prediction
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (p, q, r, s) in faces:
        image = gray[q:q + s, p:p + r]
        image = cv2.resize(image, (48, 48))
        img = extract_features(image)
        pred = model.predict(img)
        prediction_label = labels[int(pred.argmax())]

        # Draw rectangle and label on the frame
        cv2.rectangle(frame, (p, q), (p + r, q + s), (255, 0, 0), 2)
        cv2.putText(frame, prediction_label, (p, q - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    frame_with_prediction = frame  # Save the processed frame

    return frame

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate_frames():
        camera = cv2.VideoCapture(0)
        while True:
            success, frame = camera.read()
            if not success:
                break
            else:
                processed_frame = detect_emotions(frame)
                _, buffer = cv2.imencode('.jpg', processed_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        camera.release()

    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/download_image')
def download_image():
    global frame_with_prediction
    if frame_with_prediction is None:
        return jsonify({"error": "No image available to download"}), 400

    # Save the processed frame
    save_path = "static/downloaded_image.jpg"
    cv2.imwrite(save_path, frame_with_prediction)

    return send_file(save_path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True,port=3010)

