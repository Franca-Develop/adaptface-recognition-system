import pickle
import cv2
import face_recognition
import numpy as np

try:
    with open("banco.pkl", "rb") as f:
        dados = pickle.load(f)
        encodings_cadastrados = dados["encodings"]
        print("✅ Banco de dados numérico carregado com sucesso!")
except FileNotFoundError:
    print("❌ Erro: Execute primeiro o '01_gerar_banco.py' para criar o banco.pkl!")
    exit()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_contador = 0
INTERVALO_IA = 4
LIMITE = 0.55

rostos_locais = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_contador += 1

    if frame_contador % INTERVALO_IA == 0:
        pequeno = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_pequeno = cv2.cvtColor(pequeno, cv2.COLOR_BGR2RGB)

        rostos_locais = face_recognition.face_locations(rgb_pequeno)
        encodings_webcam = face_recognition.face_encodings(rgb_pequeno, rostos_locais)

        nomes_frame = []
        for enc in encodings_webcam:
            distancias = face_recognition.face_distance(encodings_cadastrados, enc)

            if len(distancias) > 0:
                melhor_indice = np.argmin(distancias)
                if distancias[melhor_indice] <= LIMITE:
                    nome = "RECONHECIDO"
                else:
                    nome = "DESCONHECIDO"
            else:
                nome = "DESCONHECIDO"

            nomes_frame.append(nome)

    for (top, right, bottom, left), nome in zip(rostos_locais, nomes_frame):
        top *= 4; right *= 4; bottom *= 4; left *= 4
        cor = (0, 255, 0) if nome != "DESCONHECIDO" else (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), cor, 2)
        cv2.putText(frame, nome, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

    cv2.imshow("Módulo 1 - Camera Fluida", frame)

    if cv2.waitKey(1) & 0xff == ord('q'):
        break

cap.release()
cap.destroyAllWindows()