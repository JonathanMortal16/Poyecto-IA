import cv2
import numpy as np
import mediapipe as mp
import os
from datetime import datetime

# =====================================
# CONFIGURACIÓN INICIAL DEL PROYECTO
# =====================================

# Crear carpeta para guardar dibujos
os.makedirs("dibujos_guardados", exist_ok=True)

# Inicializar cámara
cap = cv2.VideoCapture(0)   # Cambia a 1 si usas cámara externa
cap.set(3, 640)             # Ancho
cap.set(4, 480)             # Alto

ret, frame = cap.read()
if not ret:
    print("No se pudo acceder a la cámara.")
    cap.release()
    exit()

height, width, _ = frame.shape

# Lienzo negro donde se guardan los trazos
canvas = np.zeros((height, width, 3), dtype=np.uint8)

# =====================================
# MEDIAPIPE HANDS (IA)
# =====================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =====================================
# VARIABLES DE ESTADO DEL DIBUJO
# =====================================

# Estado general
dibujar_manual = False        # Se activa con tecla 'd'
dibujando = False             # Resultado final (gesto OR tecla)
modo_borrador = False         # Si True, borra en lugar de pintar
color_actual = (0, 0, 255)    # Rojo (B, G, R)
grosor = 5                    # Grosor del pincel
punto_anterior = None         # Última posición del dedo

# Configuración del gesto
usar_gestos = True            # Siempre activo; podrías añadir una tecla para apagarlo
umbral_pinch = 0.04           # Distancia normalizada pulgar-índice para considerar "pinch"
pinch_activo = False          # True cuando pulgar e índice están juntos

print("CONTROLES:")
print("  d  -> Activar/Desactivar dibujo manual")
print("  Gestos -> Pulgar + índice juntos = dibujar")
print("  e  -> Activar/Desactivar borrador")
print("  + / - -> Aumentar / reducir grosor")
print("  1 / 2 / 3 -> Cambiar color (rojo, verde, azul)")
print("  c  -> Limpiar dibujo")
print("  s  -> Guardar imagen")
print("  q  -> Salir")


# =====================================
# BUCLE PRINCIPAL
# =====================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Espejo para que sea más intuitivo
    frame = cv2.flip(frame, 1)

    # Copia para combinar con el lienzo al final
    frame_bgr = frame.copy()

    # Pasar a RGB para MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    punto_actual = None
    pinch_activo = False

    # =====================================
    # DETECCIÓN DE MANO Y GESTO
    # =====================================
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Dibujar esqueletos de la mano (opcional, solo visual)
            mp_drawing.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Coordenadas normalizadas (0 a 1)
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]

            # Convertir a píxeles para el pincel
            x = int(index_tip.x * width)
            y = int(index_tip.y * height)
            punto_actual = (x, y)

            # Dibujar posición del dedo índice
            cv2.circle(frame_bgr, punto_actual, 7, (255, 255, 255), -1)

            # Calcular distancia normalizada entre pulgar e índice (gesto pinch)
            dx = index_tip.x - thumb_tip.x
            dy = index_tip.y - thumb_tip.y
            dist = (dx**2 + dy**2) ** 0.5

            if usar_gestos and dist < umbral_pinch:
                pinch_activo = True
                cv2.putText(frame_bgr, "GESTO: PINCH (dibujando)",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 2, cv2.LINE_AA)

    # =====================================
    # LÓGICA DE DIBUJO (GESTO + TECLA)
    # =====================================

    # Si el gesto está activo, se considera que estamos dibujando
    dibujando = dibujar_manual or pinch_activo

    if dibujando and punto_actual is not None:
        if punto_anterior is not None:
            # Seleccionar color y grosor según modo borrador
            if modo_borrador:
                color_trazo = (0, 0, 0)          # Borra con negro (color de fondo)
                grosor_trazo = grosor * 3        # Borrador más grueso
            else:
                color_trazo = color_actual
                grosor_trazo = grosor

            # Dibujar línea en el canvas
            cv2.line(canvas, punto_anterior, punto_actual,
                     color_trazo, grosor_trazo, cv2.LINE_AA)
        punto_anterior = punto_actual
    else:
        punto_anterior = None

    # =====================================
    # COMBINAR CÁMARA + DIBUJO
    # =====================================
    combinado = cv2.addWeighted(frame_bgr, 0.7, canvas, 0.9, 0)

    # =====================================
    # HUD / INFORMACIÓN EN PANTALLA
    # =====================================

    texto_modo = "DIBUJANDO" if dibujando else "MODO VISUALIZACION"
    color_texto = (0, 255, 0) if dibujando else (0, 0, 255)

    cv2.putText(combinado, texto_modo, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_texto, 2, cv2.LINE_AA)

    texto_borrador = "BORRADOR" if modo_borrador else "PINCEL"
    cv2.putText(combinado, f"{texto_borrador} | Grosor: {grosor}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        combinado,
        "Gestos: pinch = dibujar | d: toggle | e: borrador | +/- grosor | 1-3 color | c: clear | s: save | q: quit",
        (10, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
    )

    # Mostrar ventana
    cv2.imshow("Pincel de Aire con IA (Gestos + Borrador + Grosor)", combinado)

    # =====================================
    # TECLADO
    # =====================================
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('d'):
        # Activar / desactivar dibujo manual
        dibujar_manual = not dibujar_manual

    elif key == ord('e'):
        # Activar / desactivar borrador
        modo_borrador = not modo_borrador

    elif key == ord('+') or key == ord('='):
        # Aumentar grosor
        grosor = min(grosor + 1, 30)
        print("Grosor:", grosor)

    elif key == ord('-') or key == ord('_'):
        # Disminuir grosor
        grosor = max(grosor - 1, 1)
        print("Grosor:", grosor)

    elif key == ord('1'):
        color_actual = (0, 0, 255)    # Rojo
        modo_borrador = False
    elif key == ord('2'):
        color_actual = (0, 255, 0)    # Verde
        modo_borrador = False
    elif key == ord('3'):
        color_actual = (255, 0, 0)    # Azul
        modo_borrador = False

    elif key == ord('c'):
        # Limpiar canvas
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

    elif key == ord('s'):
        # Guardar imagen combinada (cámara + dibujo)
        nombre = datetime.now().strftime("dibujos_guardados/dibujo_%Y%m%d_%H%M%S.png")
        cv2.imwrite(nombre, combinado)
        print(f"Dibujo guardado como: {nombre}")

# =====================================
# LIBERAR RECURSOS
# =====================================
cap.release()
hands.close()
cv2.destroyAllWindows()
