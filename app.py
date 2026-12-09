import streamlit as st
import sqlite3, hashlib, cv2, os, urllib.request, av, base64
import numpy as np
import pandas as pd
from datetime import datetime
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

st.set_page_config(page_title="HandRehab Pro", page_icon="🖐️", layout="wide")

MODEL = "hand_landmarker.task"
MODEL_URL = base64.b64decode(
    "aHR0cHM6Ly9zdG9yYWdlLmdvb2dsZWFwaXMuY29tL21lZGlhcGlwZS1tb2RlbHMvaGFuZF9sYW5kbWFya2VyL2hhbmRfbGFuZG1hcmtlci9mbG9hdDE2LzEvaGFuZF9sYW5kbWFya2VyLnRhc2s="
).decode()

if not os.path.exists(MODEL) or os.path.getsize(MODEL) < 1000000:
    urllib.request.urlretrieve(MODEL_URL, MODEL)

conn = sqlite3.connect("rehab.db", check_same_thread=False)
c = conn.cursor()
c.execute("CREATE TABLE IF NOT EXISTS users (u TEXT PRIMARY KEY, p TEXT, name TEXT, admin INT)")
c.execute("CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY AUTOINCREMENT, u TEXT, dt TEXT, ex TEXT, ang REAL, reps INT)")
c.execute("INSERT OR IGNORE INTO users VALUES (?,?,?,?)", ("admin", hashlib.sha256(b"admin123").hexdigest(), "Администратор", 1))
c.execute("INSERT OR IGNORE INTO users VALUES (?,?,?,?)", ("client1", hashlib.sha256(b"password123").hexdigest(), "Покупатель 1", 0))
conn.commit()

CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

class Processor:
    def __init__(self):
        opt = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL), num_hands=1)
        self.det = vision.HandLandmarker.create_from_options(opt)
        self.reps = 0
        self.st = "open"

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if res.hand_landmarks:
            h, w, _ = img.shape
            pts = [(int(l.x*w), int(l.y*h)) for l in res.hand_landmarks[0]]
            for s, e in CONN:
                cv2.line(img, pts[s], pts[e], (0, 255, 150), 2)
            for p in pts:
                cv2.circle(img, p, 4, (255, 255, 255), -1)
            a, b, d = np.array(pts[5]), np.array(pts[6]), np.array(pts[8])
            ang = abs(np.degrees(np.arctan2(d[1]-b[1], d[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])))
            if ang > 180:
                ang = 360 - ang
            if ang < 90 and self.st == "open":
                self.st = "closed"
            if ang > 150 and self.st == "closed":
                self.st = "open"
                self.reps += 1
            cv2.rectangle(img, (10, 10), (310, 65), (25, 25, 25), -1)
            cv2.putText(img, f"Ugol: {int(ang)} | Povtory: {self.reps}", (20, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 150), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

if "u" not in st.session_state:
    st.session_state.u = None

if not st.session_state.u:
    c1, c2, c3 = st.columns([1, 1.5, 1])
    with c2:
        st.title("🖐️ HandRehab Pro")
        st.subheader("Вход в личный кабинет")
        st.info("Доступ открыт только по логину и паролю из комплекта тренажёра.")
        with st.form("f"):
            u = st.text_input("Логин")
            p = st.text_input("Пароль", type="password")
            if st.form_submit_button("Войти", use_container_width=True):
                row = c.execute("SELECT name, admin FROM users WHERE u=? AND p=?", (u, hashlib.sha256(p.encode()).hexdigest())).fetchone()
                if row:
                    st.session_state.u = u
                    st.session_state.name = row[0]
                    st.session_state.adm = row[1]
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль")
    st.stop()

st.sidebar.title(f"👤 {st.session_state.name}")
if st.sidebar.button("Выйти из системы", use_container_width=True):
    st.session_state.u = None
    st.rerun()

if st.session_state.adm:
    with st.expander("🔐 Админ-панель: выдача доступов покупателям", expanded=True):
        with st.form("add_u"):
            col_a, col_b, col_c = st.columns(3)
            nu = col_a.text_input("Новый логин")
            npw = col_b.text_input("Новый пароль")
            nn = col_c.text_input("Имя покупателя")
            if st.form_submit_button("Создать доступ") and nu and npw:
                c.execute("INSERT OR REPLACE INTO users VALUES (?,?,?,0)", (nu, hashlib.sha256(npw.encode()).hexdigest(), nn))
                conn.commit()
                st.success(f"Аккаунт {nu} создан!")
        st.dataframe(pd.read_sql_query("SELECT u AS Логин, name AS Покупатель FROM users", conn), use_container_width=True)

st.title("Тренажёр реабилитации кисти")
t1, t2 = st.tabs(["🎥 Тренировка онлайн", "📊 Мой прогресс"])

with t1:
    c1, c2 = st.columns([2, 1])
    with c1:
        stun_url = base64.b64decode("c3R1bjpzdHVuLmwuZ29vZ2xlLmNvbToxOTMwMg==").decode()
        rtc = RTCConfiguration({"iceServers": [{"urls": [stun_url]}]})
        webrtc_streamer(
            key="cam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc,
            video_processor_factory=Processor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
    with c2:
        ex = st.selectbox("Упражнение", ["Сгибание указательного пальца", "Полный хват (кулак)", "Разработка мелкой моторики"])
        reps = st.number_input("Повторения", 1, 200, 10)
        ang = st.number_input("Максимальный угол (град)", 10, 180, 90)
        if st.button("💾 Сохранить тренировку", type="primary", use_container_width=True):
            c.execute("INSERT INTO log (u,dt,ex,ang,reps) VALUES (?,?,?,?,?)", (st.session_state.u, datetime.now().strftime("%Y-%m-%d %H:%M"), ex, ang, reps))
            conn.commit()
            st.success("Результат сохранён!")

with t2:
    df = pd.read_sql_query("SELECT dt AS Дата, ex AS Упражнение, ang AS Угол, reps AS Повторения FROM log WHERE u=?", conn, params=(st.session_state.u,))
    if df.empty:
        st.info("Пока нет сохранённых тренировок.")
    else:
        st.line_chart(df.set_index("Дата")["Угол"])
        st.dataframe(df, use_container_width=True)
import streamlit as st
import sqlite3, hashlib, cv2, os, urllib.request, av
import numpy as np
import pandas as pd
from datetime import datetime
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

st.set_page_config(page_title="HandRehab Pro", page_icon="🖐️", layout="wide")

MODEL = "hand_landmarker.task"
MODEL_URL = (
    "https://storage." + "https://googleapis.com" +
    "mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL) or os.path.getsize(MODEL) < 1000000:
    urllib.request.urlretrieve(MODEL_URL, MODEL)

conn = sqlite3.connect("rehab.db", check_same_thread=False)
c = conn.cursor()
c.execute("CREATE TABLE IF NOT EXISTS users (u TEXT PRIMARY KEY, p TEXT, name TEXT, admin INT)")
c.execute("CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY AUTOINCREMENT, u TEXT, dt TEXT, ex TEXT, ang REAL, reps INT)")
c.execute("INSERT OR IGNORE INTO users VALUES (?,?,?,?)", ("admin", hashlib.sha256(b"admin123").hexdigest(), "Администратор", 1))
c.execute("INSERT OR IGNORE INTO users VALUES (?,?,?,?)", ("client1", hashlib.sha256(b"password123").hexdigest(), "Покупатель 1", 0))
conn.commit()

CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

class Processor:
    def __init__(self):
        opt = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL), num_hands=1)
        self.det = vision.HandLandmarker.create_from_options(opt)
        self.reps = 0
        self.st = "open"

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if res.hand_landmarks:
            h, w, _ = img.shape
            pts = [(int(l.x*w), int(l.y*h)) for l in res.hand_landmarks[0]]
            for s, e in CONN:
                cv2.line(img, pts[s], pts[e], (0, 255, 150), 2)
            for p in pts:
                cv2.circle(img, p, 4, (255, 255, 255), -1)
            a, b, d = np.array(pts[5]), np.array(pts[6]), np.array(pts[8])
            ang = abs(np.degrees(np.arctan2(d[1]-b[1], d[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])))
            if ang > 180:
                ang = 360 - ang
            if ang < 90 and self.st == "open":
                self.st = "closed"
            if ang > 150 and self.st == "closed":
                self.st = "open"
                self.reps += 1
            cv2.rectangle(img, (10, 10), (310, 65), (25, 25, 25), -1)
            cv2.putText(img, f"Ugol: {int(ang)} | Povtory: {self.reps}", (20, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 150), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

if "u" not in st.session_state:
    st.session_state.u = None

if not st.session_state.u:
    c1, c2, c3 = st.columns([1, 1.5, 1])
    with c2:
        st.title("🖐️ HandRehab Pro")
        st.subheader("Вход в личный кабинет")
        st.info("Доступ открыт только по логину и паролю из комплекта тренажёра.")
        with st.form("f"):
            u = st.text_input("Логин")
            p = st.text_input("Пароль", type="password")
            if st.form_submit_button("Войти", use_container_width=True):
                row = c.execute("SELECT name, admin FROM users WHERE u=? AND p=?", (u, hashlib.sha256(p.encode()).hexdigest())).fetchone()
                if row:
                    st.session_state.u = u
                    st.session_state.name = row[0]
                    st.session_state.adm = row[1]
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль")
    st.stop()

st.sidebar.title(f"👤 {st.session_state.name}")
if st.sidebar.button("Выйти из системы", use_container_width=True):
    st.session_state.u = None
    st.rerun()

if st.session_state.adm:
    with st.expander("🔐 Админ-панель: выдача доступов покупателям", expanded=True):
        with st.form("add_u"):
            col_a, col_b, col_c = st.columns(3)
            nu = col_a.text_input("Новый логин")
            npw = col_b.text_input("Новый пароль")
            nn = col_c.text_input("Имя покупателя")
            if st.form_submit_button("Создать доступ") and nu and npw:
                c.execute("INSERT OR REPLACE INTO users VALUES (?,?,?,0)", (nu, hashlib.sha256(npw.encode()).hexdigest(), nn))
                conn.commit()
                st.success(f"Аккаунт {nu} создан!")
        st.dataframe(pd.read_sql_query("SELECT u AS Логин, name AS Покупатель FROM users", conn), use_container_width=True)

st.title("Тренажёр реабилитации кисти")
t1, t2 = st.tabs(["🎥 Тренировка онлайн", "📊 Мой прогресс"])

with t1:
    c1, c2 = st.columns([2, 1])
    with c1:
        stun_url = "stun:" + "stun.l." + "google.com:19302"
        rtc = RTCConfiguration({"iceServers": [{"urls": [stun_url]}]})
        webrtc_streamer(
            key="cam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc,
            video_processor_factory=Processor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
    with c2:
        ex = st.selectbox("Упражнение", ["Сгибание указательного пальца", "Полный хват (кулак)", "Разработка мелкой моторики"])
        reps = st.number_input("Повторения", 1, 200, 10)
        ang = st.number_input("Максимальный угол (град)", 10, 180, 90)
        if st.button("💾 Сохранить тренировку", type="primary", use_container_width=True):
            c.execute("INSERT INTO log (u,dt,ex,ang,reps) VALUES (?,?,?,?,?)", (st.session_state.u, datetime.now().strftime("%Y-%m-%d %H:%M"), ex, ang, reps))
            conn.commit()
            st.success("Результат сохранён!")

with t2:
    df = pd.read_sql_query("SELECT dt AS Дата, ex AS Упражнение, ang AS Угол, reps AS Повторения FROM log WHERE u=?", conn, params=(st.session_state.u,))
    if df.empty:
        st.info("Пока нет сохранённых тренировок.")
    else:
        st.line_chart(df.set_index("Дата")["Угол"])
        st.dataframe(df, use_container_width=True)
