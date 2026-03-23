import sys
import os
import numpy as np
import faiss
import threading
import pickle
import tempfile
from datetime import datetime

# Voice & Audio — NO PyAudio needed
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
import librosa
from sklearn.mixture import GaussianMixture

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QScrollArea,
    QListWidget, QListWidgetItem, QFrame, QSizePolicy,
    QMessageBox, QDialog, QProgressBar
)
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QFont, QColor, QPainter, QBrush, QPen

from sentence_transformers import SentenceTransformer

# ══════════════════════════════════════════
# 🔹 Config
# ══════════════════════════════════════════
OWNER_NAME       = "Shivani"
VOICE_MODEL_FILE = "shivani_voice.pkl"
ENROLL_SECONDS   = 5
ENROLL_SAMPLES   = 4
SAMPLE_RATE      = 16000
RECORD_SECONDS   = 6
N_MFCC           = 40

THEME = {
    "bg_primary":     "#0F1117",
    "bg_secondary":   "#1A1D27",
    "bg_card":        "#21263A",
    "bg_input":       "#1E2235",
    "accent":         "#5865F2",
    "accent_hover":   "#6B78FF",
    "accent_light":   "#7983FA",
    "user_bubble":    "#4F5BE7",
    "bot_bubble":     "#1E2235",
    "text_primary":   "#EAECF4",
    "text_secondary": "#8A8FA8",
    "text_muted":     "#555B78",
    "border":         "#2A2F47",
    "success":        "#43B581",
    "warning":        "#FAA61A",
    "danger":         "#ED4245",
    "divider":        "#252A3F",
}

# ══════════════════════════════════════════
# 🔹 FAISS / Knowledge Base
# ══════════════════════════════════════════
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
INDEX_FILE  = "index_flat.index"
DOC_FILE    = "documents.npy"


def load_documents():
    kb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.txt")
    if not os.path.exists(kb_path):
        raise FileNotFoundError(
            f"❌ 'knowledge_base.txt' not found at:\n{kb_path}\n\n"
            "Please create it in the same folder as this script.\n"
            "Add one fact/sentence per line."
        )
    with open(kb_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_or_create_index():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(script_dir, INDEX_FILE)
    doc_path   = os.path.join(script_dir, DOC_FILE)
    if os.path.exists(index_path) and os.path.exists(doc_path):
        index = faiss.read_index(index_path)
        docs  = np.load(doc_path, allow_pickle=True).tolist()
    else:
        docs       = load_documents()
        embeddings = embed_model.encode(docs).astype("float32")
        index      = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, index_path)
        np.save(doc_path, docs)
    return index, docs


def search(query, index, docs, k=3):
    q_vec = embed_model.encode([query]).astype("float32")
    _, indices = index.search(q_vec, k)
    return " ".join([docs[i] for i in indices[0]])


# ══════════════════════════════════════════
# 🔹 Voice Speaker Recognition (GMM)
# ══════════════════════════════════════════
def extract_mfcc(audio_data):
    if audio_data.ndim > 1:
        audio_data = audio_data[:, 0]
    audio_data = audio_data.astype(np.float32)
    if np.max(np.abs(audio_data)) > 0:
        audio_data = audio_data / np.max(np.abs(audio_data))
    mfcc = librosa.feature.mfcc(y=audio_data, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    return mfcc.T


def record_audio(seconds=ENROLL_SECONDS):
    audio = sd.rec(int(seconds * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    return audio.flatten()


def train_voice_model(samples):
    all_features = np.vstack([extract_mfcc(s) for s in samples])
    gmm = GaussianMixture(n_components=8, covariance_type='diag',
                          max_iter=200, random_state=42)
    gmm.fit(all_features)
    return gmm


def save_voice_model(gmm):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), VOICE_MODEL_FILE)
    with open(path, "wb") as f:
        pickle.dump(gmm, f)


def load_voice_model():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), VOICE_MODEL_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def identify_speaker(audio_data, gmm, threshold=-25.0):
    feats = extract_mfcc(audio_data)
    if len(feats) < 5:
        return False
    score = gmm.score(feats)
    print(f"[Voice] GMM score: {score:.2f}  threshold: {threshold}")
    return score > threshold


def audio_to_wav_file(audio_float):
    audio_int16 = (audio_float * 32767).astype(np.int16)
    # delete=False + close before writing fixes Windows file-lock (WinError 32)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()                          # ← release the lock before soundfile writes
    sf.write(tmp_path, audio_int16, SAMPLE_RATE, subtype='PCM_16')
    return tmp_path


# ══════════════════════════════════════════
# 🔹 Qt Signals bridge
# ══════════════════════════════════════════
class VoiceSignals(QObject):
    recognized        = Signal(str, bool)
    status_update     = Signal(str, str)
    listening_started = Signal()
    listening_stopped = Signal()


# ══════════════════════════════════════════
# 🔹 Voice Listener Thread (no PyAudio)
# ══════════════════════════════════════════
class VoiceListener(threading.Thread):
    def __init__(self, signals: VoiceSignals, gmm):
        super().__init__(daemon=True)
        self.signals    = signals
        self.gmm        = gmm
        self._running   = False
        self.recognizer = sr.Recognizer()

    def run(self):
        self._running = True
        self.signals.listening_started.emit()
        self.signals.status_update.emit("🎙 Mic is ON — speak now", "success")

        while self._running:
            try:
                self.signals.status_update.emit("🎙 Listening…", "success")
                audio_float = record_audio(RECORD_SECONDS)

                if not self._running:
                    break

                is_shivani = identify_speaker(audio_float, self.gmm)

                self.signals.status_update.emit("⚙ Transcribing…", "warning")
                wav_path = audio_to_wav_file(audio_float)

                try:
                    with sr.AudioFile(wav_path) as source:
                        audio_sr = self.recognizer.record(source)
                    text = self.recognizer.recognize_google(audio_sr)
                    if text.strip():
                        self.signals.recognized.emit(text, is_shivani)
                except sr.UnknownValueError:
                    self.signals.status_update.emit("❓ Couldn't understand — try again", "danger")
                except sr.RequestError as e:
                    self.signals.status_update.emit(f"❌ Speech API error: {e}", "danger")
                finally:
                    try:
                        os.unlink(wav_path)
                    except Exception:
                        pass

            except Exception as e:
                self.signals.status_update.emit(f"⚠ Error: {e}", "danger")

        self.signals.listening_stopped.emit()
        self.signals.status_update.emit("🔇 Mic off", "text_muted")

    def stop(self):
        self._running = False


# ══════════════════════════════════════════
# 🔹 Enrollment Dialog
# ══════════════════════════════════════════
class EnrollDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Enroll {OWNER_NAME}'s Voice")
        self.setFixedSize(430, 330)
        self.setStyleSheet(f"""
            QDialog    {{ background: {THEME['bg_secondary']}; color: {THEME['text_primary']}; }}
            QLabel     {{ font-family: 'Segoe UI', sans-serif; }}
            QPushButton {{
                background: {THEME['accent']}; color: white; border: none;
                border-radius: 10px; padding: 10px 20px;
                font-size: 13px; font-weight: 600;
            }}
            QPushButton:hover    {{ background: {THEME['accent_hover']}; }}
            QPushButton:disabled {{ background: {THEME['border']}; color: {THEME['text_muted']}; }}
        """)
        self.samples = []
        self.gmm = None

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.setContentsMargins(24, 24, 24, 24)

        title = QLabel(f"🎤  Voice Enrollment — {OWNER_NAME}")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        layout.addWidget(title)

        info = QLabel(
            f"Records {ENROLL_SAMPLES} voice samples ({ENROLL_SECONDS}s each).\n"
            "Speak naturally — read any sentence aloud during each recording."
        )
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {THEME['text_secondary']}; font-size: 13px;")
        layout.addWidget(info)

        self.progress = QProgressBar()
        self.progress.setRange(0, ENROLL_SAMPLES)
        self.progress.setValue(0)
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                background: {THEME['bg_card']}; border-radius: 6px;
                height: 14px; text-align: center; color: {THEME['text_primary']};
                font-size: 11px;
            }}
            QProgressBar::chunk {{ background: {THEME['accent']}; border-radius: 6px; }}
        """)
        layout.addWidget(self.progress)

        self.status_lbl = QLabel("Press Start to begin.")
        self.status_lbl.setStyleSheet(f"color: {THEME['text_muted']}; font-size: 12px;")
        layout.addWidget(self.status_lbl)

        self.start_btn = QPushButton(
            f"▶  Start Recording  ({ENROLL_SAMPLES} samples × {ENROLL_SECONDS}s)")
        self.start_btn.clicked.connect(self._start_enrollment)
        layout.addWidget(self.start_btn)

    def _start_enrollment(self):
        self.start_btn.setEnabled(False)
        threading.Thread(target=self._record_loop, daemon=True).start()

    def _record_loop(self):
        from PySide6.QtCore import QMetaObject, Q_ARG
        import time

        for i in range(ENROLL_SAMPLES):
            QMetaObject.invokeMethod(self, "_set_status", Qt.QueuedConnection,
                Q_ARG(str, f"🔴  Recording sample {i+1}/{ENROLL_SAMPLES}… speak now!"))
            audio = record_audio(ENROLL_SECONDS)
            self.samples.append(audio)
            QMetaObject.invokeMethod(self, "_set_progress", Qt.QueuedConnection,
                Q_ARG(int, i + 1))
            if i < ENROLL_SAMPLES - 1:
                QMetaObject.invokeMethod(self, "_set_status", Qt.QueuedConnection,
                    Q_ARG(str, f"✅  Sample {i+1} saved. Pause… next in 1.5s"))
                time.sleep(1.5)

        QMetaObject.invokeMethod(self, "_finish_enrollment", Qt.QueuedConnection)

    def _set_status(self, msg):
        self.status_lbl.setText(msg)

    def _set_progress(self, val):
        self.progress.setValue(val)

    def _finish_enrollment(self):
        self.status_lbl.setText("⚙  Training voice model… please wait")
        self.gmm = train_voice_model(self.samples)
        save_voice_model(self.gmm)
        self.status_lbl.setText(f"✅  {OWNER_NAME}'s voice enrolled and saved!")
        QTimer.singleShot(1500, self.accept)


# ══════════════════════════════════════════
# 🔹 Avatar
# ══════════════════════════════════════════
class AvatarLabel(QLabel):
    def __init__(self, letter, color, size=36, parent=None):
        super().__init__(parent)
        self.letter       = letter
        self.avatar_color = QColor(color)
        self.setFixedSize(size, size)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QBrush(self.avatar_color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(0, 0, self.width(), self.height())
        painter.setPen(QPen(QColor("#FFFFFF")))
        font = QFont("Segoe UI", int(self.width() * 0.35), QFont.Bold)
        painter.setFont(font)
        painter.drawText(self.rect(), Qt.AlignCenter, self.letter)


# ══════════════════════════════════════════
# 🔹 Chat Bubble
# ══════════════════════════════════════════
class ChatBubble(QWidget):
    def __init__(self, text, is_user=False, timestamp="", speaker="", parent=None):
        super().__init__(parent)
        self.is_user = is_user

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(0)

        row = QHBoxLayout()
        row.setSpacing(10)
        row.setContentsMargins(0, 0, 0, 0)

        avatar_letter = speaker[0].upper() if speaker else ("U" if is_user else "A")
        avatar_color  = THEME["user_bubble"] if is_user else THEME["accent"]
        avatar = AvatarLabel(avatar_letter, avatar_color)

        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setMaximumWidth(500)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        bubble_bg   = THEME["user_bubble"] if is_user else THEME["bot_bubble"]
        border_r_tl = "4px"  if is_user else "16px"
        border_r_tr = "16px" if is_user else "4px"

        self.label.setStyleSheet(f"""
            QLabel {{
                background-color: {bubble_bg};
                color: {THEME['text_primary']};
                padding: 12px 16px;
                border-radius: 16px;
                border-top-left-radius: {border_r_tl};
                border-top-right-radius: {border_r_tr};
                font-size: 14px;
                font-family: 'Segoe UI', 'SF Pro Text', sans-serif;
                line-height: 1.5;
            }}
        """)

        meta = f"{speaker}  {timestamp}".strip() if speaker else timestamp
        ts_label = QLabel(meta)
        ts_label.setStyleSheet(f"""
            color: {THEME['text_muted']}; font-size: 10px;
            font-family: 'Segoe UI', sans-serif;
            padding: {'0 52px 0 0' if is_user else '0 0 0 52px'};
        """)

        if is_user:
            row.addStretch()
            row.addWidget(self.label)
            row.addWidget(avatar)
        else:
            row.addWidget(avatar)
            row.addWidget(self.label)
            row.addStretch()

        ts_row = QHBoxLayout()
        if is_user:
            ts_row.addStretch()
            ts_row.addWidget(ts_label)
        else:
            ts_row.addWidget(ts_label)
            ts_row.addStretch()

        outer.addLayout(row)
        outer.addLayout(ts_row)

    def setText(self, text):
        self.label.setText(text)


# ══════════════════════════════════════════
# 🔹 Sidebar Item
# ══════════════════════════════════════════
class SidebarItem(QListWidgetItem):
    def __init__(self, title, index):
        label = f"💬  Chat {index}: {title[:20]}…" if len(title) > 20 else f"💬  Chat {index}: {title}"
        super().__init__(label)
        self.setFont(QFont("Segoe UI", 11))
        self.setForeground(QColor(THEME["text_secondary"]))


# ══════════════════════════════════════════
# 🔹 Main App
# ══════════════════════════════════════════
class ChatApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎓 AI Admission Assistant")
        self.setMinimumSize(960, 680)
        self.resize(1120, 730)

        self.chat_sessions   = {}
        self.chat_counter    = 0
        self.current_session = None
        self.voice_listener  = None
        self.gmm             = None

        self._setup_ui()

        try:
            self.index, self.docs = load_or_create_index()
        except FileNotFoundError as e:
            QMessageBox.critical(self, "Missing knowledge_base.txt", str(e))
            sys.exit(1)

        self._new_chat()

        self.gmm = load_voice_model()
        if self.gmm:
            self._update_voice_status(f"✅  {OWNER_NAME}'s voice profile loaded", "success")
        else:
            self._update_voice_status("⚠  No voice profile yet\nClick 'Enroll Voice' first", "warning")

    # ──────────────────────────────────────
    def _setup_ui(self):
        self.setStyleSheet(f"""
            QWidget     {{ background-color: {THEME['bg_primary']}; color: {THEME['text_primary']}; }}
            QScrollArea {{ border: none; background: transparent; }}
            QScrollBar:vertical {{
                background: {THEME['bg_secondary']}; width: 6px; border-radius: 3px;
            }}
            QScrollBar::handle:vertical {{
                background: {THEME['border']}; border-radius: 3px; min-height: 30px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
        """)

        root = QHBoxLayout(self)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Sidebar ──────────────────────────
        sidebar = QWidget()
        sidebar.setFixedWidth(235)
        sidebar.setStyleSheet(f"""
            background-color: {THEME['bg_secondary']};
            border-right: 1px solid {THEME['border']};
        """)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(12, 16, 12, 16)
        sb.setSpacing(10)

        brand = QLabel("✦  Admission AI")
        brand.setStyleSheet(f"""
            font-size: 16px; font-weight: 700;
            font-family: 'Segoe UI', sans-serif;
            color: {THEME['accent_light']};
            padding: 6px 4px 12px 4px;
            border-bottom: 1px solid {THEME['divider']};
        """)
        sb.addWidget(brand)

        self.new_chat_btn = QPushButton("＋  New Chat")
        self.new_chat_btn.setCursor(Qt.PointingHandCursor)
        self.new_chat_btn.setStyleSheet(f"""
            QPushButton {{
                background: {THEME['accent']}; color: white; border: none;
                border-radius: 10px; padding: 10px 14px;
                font-size: 13px; font-weight: 600;
            }}
            QPushButton:hover {{ background: {THEME['accent_hover']}; }}
        """)
        self.new_chat_btn.clicked.connect(self._new_chat)
        sb.addWidget(self.new_chat_btn)

        self.chat_list = QListWidget()
        self.chat_list.setStyleSheet(f"""
            QListWidget {{
                background: transparent; border: none;
                font-family: 'Segoe UI', sans-serif; font-size: 12px; outline: none;
            }}
            QListWidget::item {{
                padding: 8px 6px; border-radius: 8px;
                color: {THEME['text_secondary']}; margin: 2px 0;
            }}
            QListWidget::item:hover   {{ background: {THEME['bg_card']}; }}
            QListWidget::item:selected {{
                background: {THEME['bg_card']}; color: {THEME['text_primary']};
            }}
        """)
        self.chat_list.itemClicked.connect(self._switch_session)
        sb.addWidget(self.chat_list)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color: {THEME['divider']};")
        sb.addWidget(sep)

        voice_title = QLabel("🎤  Voice Recognition")
        voice_title.setStyleSheet(
            f"color: {THEME['text_secondary']}; font-size: 11px; font-weight: 600;")
        sb.addWidget(voice_title)

        self.enroll_btn = QPushButton("👤  Enroll Voice")
        self.enroll_btn.setCursor(Qt.PointingHandCursor)
        self.enroll_btn.setStyleSheet(self._sb_btn_style())
        self.enroll_btn.clicked.connect(self._enroll_voice)
        sb.addWidget(self.enroll_btn)

        self.mic_btn = QPushButton("🎙  Start Listening")
        self.mic_btn.setCursor(Qt.PointingHandCursor)
        self.mic_btn.setStyleSheet(self._mic_btn_style(False))
        self.mic_btn.clicked.connect(self._toggle_mic)
        sb.addWidget(self.mic_btn)

        self.voice_status = QLabel("Initialising…")
        self.voice_status.setWordWrap(True)
        self.voice_status.setStyleSheet(
            f"color: {THEME['text_muted']}; font-size: 10px; line-height: 1.4;")
        sb.addWidget(self.voice_status)

        sb.addStretch()
        footer = QLabel("FAISS · SentenceTransformers\nSpeechRecognition · GMM · sounddevice")
        footer.setStyleSheet(f"color: {THEME['text_muted']}; font-size: 9px;")
        footer.setWordWrap(True)
        sb.addWidget(footer)

        # ── Main chat panel ───────────────────
        chat_panel = QWidget()
        chat_panel.setStyleSheet(f"background: {THEME['bg_primary']};")
        cp = QVBoxLayout(chat_panel)
        cp.setContentsMargins(0, 0, 0, 0)
        cp.setSpacing(0)

        header_bar = QWidget()
        header_bar.setFixedHeight(64)
        header_bar.setStyleSheet(f"""
            background: {THEME['bg_secondary']};
            border-bottom: 1px solid {THEME['border']};
        """)
        hb = QHBoxLayout(header_bar)
        hb.setContentsMargins(24, 0, 24, 0)

        self.header_title = QLabel("🎓  Admission Assistant")
        self.header_title.setStyleSheet(f"""
            font-size: 17px; font-weight: 700;
            font-family: 'Segoe UI', sans-serif; color: {THEME['text_primary']};
        """)
        self.status_dot = QLabel("● Online")
        self.status_dot.setStyleSheet(f"font-size: 12px; color: {THEME['success']};")

        hb.addWidget(self.header_title)
        hb.addStretch()
        hb.addWidget(self.status_dot)
        cp.addWidget(header_bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("background: transparent; border: none;")

        self.msg_container = QWidget()
        self.msg_container.setStyleSheet("background: transparent;")
        self.msg_layout = QVBoxLayout(self.msg_container)
        self.msg_layout.setContentsMargins(40, 24, 40, 16)
        self.msg_layout.setSpacing(8)
        self.msg_layout.addStretch()

        self.scroll.setWidget(self.msg_container)
        cp.addWidget(self.scroll)

        div = QFrame(); div.setFrameShape(QFrame.HLine)
        div.setStyleSheet(f"color: {THEME['border']};")
        cp.addWidget(div)

        input_bar = QWidget()
        input_bar.setFixedHeight(80)
        input_bar.setStyleSheet(f"""
            background: {THEME['bg_secondary']};
            border-top: 1px solid {THEME['border']};
        """)
        ib = QHBoxLayout(input_bar)
        ib.setContentsMargins(24, 16, 24, 16)
        ib.setSpacing(12)

        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Type a question, or use the mic 🎙…")
        self.input_box.setFixedHeight(44)
        self.input_box.setStyleSheet(f"""
            QLineEdit {{
                background: {THEME['bg_input']}; color: {THEME['text_primary']};
                border: 1.5px solid {THEME['border']}; border-radius: 12px;
                padding: 0 16px; font-size: 14px; font-family: 'Segoe UI', sans-serif;
            }}
            QLineEdit:focus {{ border: 1.5px solid {THEME['accent']}; }}
        """)
        self.input_box.returnPressed.connect(self._handle_query)

        self.send_btn = QPushButton("Send ➤")
        self.send_btn.setFixedSize(96, 44)
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 {THEME['accent']}, stop:1 {THEME['accent_light']});
                color: white; border: none; border-radius: 12px;
                font-size: 13px; font-weight: 700;
            }}
            QPushButton:hover   {{ background: {THEME['accent_hover']}; }}
            QPushButton:pressed {{ background: {THEME['accent']}; }}
        """)
        self.send_btn.clicked.connect(self._handle_query)

        ib.addWidget(self.input_box)
        ib.addWidget(self.send_btn)
        cp.addWidget(input_bar)

        root.addWidget(sidebar)
        root.addWidget(chat_panel, 1)

    # ──────────────────────────────────────
    def _sb_btn_style(self):
        return f"""
            QPushButton {{
                background: {THEME['bg_card']}; color: {THEME['text_secondary']};
                border: 1px solid {THEME['border']}; border-radius: 8px;
                padding: 7px 10px; font-size: 11px; font-family: 'Segoe UI', sans-serif;
            }}
            QPushButton:hover {{ background: {THEME['border']}; color: {THEME['text_primary']}; }}
        """

    def _mic_btn_style(self, active):
        if active:
            return f"""
                QPushButton {{
                    background: {THEME['success']}22; color: {THEME['success']};
                    border: 1px solid {THEME['success']}; border-radius: 8px;
                    padding: 7px 10px; font-size: 11px;
                }}
            """
        return self._sb_btn_style()

    def _update_voice_status(self, msg, color_key="text_muted"):
        color = THEME.get(color_key, THEME["text_muted"])
        self.voice_status.setStyleSheet(
            f"color: {color}; font-size: 10px; line-height: 1.4;")
        self.voice_status.setText(msg)
        print(f"[Status] {msg}")

    def _enroll_voice(self):
        dlg = EnrollDialog(self)
        if dlg.exec() == QDialog.Accepted and dlg.gmm:
            self.gmm = dlg.gmm
            self._update_voice_status(f"✅  {OWNER_NAME}'s voice enrolled!", "success")

    def _toggle_mic(self):
        if self.voice_listener and self.voice_listener._running:
            self._stop_mic()
        else:
            self._start_mic()

    def _on_mic_started(self):
        self.mic_btn.setText("🔴  Stop Listening")
        self.mic_btn.setStyleSheet(self._mic_btn_style(True))

    def _on_mic_stopped(self):
        self.mic_btn.setText("🎙  Start Listening")
        self.mic_btn.setStyleSheet(self._mic_btn_style(False))

    def _start_mic(self):
        if not self.gmm:
            QMessageBox.warning(self, "No Voice Profile",
                f"Please enroll {OWNER_NAME}'s voice first by clicking 'Enroll Voice'.")
            return

        # Keep signals as instance variable so it won't be garbage collected
        self.voice_signals = VoiceSignals()
        self.voice_signals.recognized.connect(self._on_voice_recognized)
        self.voice_signals.status_update.connect(self._update_voice_status)
        self.voice_signals.listening_started.connect(self._on_mic_started)
        self.voice_signals.listening_stopped.connect(self._on_mic_stopped)

        self.voice_listener = VoiceListener(self.voice_signals, self.gmm)
        self.voice_listener.start()

    def _stop_mic(self):
        if self.voice_listener:
            self.voice_listener.stop()
            self.voice_listener = None

    def _on_voice_recognized(self, text, is_shivani):
        speaker = OWNER_NAME if is_shivani else "Guest"
        ts = datetime.now().strftime("%I:%M %p")

        bubble = ChatBubble(f"🎙 {text}", True, ts, speaker)
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, bubble)
        self.chat_sessions[self.current_session]["messages"].append(
            {"text": f"🎙 {text}", "is_user": True, "ts": ts, "speaker": speaker}
        )
        self._scroll_to_bottom()

        item = self.chat_sessions[self.current_session]["item"]
        idx  = list(self.chat_sessions.keys()).index(self.current_session) + 1
        label = (text[:22] + "…") if len(text) > 22 else text
        item.setText(f"💬  Chat {idx}: {label}")

        self._generate_voice_response(text, is_shivani)

    def _generate_voice_response(self, query, is_shivani):
        raw = search(query, self.index, self.docs)
        response = f"Hi {OWNER_NAME}! {raw}" if is_shivani else f"Hello! {raw}"

        ts = datetime.now().strftime("%I:%M %p")
        self.current_text    = response
        self.displayed_text  = ""
        self.response_bubble = self._render_bubble("", False, ts)

        self.chat_sessions[self.current_session]["messages"].append(
            {"text": response, "is_user": False, "ts": ts, "speaker": ""}
        )

        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._animate_text)
        self.anim_timer.start(12)

    def _new_chat(self):
        self.chat_counter += 1
        sid = f"chat_{self.chat_counter}"
        self.chat_sessions[sid] = {"messages": [], "item": None}
        item = SidebarItem("New chat", self.chat_counter)
        self.chat_sessions[sid]["item"] = item
        self.chat_list.addItem(item)
        self.chat_list.setCurrentItem(item)
        self.current_session = sid
        self._clear_messages()
        self._show_welcome()

    def _switch_session(self, item):
        for sid, data in self.chat_sessions.items():
            if data["item"] is item:
                self.current_session = sid
                self._clear_messages()
                for msg in data["messages"]:
                    self._render_bubble(
                        msg["text"], msg["is_user"],
                        msg["ts"], msg.get("speaker", "")
                    )
                break

    def _clear_messages(self):
        while self.msg_layout.count() > 1:
            child = self.msg_layout.takeAt(0)
            if child.widget():   child.widget().deleteLater()
            elif child.layout(): self._clear_layout(child.layout())

    def _clear_layout(self, layout):
        while layout.count():
            child = layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()

    def _show_welcome(self):
        welcome = QLabel(
            f"👋  Hello! I'm your AI Admission Assistant.\n"
            f"Type below or press '🎙 Start Listening' — "
            f"I'll recognise {OWNER_NAME}'s voice and greet her personally!"
        )
        welcome.setWordWrap(True)
        welcome.setAlignment(Qt.AlignCenter)
        welcome.setStyleSheet(f"""
            color: {THEME['text_secondary']}; font-size: 14px;
            font-family: 'Segoe UI', sans-serif;
            background: {THEME['bg_card']}; border: 1px solid {THEME['border']};
            border-radius: 14px; padding: 20px 30px; margin: 20px 60px;
        """)
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, welcome)

    def _render_bubble(self, text, is_user, ts="", speaker=""):
        bubble = ChatBubble(text, is_user, ts, speaker)
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, bubble)
        QTimer.singleShot(50, self._scroll_to_bottom)
        return bubble

    def _scroll_to_bottom(self):
        self.scroll.verticalScrollBar().setValue(
            self.scroll.verticalScrollBar().maximum()
        )

    def _handle_query(self):
        query = self.input_box.text().strip()
        if not query:
            return

        ts = datetime.now().strftime("%I:%M %p")
        self._render_bubble(query, True, ts)
        self.chat_sessions[self.current_session]["messages"].append(
            {"text": query, "is_user": True, "ts": ts, "speaker": ""}
        )

        item = self.chat_sessions[self.current_session]["item"]
        idx  = list(self.chat_sessions.keys()).index(self.current_session) + 1
        label = (query[:22] + "…") if len(query) > 22 else query
        item.setText(f"💬  Chat {idx}: {label}")

        self.input_box.clear()
        self.send_btn.setEnabled(False)
        self.input_box.setEnabled(False)

        self.typing_bubble = ChatBubble("⋯ typing", False, "")
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, self.typing_bubble)
        self._scroll_to_bottom()

        QTimer.singleShot(600, lambda: self._generate_response(query))

    def _generate_response(self, query):
        self.typing_bubble.deleteLater()
        response = search(query, self.index, self.docs)
        ts = datetime.now().strftime("%I:%M %p")

        self.current_text    = response
        self.displayed_text  = ""
        self.response_bubble = self._render_bubble("", False, ts)

        self.chat_sessions[self.current_session]["messages"].append(
            {"text": response, "is_user": False, "ts": ts, "speaker": ""}
        )

        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._animate_text)
        self.anim_timer.start(12)

    def _animate_text(self):
        if len(self.displayed_text) < len(self.current_text):
            chunk = self.current_text[len(self.displayed_text):len(self.displayed_text) + 3]
            self.displayed_text += chunk
            self.response_bubble.setText(self.displayed_text)
            self._scroll_to_bottom()
        else:
            self.anim_timer.stop()
            for msg in reversed(self.chat_sessions[self.current_session]["messages"]):
                if not msg["is_user"]:
                    msg["text"] = self.current_text
                    break
            self.send_btn.setEnabled(True)
            self.input_box.setEnabled(True)
            self.input_box.setFocus()

    def closeEvent(self, event):
        self._stop_mic()
        event.accept()


# ══════════════════════════════════════════
# 🔹 Run
# ══════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 11))
    window = ChatApp()
    window.show()
    sys.exit(app.exec())
