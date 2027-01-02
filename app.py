import json, os, re, shutil, sys, time, traceback, urllib.request
from pathlib import Path
if sys.stderr is None:  # started without a console window
    sys.stdout = sys.stderr = open(Path(__file__).with_name("log.txt"), "w", buffering=1, encoding="utf-8")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import torch  # must load before PySide6 (Windows DLL conflict)
import cv2, imageio_ffmpeg
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal, QSettings, QRect, QRectF
from PySide6.QtGui import QColor, QIcon, QImage, QLinearGradient, QPainter
from PySide6.QtWidgets import *

VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
VERSION = 10
UPDATE_REPO = "SeanVFX112/DEPTH_MAP_GENERATOR_BY_SEAN"
TOKEN = "(FILE NAME HERE)"
EFFORT = {"FAST": ("Small", 518, False), "BALANCED": ("Base", 518, False), "MAXIMUM": ("Large", 756, True)}
QUALITY = {"SOURCE": 0, "1080P": 1080, "720P": 720, "480P": 480}
FORMATS = ["MP4 VIDEO", "PNG SEQUENCE (16-BIT)"]
GREEN = ["OPENGL (Y+)", "DIRECTX (Y-, UNREAL)"]
DEFAULTS = dict(depth=True, normal=False, cleanup=False, quality="SOURCE", effort="BALANCED", format=FORMATS[0],
                green=GREEN[0], folder="", repo="", depth_name=TOKEN + "_DEPTH", normal_name=TOKEN + "_NM")
MODELS = {}


def predict(rgb, effort):
    size, res, flip = EFFORT[effort]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if size not in MODELS:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        name = f"depth-anything/Depth-Anything-V2-{size}-hf"
        MODELS[size] = (AutoImageProcessor.from_pretrained(name),
                        AutoModelForDepthEstimation.from_pretrained(name).to(device).eval())
    processor, model = MODELS[size]
    images = [rgb, rgb[:, ::-1].copy()] if flip else [rgb]
    inputs = processor(images=images, size={"height": res, "width": res}, return_tensors="pt").to(device)
    with torch.inference_mode():
        d = model(**inputs).predicted_depth.float().cpu().numpy()
    return (d[0] + d[1][:, ::-1]) / 2 if flip else d[0]


def refine(d, gray):
    """Guided upsampling: snaps depth edges to the edges in the source frame."""
    h, w = gray.shape
    g = gray.astype(np.float32) / 255
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    k = 2 * max(2, min(h, w) // 200) + 1
    blur = lambda a: cv2.boxFilter(a, -1, (k, k))
    mg, md = blur(g), blur(d)
    a = (blur(g * d) - mg * md) / (blur(g * g) - mg * mg + 1e-3)
    return blur(a) * g + blur(md - a * mg)


def stabilize(d, gray, prev):
    """Reduces flicker: steady depth range, plus blending where the picture did not move."""
    lo, hi = np.percentile(d, (0.5, 99.5))
    diff = None
    if prev:
        diff = cv2.GaussianBlur(cv2.absdiff(gray, prev[0]), (0, 0), 3).astype(np.float32)
        if diff.mean() > 30:  # scene cut
            diff = None
    if diff is not None:
        lo, hi = 0.9 * prev[2] + 0.1 * lo, 0.9 * prev[3] + 0.1 * hi
    n = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if diff is not None:
        keep = 0.5 * np.clip(1 - diff / 12, 0, 1)
        n = n * (1 - keep) + prev[1] * keep
    return n, (gray, n, lo, hi)


def normals(d, directx):
    s = cv2.bilateralFilter(d, 5, 0.03, 5)
    strength = max(d.shape) * 0.5 / 32
    dx = cv2.Scharr(s, cv2.CV_32F, 1, 0) * strength
    dy = cv2.Scharr(s, cv2.CV_32F, 0, 1) * strength
    n = np.dstack((-dx, -dy if directx else dy, np.ones_like(d)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def dither(img):
    """8-bit with fine static noise, which breaks up banding."""
    noise = np.random.default_rng(0).random(img.shape[:2], dtype=np.float32)[..., None]
    return np.clip(img * 255 + noise, 0, 255).astype(np.uint8)


def adjust(d, black, white, invert, smooth):
    """The effect's smoothing, levels (0-100) and invert."""
    if smooth:
        a = smooth / 100
        d = cv2.bilateralFilter(d, 9, 0.005 + 0.05 * a, 2 + 6 * a)
    d = np.clip((d - black / 100) / max((white - black) / 100, 1e-3), 0, 1).astype(np.float32)
    return 1 - d if invert else d


def run_server():
    """Background worker plus a small floating progress bar."""
    import threading

    class Bar(QProgressBar):
        stage = Signal(int, str)

        def mousePressEvent(self, e):
            self.grab_at = e.globalPosition().toPoint() - self.pos()

        def mouseMoveEvent(self, e):
            self.move(e.globalPosition().toPoint() - self.grab_at)

        def mouseReleaseEvent(self, e):  # remember where it was parked
            QSettings("PassMaker", "PassMaker").setValue("bar", self.pos())

        def show_stage(self, pct, text):
            if pct < 0:
                return QApplication.quit()
            self.setValue(pct)
            self.setFormat(f"{text}  %p%")
            self.show()
            if pct == 100:
                QTimer.singleShot(700, lambda: self.value() == 100 and self.hide())

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    bar = Bar()
    bar.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
    bar.setAttribute(Qt.WA_ShowWithoutActivating)
    bar.setAlignment(Qt.AlignCenter)
    bar.resize(380, 34)
    area = app.primaryScreen().availableGeometry()
    bar.move(area.right() - 400, area.bottom() - 54)
    saved = QSettings("PassMaker", "PassMaker").value("bar")
    if saved is not None:
        bar.move(saved)
    bar.setStyleSheet("QProgressBar { background:#000; color:#fff; border:1px solid #fff; font-weight:600; }"
                      "QProgressBar::chunk { background:#666; }")
    bar.stage.connect(bar.show_stage)
    threading.Thread(target=lambda: (serve(bar.stage.emit), bar.stage.emit(-1, "")), daemon=True).start()
    app.exec()


def freeze(line, stage):
    """Background render started by the effect's RENDER / FREEZE button."""
    from urllib.parse import unquote
    kind, source, result, effort, black, white, invert, strength, directx, start, length = map(unquote, line.split("|"))
    try:
        saved = json.loads(QSettings("PassMaker", "PassMaker").value("cfg", "{}"))
        cfg = {**DEFAULTS, **saved, "depth": kind == "depth", "normal": kind == "normal", "quality": "SOURCE",
               "format": "PRORES", "effort": list(EFFORT)[int(float(effort)) - 1], "green": GREEN[int(float(directx))],
               "fx": (float(black), float(white), float(invert), float(strength), 30),
               "range": (float(start), float(length))}
        job = Job(source, cfg)
        job.progress.connect(stage, Qt.DirectConnection)
        job.run()
        text = f"ERROR: {job.error}" if job.error else job.output
    except Exception as e:
        traceback.print_exc()
        text = f"ERROR: {e}"
    Path(result).write_text(text, encoding="utf-8")
    stage(100, f"FAILED: {text[7:50]}" if text.startswith("ERROR") else "RENDER COMPLETE")


def serve(stage=lambda pct, text: None):
    """Background worker for the After Effects effect."""
    import hashlib, socket, struct
    server = socket.socket()
    try:
        server.bind(("127.0.0.1", 47822))
    except OSError:
        return  # already running
    server.listen()
    server.settimeout(5)
    stamp, idle = Path(__file__).stat().st_mtime, time.monotonic()
    cache = {}
    while True:
        if Path(__file__).stat().st_mtime != stamp:
            return  # app was updated: the next request starts the new version
        try:
            conn = server.accept()[0]
        except socket.timeout:
            if time.monotonic() - idle > 600:
                return
            continue
        idle = time.monotonic()
        conn.settimeout(None)
        with conn, conn.makefile("rwb") as f:
            try:
                head = f.read(4)
                if not head:
                    continue  # the button only checking that the worker is up
                if head == b"DMGJ":
                    freeze(f.readline().decode("ascii").strip(), stage)
                    continue
                magic, w, h, mode, effort, black, white, flags, strength = struct.unpack("<9i", head + f.read(32))
                smooth, deep = struct.unpack("<2i", f.read(8)) if magic == 0x32474D44 else (0, 0)
                if magic not in (0x31474D44, 0x32474D44) or not (0 < w <= 16384 and 0 < h <= 16384):
                    continue
                raw = f.read(w * h * 3)
                key = (hashlib.sha1(raw).digest(), w, h, effort)
                if key not in cache:
                    stage(10, "LOADING DEPTH MAP")
                    rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    raw_depth = predict(rgb, list(EFFORT)[effort - 1])
                    stage(70, "SHARPENING EDGES")
                    d = refine(raw_depth, gray)
                    if len(cache) >= 24:
                        cache.pop(next(iter(cache)))
                    cache[key] = stabilize(d, gray, None)[0]
                d = adjust(cache[key], black / 100, white / 100, flags & 1, smooth)
                if mode == 2:
                    img = normals(d * (strength / 10000), bool(flags & 2))
                else:
                    img = np.dstack((d, d, d))
                out = (img * 32768 + 0.5).astype(np.uint16) if deep else dither(img)
                f.write(struct.pack("<i", 0) + out.tobytes())
                stage(100, "DEPTH MAP READY")
            except Exception as e:
                traceback.print_exc()
                stage(100, f"FAILED: {e}"[:50])
                try:
                    f.write(struct.pack("<i", 1))
                except OSError:
                    pass


class Job(QThread):
    progress = Signal(int, str)
    preview = Signal(QImage)

    def __init__(self, path, cfg):
        super().__init__()
        self.path, self.cfg, self.error, self.shown, self.output = path, cfg, "", 0, ""

    def run(self):
        try:
            passes = [p for p in ("depth", "normal") if self.cfg[p]]
            for i, kind in enumerate(passes):
                self.render(kind, i, len(passes))
        except Exception as e:
            self.error = str(e) or type(e).__name__
            traceback.print_exc()

    def render(self, kind, index, total):
        c, src = self.cfg, Path(self.path)
        start, length = c.get("range", (0, 0))
        reader = imageio_ffmpeg.read_frames(str(src), input_params=["-ss", str(start)] if start else [],
                                            output_params=["-t", str(length)] if length else [])
        meta = next(reader)
        (w, h), fps = meta["size"], meta["fps"]
        count = max(1, round((length or meta["duration"]) * fps))
        target = QUALITY[c["quality"]]
        scale = min(1, target / min(w, h)) if target else 1
        ow, oh = int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2

        folder = Path(c["folder"] or src.parent)
        folder.mkdir(parents=True, exist_ok=True)
        sequence = c["format"] == FORMATS[1]
        name = c[kind + "_name"].replace(TOKEN, src.stem)
        prores = c["format"] == "PRORES"
        ext = "" if sequence else ".mov" if prores else ".mp4"
        out, number = folder / (name + ext), 2
        while out.exists():  # never overwrite
            out, number = folder / f"{name}_{number}{ext}", number + 1

        writer, prev, done, ok = None, None, 0, False
        label = "DEPTH" if kind == "depth" else "NORMAL"
        self.progress.emit(int(index / total * 100), f"LOADING {label} MODEL")
        try:
            if sequence:
                out.mkdir()
            elif prores:  # QuickTime ProRes 422, 10-bit
                writer = imageio_ffmpeg.write_frames(
                    str(out), (ow, oh), fps=fps, codec="prores_ks", quality=None, macro_block_size=1,
                    pix_fmt_in="rgb48le", pix_fmt_out="yuv422p10le", output_params=["-profile:v", "2"])
                writer.send(None)
            else:
                writer = imageio_ffmpeg.write_frames(
                    str(out), (ow, oh), fps=fps, codec="libx264", quality=None, macro_block_size=1,
                    output_params=["-crf", "12", "-preset", "slow"])
                writer.send(None)
            for raw in reader:
                if self.isInterruptionRequested():
                    raise RuntimeError("STOPPED")
                rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                if (ow, oh) != (w, h):
                    rgb = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_AREA)
                rgb = np.ascontiguousarray(rgb)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                d, prev = stabilize(refine(predict(rgb, c["effort"]), gray), gray, prev)
                if c.get("fx"):
                    black, white, invert, strength, smooth = c["fx"]
                    d = adjust(d, black, white, invert, smooth)
                    if kind == "normal":
                        d = d * (strength / 100)
                img = normals(d, c["green"] == GREEN[1]) if kind == "normal" else np.dstack((d, d, d))
                done += 1
                if time.monotonic() - self.shown > 0.1:  # live preview
                    self.shown = time.monotonic()
                    u8 = np.ascontiguousarray((img * 255 + 0.5).astype(np.uint8))
                    self.preview.emit(QImage(u8.data, ow, oh, ow * 3, QImage.Format_RGB888).copy())
                if sequence:
                    png = cv2.imencode(".png", (img[..., ::-1] * 65535).astype(np.uint16))[1]
                    (out / f"{name}_{done:05d}.png").write_bytes(png.tobytes())
                elif prores:
                    writer.send(np.ascontiguousarray((img * 65535 + 0.5).astype(np.uint16)))
                else:
                    writer.send(np.ascontiguousarray(dither(img)))
                pct = int((index + min(done / count, 0.99)) / total * 100)
                self.progress.emit(pct, f"RENDERING {label} PASS")
            if not done:
                raise RuntimeError("NO FRAMES COULD BE READ")
            ok = True
            self.output = str(out / f"{name}_00001.png" if sequence else out)
        finally:
            reader.close()
            if writer:
                writer.close()
            if not ok and (c["cleanup"] or not done):  # remove partial output
                shutil.rmtree(out, ignore_errors=True) if sequence else out.unlink(missing_ok=True)


SIDE = 250


def button(text, slot, name=""):
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(slot)
    return b


class Toggle(QAbstractButton):
    def __init__(self, on):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(on)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(86, 28)

    def paintEvent(self, e):
        on = self.isChecked()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, self.width(), 0)
        g.setColorAt(0, QColor("#4a4a4a" if on else "#141414"))
        g.setColorAt(1, QColor("#9a9a9a" if on else "#2e2e2e"))
        p.setPen(QColor("#ffffff" if self.hasFocus() else "#555555"))
        p.setBrush(g)
        p.drawRoundedRect(QRectF(1, 1, 84, 26), 13, 13)
        p.setPen(QColor("white"))
        p.drawText(QRectF(6 if on else 40, 0, 40, 28), Qt.AlignCenter, "ON" if on else "OFF")
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#f2f2f2"))
        p.drawRoundedRect(QRectF(45 if on else 3, 3, 38, 22), 11, 11)


class Preview(QWidget):
    image = None

    def show_frame(self, image):
        self.image = image
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        if self.image is None:
            p.setPen(QColor("white"))
            p.drawText(self.rect(), Qt.AlignCenter, "PREPARING PREVIEW...")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        p.drawImage(QRect((self.width() - s.width()) // 2, (self.height() - s.height()) // 2,
                          s.width(), s.height()), self.image)


class Settings(QDialog):
    def __init__(self, cfg, parent):
        super().__init__(parent)
        self.setWindowTitle("SETTINGS")
        self.setMinimumWidth(520)
        form, self.fields = QFormLayout(self), {}
        form.setVerticalSpacing(12)
        for key, text in (("depth", "DEPTH PASS"), ("normal", "NORMAL PASS"),
                          ("cleanup", "DELETE UNFINISHED OR STOPPED RENDERS")):
            self.fields[key] = Toggle(cfg[key])
            form.addRow(text, self.fields[key])
        for key, text, items in (("quality", "OUTPUT QUALITY", QUALITY), ("effort", "RENDER EFFORT", EFFORT),
                                 ("format", "FORMAT", FORMATS), ("green", "NORMAL GREEN CHANNEL", GREEN)):
            box = QComboBox()
            box.addItems(list(items))
            box.setCurrentText(cfg[key])
            self.fields[key] = box
            form.addRow(text, box)
        for key, text in (("folder", "SAVE LOCATION"), ("depth_name", "DEPTH NAME"), ("normal_name", "NORMAL NAME"),
                          ("repo", "GITHUB REPO FOR UPDATES")):
            self.fields[key] = QLineEdit(cfg[key])
            form.addRow(text, self.fields[key])
        self.fields["folder"].setPlaceholderText("SAME FOLDER AS SOURCE VIDEO")
        self.fields["repo"].setPlaceholderText("YOURNAME/REPO-NAME")
        self.updated = False
        form.addRow("", button("BROWSE FOLDER", self.browse))
        form.addRow(f"VERSION {VERSION}", button("CHECK FOR UPDATES", self.check_updates))
        form.addRow(button("CANCEL", self.reject), button("SAVE", self.accept, "primary"))

    def tell(self, text):
        QMessageBox.information(self, "UPDATES", text)

    def check_updates(self):
        if self.parent().job:
            return self.tell("STOP OR FINISH THE RENDER FIRST.")
        repo = self.fields["repo"].text().strip() or UPDATE_REPO
        repo = repo.split("github.com/")[-1].strip("/").removesuffix(".git")
        if not repo:
            return self.tell("ENTER YOUR GITHUB REPO FIRST (YOURNAME/REPO-NAME).")
        try:
            url = f"https://raw.githubusercontent.com/{repo}/main/app.py"
            new = urllib.request.urlopen(url, timeout=15).read()
            version = int(re.search(rb"^VERSION = (\d+)", new, re.M).group(1))
            if version <= VERSION:
                return self.tell("YOU HAVE THE LATEST VERSION.")
            if QMessageBox.question(self, "UPDATES", f"INSTALL VERSION {version}?") != QMessageBox.Yes:
                return
            compile(new, "app.py", "exec")  # reject a broken file
            here = Path(__file__)
            shutil.copy(here, here.with_suffix(".bak"))
            here.write_bytes(new)
        except Exception as e:
            return self.tell(f"UPDATE FAILED: {e}".upper())
        self.updated = True
        self.accept()

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "SAVE LOCATION")
        if folder:
            self.fields["folder"].setText(folder)

    def values(self):
        out = {}
        for key, f in self.fields.items():
            if isinstance(f, Toggle):
                out[key] = f.isChecked()
            elif isinstance(f, QComboBox):
                out[key] = f.currentText()
            else:
                out[key] = f.text().strip() or DEFAULTS[key]
        return out


class Clip(QFrame):
    def __init__(self, path, remove):
        super().__init__()
        self.path, self.state = path, "new"
        self.setObjectName("card")
        lay, top, row = QVBoxLayout(self), QHBoxLayout(), QHBoxLayout()
        title = QLabel()
        title.setText(title.fontMetrics().elidedText(Path(path).name, Qt.ElideMiddle, 150))
        title.setToolTip(path)
        top.addWidget(title, 1)
        top.addWidget(button("✕", lambda: remove(self), "close"))
        self.status, self.percent = QLabel("READY"), QLabel("0%")
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        row.addWidget(self.percent)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.valueChanged.connect(lambda v: self.percent.setText(f"{v}%"))
        lay.addLayout(top)
        lay.addLayout(row)
        lay.addWidget(self.bar)


class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DEPTH_MAP_GENERATOR_BY_SEAN")
        self.resize(1150, 700)
        self.setAcceptDrops(True)
        self.store = QSettings("PassMaker", "PassMaker")
        self.cfg = {**DEFAULTS, **json.loads(self.store.value("cfg", "{}"))}
        self.clips, self.job, self.current = [], None, None
        self.result = None

        root = QHBoxLayout(self)
        pad = QWidget()  # balances the clip bar so the middle is the true middle
        pad.setFixedWidth(SIDE)
        root.addWidget(pad)

        center = QVBoxLayout()
        center.addSpacing(44)
        self.stack, home, view = QStackedWidget(), QWidget(), QWidget()
        QVBoxLayout(home).addWidget(button("DRAG OR UPLOAD FILES HERE", self.browse, "drop"),
                                    alignment=Qt.AlignCenter)
        self.preview, self.caption = Preview(), QLabel()
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setMinimumWidth(1)
        layout = QVBoxLayout(view)
        layout.addWidget(self.caption)
        layout.addWidget(self.preview, 1)
        self.stack.addWidget(home)
        self.stack.addWidget(view)
        center.addWidget(self.stack, 1)
        bar = QWidget()
        bar.setFixedHeight(44)
        buttons = QHBoxLayout(bar)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addStretch()
        for text, slot, name in (("SETTINGS", self.settings, ""), ("ADD FILES", self.browse, ""),
                                 ("STOP", self.stop, ""), ("RENDER", self.render_all, "primary")):
            buttons.addWidget(button(text, slot, name))
        buttons.addStretch()
        center.addWidget(bar)
        root.addLayout(center, 1)

        side = QFrame()
        side.setObjectName("side")
        side.setFixedWidth(SIDE)
        column = QVBoxLayout(side)
        column.addWidget(QLabel("CLIPS"))
        holder = QWidget()
        self.list = QVBoxLayout(holder)
        self.list.setContentsMargins(0, 0, 4, 0)
        self.list.setAlignment(Qt.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(holder)
        column.addWidget(scroll)
        root.addWidget(side)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([u.toLocalFile() for u in e.mimeData().urls()])

    def browse(self):
        pattern = " ".join("*" + x for x in sorted(VIDEO))
        self.add(QFileDialog.getOpenFileNames(self, "UPLOAD VIDEOS", "", f"VIDEOS ({pattern})")[0])

    def add(self, paths):
        have = {c.path for c in self.clips}
        for p in paths:
            if Path(p).suffix.lower() in VIDEO and p not in have:
                clip = Clip(p, self.remove)
                have.add(p)
                self.clips.append(clip)
                self.list.addWidget(clip)

    def remove(self, clip):
        if clip is not self.current:
            self.clips.remove(clip)
            clip.deleteLater()

    def settings(self):
        dialog = Settings(self.cfg, self)
        if dialog.exec():
            self.cfg = dialog.values()
            self.store.setValue("cfg", json.dumps(self.cfg))
        if dialog.updated:  # restart on the new version
            exe = Path(__file__).with_name("DEPTH_MAP_GENERATOR_BY_SEAN.exe")
            if exe.exists():
                os.startfile(exe)
            self.close()

    def render_all(self):
        if not (self.cfg["depth"] or self.cfg["normal"]):
            QMessageBox.information(self, "DEPTH_MAP_GENERATOR_BY_SEAN", "TURN ON DEPTH PASS OR NORMAL PASS IN SETTINGS.")
            return
        todo = [c for c in self.clips if c.state != "done"] or self.clips
        self.run_cfg = dict(self.cfg)
        for c in todo:
            if c is not self.current:
                c.state = "queued"
                c.bar.setValue(0)
                c.status.setText("QUEUED")
        self.next_job()

    def ae_render(self, kind, source, result, *fx):
        saved, self.result = self.cfg, Path(result)
        self.cfg = {**saved, "depth": kind == "depth", "normal": kind == "normal",
                    "quality": "SOURCE", "format": FORMATS[1]}
        if fx:  # effort, black, white, invert, strength, directx, smoothing
            effort, black, white, invert, strength, directx, smooth = map(float, fx)
            self.cfg.update(effort=list(EFFORT)[int(effort) - 1], green=GREEN[int(directx)],
                            fx=(black, white, invert, strength, smooth))
        self.add([source])
        self.render_all()
        self.cfg = saved

    def next_job(self):
        if self.job:
            return
        self.current = next((c for c in self.clips if c.state == "queued"), None)
        if not self.current:
            self.stack.setCurrentIndex(0)
            return
        self.preview.show_frame(None)
        self.job = Job(self.current.path, self.run_cfg)
        self.job.progress.connect(self.on_progress)
        self.job.preview.connect(self.preview.show_frame)
        self.job.finished.connect(self.on_finished)
        self.stack.setCurrentIndex(1)
        self.job.start()

    def on_progress(self, pct, text):
        self.current.bar.setValue(pct)
        self.current.status.setText(text)
        self.caption.setText(f"{text}: {Path(self.current.path).name}")

    def on_finished(self):
        error, clip = self.job.error, self.current
        clip.state = "error" if error else "done"
        if not error:
            clip.bar.setValue(100)
        clip.status.setText(error.upper()[:80] if error else "COMPLETE")
        clip.status.setToolTip(error)
        output = self.job.output
        self.job, self.current = None, None
        self.next_job()
        if self.result:  # started by After Effects
            if error:
                QMessageBox.warning(self, "DEPTH_MAP_GENERATOR_BY_SEAN", error)
            else:
                self.result.write_text(output, encoding="utf-8")
            self.close()

    def stop(self):
        for c in self.clips:
            if c.state == "queued" and c is not self.current:
                c.state = "new"
                c.status.setText("READY")
        if self.job:
            self.job.requestInterruption()

    def closeEvent(self, e):
        self.stop()
        if self.job:
            self.job.wait()
        e.accept()


STYLE = """
QWidget { background:#000000; color:#ffffff; font-family:'Segoe UI'; font-size:13px; }
QLabel { background:transparent; }
QPushButton { background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #222222,stop:1 #0c0c0c); border:1px solid #5a5a5a; border-radius:6px; padding:9px 20px; font-weight:600; }
QPushButton:hover, QPushButton:focus { border-color:#ffffff; }
QPushButton#primary { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #484848,stop:1 #8a8a8a); border-color:#bbbbbb; }
QPushButton#drop { background:#000000; border:1px solid #ffffff; border-radius:8px; padding:18px 30px; font-size:18px; }
QPushButton#drop:hover { background:#161616; }
QPushButton#close { padding:0; min-width:20px; max-width:20px; min-height:20px; max-height:20px; border-radius:11px; font-size:11px; }
QFrame#card { background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #1e1e1e,stop:1 #0a0a0a); border:1px solid #3d3d3d; border-radius:8px; }
QFrame#side { border-left:1px solid #2a2a2a; }
QProgressBar { background:#444444; border:none; border-radius:3px; }
QProgressBar::chunk { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8a8a8a,stop:1 #ffffff); border-radius:3px; }
QScrollArea { border:none; }
QScrollBar:vertical { background:#000000; width:8px; }
QScrollBar::handle:vertical { background:#555555; border-radius:4px; min-height:30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QLineEdit, QComboBox { background:#101010; border:1px solid #555555; border-radius:6px; padding:7px 10px; }
QLineEdit:focus, QComboBox:focus { border-color:#ffffff; }
QComboBox QAbstractItemView { background:#101010; border:1px solid #555555; selection-background-color:#444444; }
"""

if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        run_server()
        sys.exit()
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.ico"))))
    app.setStyle("Fusion")
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)  # dark title bar
    app.setStyleSheet(STYLE)
    window = Main()
    window.show()
    if sys.argv[1:2] == ["--render"]:
        window.ae_render(*sys.argv[2:])
    sys.exit(app.exec())
