
"""
透明磁带音乐播放器 — Cassette Player  v3.0
─────────────────────────────────────────────────────────────
v3.0 新增：
  • 变径磁带轮：左轮随进度缩小，右轮随进度增大
  • 带体弧线：观察窗内带子用贝塞尔曲线模拟绷紧张力
  • 机身磨砂纹理：细点噪声叠加，塑料质感代替玻璃感
  • 歌曲切换过渡动画：快进效果（轮子高速旋转 0.4s + 标题滑入）
  • 暂停松弛动画：带体曲率加大 + 轮速缓慢衰减
  • 磁头指示 LED：播放绿/暂停橙/停止灰，低频能量驱动亮度呼吸
  • 拖拽进度时浮动时间气泡
  • 播放模式切换：顺序 / 单曲循环 / 随机（持久化）
  • 歌词滚动：自动读取同目录 .lrc 文件，标签区下方滚动显示
  • 播放列表侧边栏：左边缘滑入/滑出，显示所有歌曲可点击切换
  • 帧率自适应：监测 tick 耗时，低端机自动降频
  继承 v2.0 全部功能
"""

import sys, os, math, random, threading, io, time
from pathlib import Path
from PyQt6.QtGui import QPainter, QImage, QPainterPath, QColor
import numpy as np
from scipy.fft import rfft
from pydub import AudioSegment

from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QFileDialog
from PyQt6.QtCore    import Qt, QTimer, QRectF, QPointF, QUrl, QSettings, QEasingCurve, QEvent
from PyQt6.QtGui     import (QPainter, QColor, QBrush, QPen, QFont,
                              QLinearGradient, QPainterPath,
                              QPixmap, QImage, QBitmap)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput

from mutagen import File as MutagenFile
from mutagen.mp3 import MP3


# ════════════════════════════════════════════════════════════
#  机身材质
#  "orange"    —— 亮橙红实色机身（当前）：不透明，锐利，残影无藏身处。
#  "wallpaper" —— 把窗口背后的桌面像素烤进机身：看得见壁纸，机身内部
#                 仍然完全不透明（alpha=255），WindowServer 无从混合。
#  "solid"     —— 浅灰纯色机身。
#  BODY_TINT_ALPHA 是盖在壁纸上的雾，越大越"实"、壁纸越淡。
# ════════════════════════════════════════════════════════════
BODY_MATERIAL   = "orange"
BODY_TINT_ALPHA = 205

# 橙红机身的三个深浅（按 T 键切换）：(名字, 顶部, 中部, 底部)
ORANGE_VARIANTS = [
    ("亮橙红", (255, 116, 76), (255, 88, 50), (234, 58, 22)),
    ("更亮",   (255, 136, 100), (255, 106, 66), (243, 78, 40)),
    ("更浓",   (250, 100, 64), (236, 70, 38), (206, 46, 16)),
]


def _ink(alpha=235):
    """机身前景文字/图标的墨色：橙底用米白，浅色底用深灰。"""
    if BODY_MATERIAL == "orange":
        return QColor(255, 246, 232, alpha)
    return QColor(45, 50, 58, alpha)


# ════════════════════════════════════════════════════════════
#  LRC 解析器
# ════════════════════════════════════════════════════════════

class LrcParser:
    """解析 [mm:ss.xx] 格式的歌词文件，返回 (ms, text) 列表"""

    @staticmethod
    def load(filepath):
        lrc_path = Path(filepath).with_suffix('.lrc')
        if not lrc_path.exists():
            return []
        lines = []
        try:
            with open(lrc_path, encoding='utf-8', errors='ignore') as f:
                for raw in f:
                    raw = raw.strip()
                    # 匹配 [mm:ss.xx] 或 [mm:ss]
                    import re
                    for m in re.finditer(r'\[(\d+):(\d+)(?:[.:](\d+))?\]', raw):
                        mins  = int(m.group(1))
                        secs  = int(m.group(2))
                        frac  = int(m.group(3) or 0)
                        ms    = (mins * 60 + secs) * 1000 + frac * 10
                        text  = raw[m.end():].strip()
                        # 去掉剩余时间标签
                        text  = re.sub(r'\[\d+:\d+(?:[.:]\d+)?\]', '', text).strip()
                        if text:
                            lines.append((ms, text))
        except Exception:
            pass
        lines.sort(key=lambda x: x[0])
        return lines

    @staticmethod
    def current_line(lines, pos_ms):
        """返回当前播放位置对应的歌词行索引"""
        if not lines:
            return -1
        idx = 0
        for i, (ms, _) in enumerate(lines):
            if ms <= pos_ms:
                idx = i
            else:
                break
        return idx


# ════════════════════════════════════════════════════════════
#  频谱解码器
# ════════════════════════════════════════════════════════════

class SpectrumDecoder:
    def __init__(self, fft_size=1024, target_rate=22050):
        self._fft_size    = fft_size
        self._target_rate = target_rate
        self._pcm         = None
        self._sample_rate = 0
        self._total_samples = 0
        self._ready       = False
        self._current_file = None
        self._lock        = threading.Lock()
        self._window      = None
        self._bin_map     = None
        self._bin_counts  = None
        self._bar_count   = 0

    @property
    def ready(self): return self._ready

    def is_current(self, fp): return self._current_file == fp

    def reset(self):
        with self._lock:
            self._pcm = None; self._sample_rate = 0
            self._total_samples = 0; self._ready = False
            self._current_file = None
            self._window = self._bin_map = self._bin_counts = None
            self._bar_count = 0

    def load_async(self, fp):
        if self.is_current(fp) and self._ready: return
        self.reset()
        threading.Thread(target=self._load, args=(fp,), daemon=True).start()

    def _load(self, fp):
        try:
            audio = AudioSegment.from_file(fp)
            if audio.frame_rate > self._target_rate:
                audio = audio.set_frame_rate(self._target_rate)
            audio   = audio.set_channels(1)
            sr      = audio.frame_rate
            samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
            samples /= float(2 ** (audio.sample_width * 8 - 1))
            with self._lock:
                self._pcm = samples; self._sample_rate = sr
                self._total_samples = len(samples)
                self._current_file = fp; self._ready = True
                if self._window is None or len(self._window) != self._fft_size:
                    self._window = np.hanning(self._fft_size).astype(np.float32)
        except Exception as e:
            print(f"[Decoder] 失败: {fp} — {e}")

    def get_spectrum(self, pos_ms, bar_count):
        if not self._ready or self._pcm is None or bar_count < 1: return None
        if self._bin_map is None or self._bar_count != bar_count:
            self._build_bin_map(bar_count)
        sr    = self._sample_rate; total = self._total_samples; n = self._fft_size
        idx   = max(0, min(int(pos_ms / 1000.0 * sr), total - n))
        win   = (self._pcm[idx:idx+n] * self._window if idx+n <= total
                 else np.pad(self._pcm[idx:total] * self._window[:total-idx],
                             (0, n-(total-idx))))
        mag   = np.abs(rfft(win))
        sums  = np.bincount(self._bin_map, weights=mag, minlength=bar_count)
        with np.errstate(divide='ignore', invalid='ignore'):
            bars = sums / np.maximum(self._bin_counts, 1)
        bars  = np.sqrt(bars)
        mx    = bars.max()
        if mx > 0: bars /= mx
        return np.clip(bars, 0.05, 1.0).tolist()

    def get_waveform(self, pos_ms, n):
        if not self._ready or self._pcm is None: return None
        sr    = self._sample_rate; total = self._total_samples
        idx   = int(pos_ms / 1000.0 * sr)
        start = max(0, idx - n // 2); end = min(total, start + n)
        chunk = self._pcm[start:end]
        if len(chunk) < n:
            p = np.zeros(n, dtype=np.float32); p[:len(chunk)] = chunk; return p.tolist()
        return chunk.tolist()

    def get_bass_energy(self, pos_ms):
        if not self._ready or self._pcm is None: return 0.0
        sr    = self._sample_rate; total = self._total_samples; n = self._fft_size
        idx   = max(0, min(int(pos_ms / 1000.0 * sr), total - n))
        win   = (self._pcm[idx:idx+n] * self._window if idx+n <= total
                 else np.pad(self._pcm[idx:total] * self._window[:total-idx],
                             (0, n-(total-idx))))
        mag   = np.abs(rfft(win))
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        bass  = mag[freqs < 200]
        return float(bass.mean()) if len(bass) > 0 else 0.0

    def _build_bin_map(self, bar_count):
        sr     = self._sample_rate
        freqs  = np.fft.rfftfreq(self._fft_size, 1.0 / sr)
        n_bins = len(freqs)
        edges  = np.logspace(np.log10(30.0), np.log10(min(sr/2.0, 10000.0)), bar_count+1)
        bmap   = np.zeros(n_bins, dtype=np.int32)
        bcnt   = np.zeros(bar_count, dtype=np.int32)
        for bi in range(n_bins):
            b = max(0, min(int(np.searchsorted(edges, freqs[bi]))-1, bar_count-1))
            bmap[bi] = b; bcnt[b] += 1
        self._bin_map    = bmap
        self._bin_counts = np.maximum(bcnt, 1)
        self._bar_count  = bar_count


# ════════════════════════════════════════════════════════════
#  音频引擎
# ════════════════════════════════════════════════════════════

class AudioEngine:
    PLAY_ORDER  = 0   # 顺序
    PLAY_SINGLE = 1   # 单曲循环
    PLAY_RANDOM = 2   # 随机

    def __init__(self, parent=None):
        self._player  = QMediaPlayer(parent)
        self._audio   = QAudioOutput(parent)
        self._player.setAudioOutput(self._audio)
        self._audio.setVolume(0.8)
        self._decoder = SpectrumDecoder()
        self._playlist = []
        self._index    = -1
        self._playing  = False
        self._muted    = False
        self._play_mode = AudioEngine.PLAY_ORDER
        self._player.playbackStateChanged.connect(self._on_state)
        self._player.mediaStatusChanged.connect(self._on_media_status)
        self._auto_next_cb = None

    def _on_state(self, s):
        self._playing = (s == QMediaPlayer.PlaybackState.PlayingState)

    def _on_media_status(self, status):
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            if self._auto_next_cb: self._auto_next_cb()

    # ── 属性 ──
    @property
    def playing(self):       return self._playing
    @property
    def current_index(self): return self._index
    @property
    def playlist(self):      return self._playlist
    @property
    def decoder_ready(self): return self._decoder.ready
    @property
    def muted(self):         return self._muted
    @property
    def volume(self):        return self._audio.volume()
    @property
    def play_mode(self):     return self._play_mode

    def position(self):  return self._player.position()
    def duration(self):  return self._player.duration()
    def seek(self, ms):  self._player.setPosition(ms)

    def set_volume(self, v):
        self._audio.setVolume(max(0.0, min(1.0, v)))

    def toggle_mute(self):
        self._muted = not self._muted
        self._audio.setMuted(self._muted)

    def cycle_play_mode(self):
        self._play_mode = (self._play_mode + 1) % 3

    def get_spectrum(self, pos, n):   return self._decoder.get_spectrum(pos, n)
    def get_bass_energy(self, pos):   return self._decoder.get_bass_energy(pos)

    def load_folder(self, folder):
        exts = {'.mp3','.flac','.wav','.ogg','.m4a','.aac'}
        self._playlist = sorted(str(f) for ext in exts
                                for f in Path(folder).rglob(f'*{ext}'))
        return len(self._playlist)

    def play_index(self, idx):
        if 0 <= idx < len(self._playlist):
            path = self._playlist[idx]
            self._player.setSource(QUrl.fromLocalFile(path))
            self._player.play()
            self._playing = True; self._index = idx
            if not self._decoder.is_current(path):
                self._decoder.load_async(path)
            return True
        return False

    def toggle(self):
        if self._playing: self._player.pause()
        else:             self._player.play()

    def stop(self):
        self._player.stop(); self._playing = False

    def next(self):
        if not self._playlist: return False
        if self._play_mode == AudioEngine.PLAY_SINGLE:
            return self.play_index(self._index)
        elif self._play_mode == AudioEngine.PLAY_RANDOM:
            idx = random.randint(0, len(self._playlist)-1)
            return self.play_index(idx)
        else:
            return self.play_index((self._index + 1) % len(self._playlist))

    def prev(self):
        if not self._playlist: return False
        if self._play_mode == AudioEngine.PLAY_RANDOM:
            idx = random.randint(0, len(self._playlist)-1)
            return self.play_index(idx)
        return self.play_index((self._index - 1) % len(self._playlist))

    def cleanup(self): self._decoder.reset()

    @staticmethod
    def get_metadata(fp):
        meta = {'title': Path(fp).stem, 'artist': 'Unknown', 'path': fp, 'cover': None}
        try:
            tag = MutagenFile(fp, easy=False)
            if tag is None: return meta
            for k in ('TIT2', '\xa9nam'):
                if k in tag: meta['title'] = str(tag[k]); break
            for k in ('TPE1', '\xa9ART'):
                if k in tag: meta['artist'] = str(tag[k]); break
            for k, v in tag.items():
                if 'APIC' in k or k in ('covr',):
                    data = v.data if hasattr(v,'data') else (v[0] if isinstance(v,list) else None)
                    if data:
                        img = QImage.fromData(bytes(data))
                        if not img.isNull():
                            meta['cover'] = QPixmap.fromImage(img)
                    break
        except Exception:
            pass
        return meta


# ════════════════════════════════════════════════════════════
#  磁带播放器主控件
# ════════════════════════════════════════════════════════════

class CassettePlayer(QWidget):

    def __init__(self):
        super().__init__()
        self.audio = AudioEngine(self)
        self.audio._auto_next_cb = self._auto_next

        self._settings = QSettings("CassettePlayer", "CassettePlayer")
        # 机身的"实"度：越大越实、壁纸越淡（按 T 键循环切换并记住）
        self._body_tint = int(self._settings.value("body_tint", BODY_TINT_ALPHA))
        self._orange_idx = int(self._settings.value("orange_idx", 0))
        # 本版固定为橙红机身：不吃 body_material 的历史持久化，
        # 免得旧配置（wallpaper/solid）把默认外观顶掉；运行时按 B 仍可临时切换。

        # ── 可视化 ──
        self._viz_style       = int(self._settings.value("viz_style", 0))

        # ── 频谱柱 ──
        self._bar_count   = 60
        self._bars        = [0.05] * self._bar_count
        self._bar_targets = [0.05] * self._bar_count
        self._particles   = []
        self._bar_frame   = 0
        self._hue_offset  = 0.0

        # ── 磁带轮（变径 + 差速 + 节拍）──
        self._left_angle   = 0.0
        self._right_angle  = 0.0
        self._reel_speed   = 1.0    # 速度倍率（过渡动画用）
        self._beat_boost   = 0.0
        self._prev_bass    = 0.0
        self._beat_cooldown = 0

        # ── 磁带观察窗跳动音符 ──
        self._tape_notes = []   # [{x, y, vy, life, ch, sz}]

        # ── 暂停松弛动画 ──
        # 0.0 = 正常绷紧，1.0 = 完全松弛
        self._slack        = 0.0

        # ── 歌曲切换过渡动画 ──
        # _transition > 0 表示正在过渡，值从 TRANS_FRAMES 递减到 0
        self._TRANS_FRAMES  = 14
        self._transition    = 0
        self._title_slide_x = 0.0   # 标题滑入偏移量（像素）

        # ── 磁头 LED 呼吸 ──
        self._led_phase    = 0.0    # 0~2π，呼吸相位

        # ── 进度条拖拽气泡 ──
        self._seek_bubble_x = None  # 拖拽中的 x 坐标
        self._seek_bubble_t = None  # 对应时间 ms

        # ── 播放模式（从设置恢复）──
        mode = int(self._settings.value("play_mode", 0))
        self.audio._play_mode = mode

        # ── 播放列表侧边栏 ──
        self._sidebar_open   = False
        self._sidebar_frac   = 0.0   # 0.0=关闭，1.0=完全展开
        self._sidebar_hover  = -1    # 鼠标悬停的列表项索引

        # ── 歌词 ──
        self._lrc_lines = []   # [(ms, text), ...]
        self._lrc_idx   = -1   # 当前行

        # ── 音量条拖拽 ──
        self._vol_dragging = False
        self._vol_bar_rect = None

        # ── 拖拽 / 缩放 ──
        self._drag_start    = None
        self._resize_corner = None
        self._seeking       = False

        # ── 机身底图（窗口背后的桌面像素，用于"透出壁纸"的不透明机身）──
        self._backdrop      = None
        self._backdrop_t    = 0.0
        self._backdrop_pos  = None

        # ── 歌曲信息 ──
        self._track_title  = "未播放"
        self._track_artist = "请打开音乐文件夹"
        self._cover_pixmap = None

        # ── 帧率自适应 ──
        self._tick_interval  = 30    # ms，动态调整
        self._tick_slow_count = 0    # 连续慢帧计数

        # ── 频谱可视化方法表（预建，避免每帧创建列表）──
        self._viz_methods = [
            self._draw_bars, self._draw_radar, self._draw_waveform,
            self._draw_mirror, self._draw_particles, self._draw_pulse,
            self._draw_tape_ripple,
        ]

        # ── 动画定时器 ──
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start(self._tick_interval)

        self._setup_ui()
        self._restore_state()

    def _setup_ui(self):
        self.setMinimumSize(500, 320)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setStyleSheet("background: transparent;")
        self._btn_play_text = "▶"
        self._btn_regions   = []
        self._btn_hover     = -1

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refresh_backdrop(force=True)

    def moveEvent(self, e):
        super().moveEvent(e)
        # CassettePlayer 本身不动，窗口移动由 MainWindow.moveEvent 负责刷新底图

    # ════════════════════════════════════════════════════════
    #  机身底图：抓窗口背后的桌面像素
    # ════════════════════════════════════════════════════════

    def _refresh_backdrop(self, force=False):
        """抓一张"窗口背后（不含本窗口）"的桌面像素，画进机身当底。

        为什么要烤进机身：柱子的主体 alpha=240、光晕 alpha=80/30，都是
        半透明像素。机身底若透明，这些半透明像素就会让 WindowServer
        每帧和背后内容重新混合——上一帧的柱子就藏在这些半透明里，
        表现为形状和柱子一模一样的双影/残影。
        先落一层不透明底，柱子的半透明像素叠上去后 alpha 仍是 255，
        整个机身零半透明像素，合成器没有可混合的东西，残影无从产生。
        同时壁纸是真实像素，清晰，不糊。
        """
        now = time.monotonic()
        if not force and now - self._backdrop_t < 0.10:
            return
        self._backdrop_t = now
        try:
            if not self.isVisible() or self.width() < 60 or self.height() < 60:
                return
            import objc, Quartz
            from ctypes import c_void_p
            from AppKit import NSBitmapImageRep

            w, h = self.width(), self.height()
            s  = w / 680.0
            mg = int(18 * s)
            bw, bh = w - mg * 2, h - mg * 2
            nsv = objc.objc_object(c_void_p=int(self.winId()))
            nsw = nsv.window()
            if nsw is None:
                return
            gp = self.mapToGlobal(self.rect().topLeft())
            img = Quartz.CGWindowListCreateImage(
                Quartz.CGRectMake(gp.x() + mg, gp.y() + mg, bw, bh),
                Quartz.kCGWindowListOptionOnScreenBelowWindow, nsw.windowNumber(),
                Quartz.kCGWindowImageBoundsIgnoreFraming |
                Quartz.kCGWindowImageBestResolution)
            if img is None:
                return
            rep = NSBitmapImageRep.alloc().initWithCGImage_(img)
            png = rep.representationUsingType_properties_(4, None)   # NSPNG
            q = QImage.fromData(bytes(png)) if png is not None else None
            if q is not None and not q.isNull():
                self._backdrop = q
                self._backdrop_pos = (gp.x(), gp.y(), w, h)
        except Exception:
            # 抓不到就退化成纯色机身，绝不因为底图失败而影响播放
            pass

    # 机身"实"度预设：数字是盖在壁纸上的雾的 alpha，越大越实
    _TINT_STEPS = [(235, "纯色感·最清晰"), (205, "很实·壁纸很淡"),
                   (178, "中等"), (145, "偏透"), (108, "很透·壁纸明显")]

    def _cycle_body_tint(self):
        """按 T：橙色机身循环深浅；其它材质循环透明度。都会记住选择。"""
        if BODY_MATERIAL == "orange":
            self._orange_idx = (self._orange_idx + 1) % len(ORANGE_VARIANTS)
            self._settings.setValue("orange_idx", self._orange_idx)
            print(f"[机身] {ORANGE_VARIANTS[self._orange_idx][0]}", flush=True)
            self.update()
            return
        vals = [v for v, _ in self._TINT_STEPS]
        try:
            i = vals.index(self._body_tint)
        except ValueError:
            i = -1
        i = (i + 1) % len(vals)
        self._body_tint = vals[i]
        self._settings.setValue("body_tint", self._body_tint)
        print(f"[机身] {self._TINT_STEPS[i][1]}  (tint={self._body_tint})", flush=True)
        self.update()

    def _cycle_body_material(self):
        """按 B：三种机身循环切换，并记住选择。

        orange    —— 亮橙红实色（不透明，锐利）
        wallpaper —— 透出壁纸（把桌面像素烤进机身，内部仍不透明）
        solid     —— 浅灰纯色
        """
        order = ["orange", "wallpaper", "solid"]
        names = {"orange": "橙红实色", "wallpaper": "透明壁纸", "solid": "浅灰实色"}
        cur = globals().get("BODY_MATERIAL", "orange")
        i = order.index(cur) if cur in order else 0
        nxt = order[(i + 1) % len(order)]
        globals()["BODY_MATERIAL"] = nxt
        self._settings.setValue("body_material", nxt)
        if nxt == "wallpaper":
            self._refresh_backdrop(force=True)   # 立刻抓一次当前桌面
        print(f"[机身] {names[nxt]}", flush=True)
        self.update()

    def repaint_clean(self):
        """窗口失焦后重新激活时调用：立刻用当前帧整幅覆写。
        macOS 切走窗口时可能缓存了含旧效果的画面，切回来若动画定时器
        恰好被节流，就会短暂显示缓存的旧帧（残影）。这里主动 repaint 一次，
        用 Source 覆写强制刷新为当前状态。"""
        self.repaint()

    def _reel_center_y(self):
        w  = self.width(); s = w / 680
        mg = int(18 * s)
        ly = mg + int(8 * s); lh = int(68 * s)
        wh = int(78 * s); wb = int(6 * s); ps = int(14 * s)
        cb = self.height() - mg
        ct = cb - wb - wh - ps
        return ly + lh + (ct - ly - lh) // 2

    # ════════════════════════════════════════════════════════
    #  动画循环（帧率自适应）
    # ════════════════════════════════════════════════════════

    def _tick(self):
        t0 = time.perf_counter()

        playing = self.audio.playing
        pos     = self.audio.position()
        dur     = self.audio.duration()
        frac    = pos / max(dur, 1)

        # ── 暂停松弛动画 ──
        if playing:
            self._slack = max(0.0, self._slack - 0.05)  # 快速绷紧
        else:
            self._slack = min(1.0, self._slack + 0.025)  # 缓慢松弛

        # ── 过渡动画（歌曲切换快进效果）──
        in_transition = self._transition > 0
        if in_transition:
            self._transition -= 1
            self._reel_speed = 8.0   # 高速旋转
            t_frac = 1.0 - self._transition / self._TRANS_FRAMES
            self._title_slide_x = (1.0 - t_frac) * self.width() * 0.25
        else:
            self._reel_speed = max(1.0, self._reel_speed * 0.85)
            self._title_slide_x = max(0.0, self._title_slide_x - 4)

        # ── 磁带轮旋转 ──
        if playing or in_transition:
            base   = 3.0 * self._reel_speed
            l_spd  = base * (1.0 - frac * 0.55)
            r_spd  = base * (1.0 + frac * 0.55)

            # 节拍抖动
            bass = 0.0
            if self.audio.decoder_ready:
                bass = self.audio.get_bass_energy(pos)
            if bass > self._prev_bass * 1.4 and bass > 0.15 and self._beat_cooldown == 0:
                self._beat_boost    = min(bass * 12, 8.0)
                self._beat_cooldown = 8
            if self._beat_cooldown > 0: self._beat_cooldown -= 1
            self._prev_bass = bass

            # ── 磁带音符粒子：沿贝塞尔弧线从左蹦跳到右 ──
            note_chars = ['♪', '♫', '♩', '♬']
            for note in self._tape_notes:
                note['x']    += note['vx']
                note['phase'] += 0.18
                note['life']  -= 0.006
            self._tape_notes = [n for n in self._tape_notes
                                if n['life'] > 0 and n['x'] < 1.05]
            # 节拍强拍时生成
            if self._beat_boost > 1.5 and len(self._tape_notes) < 15:
                for _ in range(random.randint(2, 4)):
                    self._tape_notes.append({
                        'x': random.uniform(0.0, 0.08),
                        'vx': random.uniform(0.012, 0.030),
                        'phase': random.uniform(0, 2*math.pi),
                        'amp':  random.uniform(0.4, 1.1),
                        'life': random.uniform(0.9, 1.0),
                        'ch': random.choice(note_chars),
                        'color_idx': random.randint(0, 11),
                        'base_frac': random.uniform(0.15, 0.85),
                    })
            # 播放中偶尔自然生成
            if playing and self._bar_frame % 14 == 0 and len(self._tape_notes) < 8:
                self._tape_notes.append({
                    'x': random.uniform(0.0, 0.05),
                    'vx': random.uniform(0.008, 0.020),
                    'phase': random.uniform(0, 2*math.pi),
                    'amp':  random.uniform(0.3, 0.9),
                    'life': random.uniform(0.5, 0.8),
                    'ch': random.choice(note_chars),
                    'color_idx': random.randint(0, 11),
                    'base_frac': random.uniform(0.1, 0.9),
                })

            boost = self._beat_boost
            self._beat_boost *= 0.6

            self._left_angle  = (self._left_angle  + l_spd + boost) % 360
            self._right_angle = (self._right_angle + r_spd + boost) % 360
        else:
            # 暂停：轮速逐渐衰减
            self._reel_speed = max(0.0, self._reel_speed * 0.88)

        # ── 频谱 ──
        if playing:
            self._bar_frame += 1
            if self.audio.decoder_ready:
                spec = self.audio.get_spectrum(pos, self._bar_count)
                if spec:
                    for i in range(self._bar_count): self._bar_targets[i] = spec[i]
                else:
                    self._random_bars()
            else:
                if self._bar_frame % 4 == 0: self._random_bars()
        else:
            for i in range(self._bar_count): self._bar_targets[i] = 0.05

        for i in range(self._bar_count):
            self._bars[i] += (self._bar_targets[i] - self._bars[i]) * 0.18

        self._hue_offset = (self._hue_offset + 0.003) % 1.0

        # ── LED 呼吸相位 ──
        self._led_phase = (self._led_phase + 0.12) % (2 * math.pi)

        # ── 歌词更新 ──
        if self._lrc_lines:
            self._lrc_idx = LrcParser.current_line(self._lrc_lines, pos)

        # ── 侧边栏动画 ──
        target_frac = 1.0 if self._sidebar_open else 0.0
        self._sidebar_frac += (target_frac - self._sidebar_frac) * 0.18

        # ── 壁纸底图定期刷新（桌面内容会变；拖动/缩放由事件即时刷新）──
        if BODY_MATERIAL == "wallpaper" and time.monotonic() - self._backdrop_t > 1.2:
            self._refresh_backdrop()

        # 用 repaint() 代替 update()：同步全量绘制，绕过 Qt 脏区域合并。
        # update() 在 resize 期间会被合并为部分区域更新，导致旧帧像素残留（残影）。
        self.repaint()

        # ── 帧率自适应 ──
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if elapsed_ms > self._tick_interval * 0.8:
            self._tick_slow_count += 1
            if self._tick_slow_count >= 5:
                new_interval = min(50, self._tick_interval + 5)
                if new_interval != self._tick_interval:
                    self._tick_interval = new_interval
                    self._anim_timer.setInterval(new_interval)
                self._tick_slow_count = 0
        else:
            self._tick_slow_count = 0
            if self._tick_interval > 30:
                self._tick_interval = max(30, self._tick_interval - 1)
                self._anim_timer.setInterval(self._tick_interval)

    def _random_bars(self):
        n = self._bar_count
        for i in range(0, n, 3):
            self._bar_targets[i]              = random.uniform(0.2,  1.0)
            self._bar_targets[min(i+1, n-1)]  = random.uniform(0.12, 0.65)
            self._bar_targets[min(i+2, n-1)]  = random.uniform(0.05, 0.35)

    # ════════════════════════════════════════════════════════
    #  paintEvent
    # ════════════════════════════════════════════════════════

    def paintEvent(self, event):
        """离屏 QImage（纯 CPU 内存）→ CompositionMode_Source 整幅覆写。

        macOS 上 QPixmap 由 IOSurface 支持，半透明像素会在其中跨帧累积，
        形成上一帧残影。QImage 是纯内存、每帧全新，不参与任何 GPU 合成
        缓存；画完再用 Source 一次性覆写到窗口，杜绝残影。"""
        w, h = self.width(), self.height()
        s    = w / 680
        mg   = int(18 * s)
        cb   = h - mg
        bw   = w - mg * 2
        bh   = h - mg * 2

        pix = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        pix.fill(Qt.GlobalColor.transparent)

        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        body = QPainterPath()
        body.addRoundedRect(QRectF(mg, mg, bw, bh), 22, 22)

        # 机身底不在此处绘制——由 MainWindow 插入的 AppKit NSVisualEffectView
        # （毛玻璃）+ 深色 overlay 在 Qt backing store 之下提供。透明完全由
        # WindowServer 合成，Qt 层只画不透明前景，从根本上杜绝半透明像素累积
        # 造成的切换残影。这里只保留机身边框描边。
        p.setPen(QPen(QColor(170, 180, 200, 150), 2)); p.drawPath(body)

        p2 = QPainterPath()
        p2.addRoundedRect(QRectF(mg + 3, mg + 3, bw - 6, bh - 6), 20, 20)
        p.setPen(QPen(QColor(255, 255, 255, 30), 1)); p.drawPath(p2)

        p.save()
        p.setClipPath(body)

        # ── 机身底：把"窗口背后的桌面"烤进机身，机身内部全不透明 ──
        # 这是解决双影的关键，不是又一个补丁：
        #   柱子是用 alpha=240 的主体 + alpha=80/30 的光晕画的，这些像素本身
        #   是半透明的。机身底若是透明的，它们就以半透明状态进入窗口，而
        #   WindowServer 每帧都要把半透明像素和"背后内容"重新混合——半透明
        #   像素正是上一帧能藏身的地方，残影形状也就正好是柱子的形状。
        #   把真实桌面像素先画成**不透明**底（alpha=255），柱子的 240/80/30
        #   叠在它上面后 alpha 仍是 255，整个机身没有一个半透明像素，
        #   合成器没有可混合的东西，残影从结构上不可能出现。
        #   视觉上壁纸照样透出来，而且是清晰的原像素，不是模糊的毛玻璃。
        if BODY_MATERIAL == "orange":
            # 亮橙红机身：实色、不透明。机身内每个像素 alpha=255，
            # WindowServer 没有半透明像素可混合 → 残影在结构上不可能出现。
            c0, c1, c2 = ORANGE_VARIANTS[self._orange_idx][1:]
            body_grad = QLinearGradient(0, mg, 0, cb)
            body_grad.setColorAt(0.00, QColor(c0[0], c0[1], c0[2], 255))
            body_grad.setColorAt(0.45, QColor(c1[0], c1[1], c1[2], 255))
            body_grad.setColorAt(1.00, QColor(c2[0], c2[1], c2[2], 255))
            p.fillPath(body, body_grad)
        elif BODY_MATERIAL == "solid":
            body_grad = QLinearGradient(0, mg, 0, cb)
            body_grad.setColorAt(0.0, QColor(247, 248, 251, 255))
            body_grad.setColorAt(0.6, QColor(238, 240, 245, 255))
            body_grad.setColorAt(1.0, QColor(226, 229, 236, 255))
            p.fillPath(body, body_grad)
        else:
            if self._backdrop is None:
                self._refresh_backdrop(force=True)
            if self._backdrop is not None:
                p.drawImage(QRectF(mg, mg, bw, bh), self._backdrop)
            else:
                p.fillPath(body, QColor(238, 240, 245, 255))
            # 极薄一层雾：压住壁纸存在感，前景文字和柱子保持清晰（不模糊）
            p.fillPath(body, QColor(245, 247, 251, self._body_tint))
        p.setPen(Qt.PenStyle.NoPen)

        self._draw_bevels(p, mg, cb, bw, bh, s)
        self._draw_texture(p, mg, cb, bw, bh, s)
        self._draw_label(p, w, h, s, mg, cb)
        self._draw_lyrics(p, w, h, s, mg)

        reel_r  = int(44 * s)
        reel_y  = self._reel_center_y()
        reel_sp = int(170 * s)
        r1x     = w // 2 - reel_sp
        r2x     = w // 2 + reel_sp
        pos_frac = self.audio.position() / max(self.audio.duration(), 1)
        l_r = int(reel_r * (1.0 - pos_frac * 0.42))
        r_r = int(reel_r * (0.58 + pos_frac * 0.42))

        self._draw_tape_window(p, w, reel_y, reel_r, reel_sp, s, pos_frac)
        self._draw_reel(p, r1x, reel_y, l_r, self._left_angle)
        self._draw_reel(p, r2x, reel_y, r_r, self._right_angle)
        self._draw_led(p, s)
        self._draw_buttons(p, w, reel_y, reel_sp, s)
        self._draw_play_mode(p, w, s)
        self._draw_screws(p, w, mg, cb, s)
        self._draw_volume_bar(p, w, mg, bh, s)

        wsx = r1x - reel_r; wex = r2x + reel_r
        wtw = wex - wsx; wh_ = int(78 * s); wbo = int(6 * s)
        base_y = cb - wbo
        self._draw_progress(p, wsx, wex, wtw, base_y, wh_, s, cb)
        self._draw_spectrum(p, wsx, wex, base_y, wh_, s)

        if self._sidebar_frac > 0.01:
            self._draw_sidebar(p, w, h, s)

        p.restore()
        p.end()

        # ── 整幅覆写：只用 Source，不用 Clear ──
        # macOS 上窗口 backing store 是 IOSurface。Clear 把像素写成 alpha=0，
        # CoreAnimation 会把这些像素当"透明、跳过合成"，于是旧帧像素留在
        # 合成结果里 = 残影。Source 则是把 QImage 的每个像素（含 alpha=0 的
        # 透明区）原样替换上去，不依赖 GPU 的透明跳过逻辑，因此不会残留。
        real = QPainter(self)
        real.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        real.drawImage(0, 0, pix)
        real.end()

    # ──────────────────────────────────────────────────────────
    #  机身四边斜面高光/阴影
    # ──────────────────────────────────────────────────────────

    def _draw_bevels(self, p, mg, cb, bw, bh, s):
        e = int(5 * s)
        tg = QLinearGradient(0, mg, 0, mg+e)
        tg.setColorAt(0, QColor(255,255,255,55)); tg.setColorAt(1, QColor(255,255,255,0))
        tp = QPainterPath(); tp.addRoundedRect(QRectF(mg, mg, bw, e), 20, 20)
        p.fillPath(tp, tg)
        bg = QLinearGradient(0, cb-e, 0, cb)
        bg.setColorAt(0, QColor(0,0,0,0)); bg.setColorAt(1, QColor(0,0,0,45))
        bp = QPainterPath(); bp.addRoundedRect(QRectF(mg, cb-e, bw, e), 0, 0)
        p.fillPath(bp, bg)
        lg = QLinearGradient(mg, 0, mg+e, 0)
        lg.setColorAt(0, QColor(255,255,255,40)); lg.setColorAt(1, QColor(255,255,255,0))
        p.fillRect(QRectF(mg, mg+e, e, bh-e*2), lg)
        rg = QLinearGradient(mg+bw-e, 0, mg+bw, 0)
        rg.setColorAt(0, QColor(0,0,0,0)); rg.setColorAt(1, QColor(0,0,0,35))
        p.fillRect(QRectF(mg+bw-e, mg+e, e, bh-e*2), rg)

    # ──────────────────────────────────────────────────────────
    #  磨砂纹理（细点噪声）
    # ──────────────────────────────────────────────────────────

    def _draw_texture(self, p, mg, cb, bw, bh, s):
        """在机身上叠加稀疏点噪声，模拟磨砂塑料质感"""
        p.setPen(Qt.PenStyle.NoPen)
        # 用固定种子确保噪声稳定（不随帧变化闪烁）
        rng = random.Random(42)
        step = max(4, int(5 / s))
        dot_alpha = 12
        for dx in range(0, int(bw), step):
            for dy in range(0, int(bh), step):
                if rng.random() > 0.35: continue
                x = mg + dx + rng.randint(0, step-1)
                y = mg + dy + rng.randint(0, step-1)
                # 确保在圆角机身内（粗略过滤角落）
                if x < mg+22 and y < mg+22: continue
                if x > mg+bw-22 and y < mg+22: continue
                brightness = rng.randint(180, 255)
                p.setBrush(QColor(brightness, brightness, brightness, dot_alpha))
                p.drawEllipse(QPointF(x, y), 0.8, 0.8)

    # ──────────────────────────────────────────────────────────
    #  标签区
    # ──────────────────────────────────────────────────────────

    def _draw_label(self, p, w, h, s, mg, cb):
        label_y = mg + int(10*s); label_h = int(64*s)
        slant   = int(10*s)
        tl_x = mg + int(26*s);  tr_x = w - mg - int(26*s)
        bl_x = tl_x + slant;    br_x = tr_x - slant
        top_y = label_y; bot_y = label_y + label_h; cr = int(8*s)

        def trap(tlx, trx, blx, brx, ty, by, r):
            pp = QPainterPath()
            pp.moveTo(tlx+r, ty); pp.lineTo(trx-r, ty)
            pp.arcTo(trx-2*r, ty, 2*r, 2*r, 90, -90)
            pp.lineTo(brx, by-r)
            pp.arcTo(brx-2*r, by-2*r, 2*r, 2*r, 0, -90)
            pp.lineTo(blx+r, by)
            pp.arcTo(blx, by-2*r, 2*r, 2*r, 270, -90)
            pp.lineTo(tlx, ty+r)
            pp.arcTo(tlx, ty, 2*r, 2*r, 180, -90)
            pp.closeSubpath(); return pp

        p.fillPath(trap(tl_x+int(2*s), tr_x-int(2*s), bl_x, br_x,
                        top_y+int(3*s), bot_y+int(4*s), cr), QColor(0,0,0,40))
        lp = trap(tl_x, tr_x, bl_x, br_x, top_y, bot_y, cr)
        p.fillPath(lp, QColor(255, 244, 226, 246) if BODY_MATERIAL == 'orange'
                    else QColor(72, 64, 50, 160))
        p.setPen(QPen(QColor(198,158,116,120) if BODY_MATERIAL == 'orange'
                      else QColor(180,170,140,90), 1)); p.drawPath(lp)
        p.fillPath(trap(tl_x+int(2*s), tr_x-int(2*s), bl_x+int(4*s), br_x-int(4*s),
                        top_y+int(1*s), top_y+int(8*s), int(5*s)), QColor(255,255,255,35))
        gg = QLinearGradient(0, top_y, 0, bot_y)
        gg.setColorAt(0, QColor(255,255,255,100)); gg.setColorAt(0.3, QColor(255,255,255,30))
        gg.setColorAt(1, QColor(255,255,255,0))
        p.fillPath(trap(tl_x, tr_x, bl_x, br_x, top_y, bot_y, cr), gg)

        # 装饰横线
        p.setPen(QPen(QColor(178,136,98,70) if BODY_MATERIAL == 'orange'
                      else QColor(200,190,160,50), max(1,int(s))))
        for i in range(2):
            ly = top_y + int(22*s) + i*int(20*s)
            p.drawLine(int(bl_x+int(16*s)), ly, int(br_x-int(16*s)), ly)

        # 固定孔
        hole_r = int(4*s)
        for hx in (tl_x+int(14*s), tr_x-int(14*s)):
            hy = top_y + label_h//2
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(30,25,18,180)); p.drawEllipse(QPointF(hx,hy), hole_r, hole_r)
            p.setBrush(QColor(120,110,90,60)); p.drawEllipse(QPointF(hx-1,hy-1), hole_r-1, hole_r-1)

        # TYPE II / C-60
        p.setFont(QFont("Consolas", max(7, int(8*s))))
        p.setPen(QColor(158,120,86,175) if BODY_MATERIAL == 'orange' else QColor(200,190,160,60))
        p.drawText(QRectF(bl_x+int(20*s), bot_y-int(16*s), int(60*s), int(13*s)),
                   Qt.AlignmentFlag.AlignLeft, "TYPE Ⅱ  C-60")

        # 封面
        cs = int(label_h * 0.80)
        cx0 = tl_x + int(18*s); cy0 = top_y + (label_h - cs)//2
        if self._cover_pixmap and not self._cover_pixmap.isNull():
            sc = self._cover_pixmap.scaled(cs, cs,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation)
            clip = QPainterPath(); clip.addRoundedRect(QRectF(cx0,cy0,cs,cs), 5, 5)
            p.save(); p.setClipPath(clip)
            p.drawPixmap(cx0, cy0, cs, cs, sc); p.restore()
            p.setPen(QPen(QColor(255,255,255,40),1)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(cx0,cy0,cs,cs), 5, 5)
        else:
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(200,168,132,110) if BODY_MATERIAL == 'orange'
                                                 else QColor(100,90,70,60))
            p.drawRoundedRect(QRectF(cx0,cy0,cs,cs), 5, 5)
            p.setPen(QColor(150,112,78,140) if BODY_MATERIAL == 'orange' else QColor(150,140,120,80))
            p.setFont(QFont("Segoe UI Emoji", max(10,int(16*s))))
            p.drawText(QRectF(cx0,cy0,cs,cs), Qt.AlignmentFlag.AlignCenter, "♫")

        # 歌名 / 艺术家（过渡时从右侧滑入）
        tx0 = cx0 + cs + int(8*s) + self._title_slide_x
        tw  = br_x - int(16*s) - tx0
        tf  = QFont("Microsoft YaHei", max(11, int(15*s))); tf.setBold(True)
        p.setFont(tf); p.setPen(QColor(76, 52, 30, 245) if BODY_MATERIAL == 'orange'
                                else QColor(240,235,220,220))
        p.save(); p.setClipRect(QRectF(cx0+cs+int(4*s), top_y, tr_x-cx0-cs-int(4*s), label_h))
        p.drawText(QRectF(tx0, top_y+int(6*s), tw, int(22*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter, self._track_title)
        af = QFont("Microsoft YaHei", max(9, int(12*s)))
        p.setFont(af); p.setPen(QColor(120, 90, 60, 215) if BODY_MATERIAL == 'orange'
                                else QColor(200,190,170,180))
        p.drawText(QRectF(tx0, top_y+int(30*s), tw, int(20*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter, self._track_artist)
        p.restore()

    # ──────────────────────────────────────────────────────────
    #  歌词显示
    # ──────────────────────────────────────────────────────────

    def _draw_lyrics(self, p, w, h, s, mg):
        if not self._lrc_lines or self._lrc_idx < 0:
            return
        reel_y  = self._reel_center_y()
        lyr_y   = mg + int(78*s) + int(4*s)   # 标签区下方
        lyr_h   = reel_y - lyr_y - int(8*s)
        if lyr_h < int(14*s): return

        lines_to_show = 3  # 上一行、当前行、下一行
        line_h = lyr_h / lines_to_show
        center_offset = 1  # 中间那行是当前行

        p.save()
        p.setClipRect(QRectF(mg + int(30*s), lyr_y, w - mg*2 - int(60*s), lyr_h))
        for offset in range(-1, 2):
            idx = self._lrc_idx + offset
            if idx < 0 or idx >= len(self._lrc_lines): continue
            _, text = self._lrc_lines[idx]
            ly = lyr_y + (offset + center_offset) * line_h + line_h/2
            if offset == 0:
                # 当前行：高亮
                font_sz = max(9, int(13*s)); fnt = QFont("Microsoft YaHei", font_sz)
                fnt.setBold(True); p.setFont(fnt)
                p.setPen(QColor(255, 250, 240, 235) if BODY_MATERIAL == 'orange' else QColor(240, 220, 160, 220))
            else:
                font_sz = max(8, int(11*s)); p.setFont(QFont("Microsoft YaHei", font_sz))
                alpha   = 80 if abs(offset) == 2 else 120
                p.setPen(_ink(alpha) if BODY_MATERIAL == 'orange' else QColor(200, 190, 160, alpha))
            p.drawText(QRectF(mg+int(30*s), ly - line_h/2, w-mg*2-int(60*s), line_h),
                       Qt.AlignmentFlag.AlignCenter|Qt.AlignmentFlag.AlignVCenter, text)
        p.restore()

    # ──────────────────────────────────────────────────────────
    #  磁带观察窗（贝塞尔带体弧线 + 变径 + 松弛）
    # ──────────────────────────────────────────────────────────

    def _draw_tape_window(self, p, w, reel_y, reel_r, reel_sp, s, pos_frac):
        r1x = w // 2 - reel_sp; r2x = w // 2 + reel_sp
        win_l = r1x + int(reel_r * 0.6); win_r = r2x - int(reel_r * 0.6)
        win_t = reel_y - int(reel_r * 0.55); win_b = reel_y + int(reel_r * 0.55)
        win_w = win_r - win_l; win_h = win_b - win_t

        wp = QPainterPath()
        wp.addRoundedRect(QRectF(win_l, win_t, win_w, win_h), int(8*s), int(8*s))
        p.setPen(Qt.PenStyle.NoPen); p.fillPath(wp, QColor(15,12,8,200))

        p.setPen(QPen(QColor(255,255,255,25),1))
        p.drawLine(int(win_l+8*s), int(win_t+2), int(win_r-8*s), int(win_t+2))
        p.setPen(QPen(QColor(0,0,0,60),1))
        p.drawLine(int(win_l+8*s), int(win_b-2), int(win_r-8*s), int(win_b-2))

        # 带体：贝塞尔弧线（张力 → 松弛由 _slack 控制）
        tape_colors = [
            QColor(90, 55, 25, 220), QColor(110, 70, 35, 180),
            QColor(75, 45, 18, 200), QColor(130, 85, 45, 140),
            QColor(85, 50, 20, 210),
        ]
        n_lines = 5
        gap = win_h / (n_lines + 1)
        pad = int(4*s)

        # 随进度偏移：带子在窗口内向右靠拢（右轮卷入变多）
        x_shift = int(pos_frac * win_w * 0.12)

        for i, tc in enumerate(tape_colors):
            ly      = win_t + gap * (i + 1)
            lw      = max(1.0, 2.0 * s)
            # 松弛时控制点向下弯曲
            sag     = self._slack * int(reel_r * 0.18)
            x0      = win_l + pad + x_shift
            x1      = win_r - pad + x_shift
            ctrl_y  = ly + sag   # 弧线顶点下移

            path = QPainterPath()
            path.moveTo(x0, ly)
            path.quadTo((x0+x1)/2, ctrl_y, x1, ly)

            p.setPen(QPen(tc, lw)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            # 高光
            p.setPen(QPen(QColor(200,160,100,35), max(1,int(s*0.8))))
            hl = QPainterPath()
            hl.moveTo(x0, ly - lw/2)
            hl.quadTo((x0+x1)/2, ctrl_y - lw/2, x1, ly - lw/2)
            p.drawPath(hl)

        # 跳动音符 — 沿贝塞尔弧线蹦跳，从左侧飘到右侧，散布整个窗口
        if self._tape_notes:
            nf = QFont("Segoe UI Symbol", max(9, int(12*s)))
            x0_arc   = win_l + pad + x_shift
            x1_arc   = win_r - pad + x_shift
            for note in self._tape_notes:
                nx  = win_l + note['x'] * win_w
                # 每个音符有自己的垂直基线，散布在上下弧线之间
                base_y = win_t + note.get('base_frac', 0.5) * win_h
                ctrl_y = base_y + self._slack * int(reel_r * 0.18)
                t  = max(0.0, min(1.0, (nx - x0_arc) / max(1, x1_arc - x0_arc)))
                arc_y = (1-t)*(1-t)*base_y + 2*(1-t)*t*ctrl_y + t*t*base_y
                # 蹦跳偏移
                hop = math.sin(note['phase'] + t * 10) * note['amp'] * win_h * 0.06
                ny  = arc_y - hop
                # 莫兰迪色系
                morandi_colors = [
                    (185, 150, 145), (155, 170, 150), (145, 155, 175),
                    (190, 175, 150), (170, 160, 180), (180, 165, 155),
                    (160, 170, 170), (175, 160, 150), (150, 155, 165),
                    (195, 180, 170), (165, 175, 160), (170, 150, 155),
                ]
                r, g, b = morandi_colors[note.get('color_idx', 0) % len(morandi_colors)]
                a = int(note['life'] * 220)
                c = QColor(r, g, b, a)
                p.setFont(nf)
                p.setPen(c)
                p.drawText(QRectF(nx - int(10*s), ny - int(10*s),
                                  int(20*s), int(20*s)),
                           Qt.AlignmentFlag.AlignCenter, note['ch'])

        p.setPen(QPen(QColor(140,130,110,100), max(1,int(1.5*s))))
        p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(wp)

    # ──────────────────────────────────────────────────────────
    #  磁带轮
    # ──────────────────────────────────────────────────────────

    def _draw_reel(self, p, cx, cy, r, angle_deg):
        p.save(); p.translate(cx, cy)
        p.setPen(QPen(QColor(140,150,170,60),1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0,0), r, r)
        p.setPen(QPen(QColor(120,130,150,140),2))
        p.setBrush(QColor(25,28,35,145))
        p.drawEllipse(QPointF(0,0), r-2, r-2)
        morandi = [QColor(185,150,145),QColor(155,170,150),QColor(145,155,175),
                   QColor(190,175,150),QColor(170,160,180)]
        ar = math.radians(angle_deg)
        for i in range(5):
            a = math.radians(i*72)+ar
            gx = math.cos(a)*(r-min(16,r-8)); gy = math.sin(a)*(r-min(16,r-8))
            c = morandi[i]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),80))
            p.drawEllipse(QPointF(gx+1,gy+1), 5, 5)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),180))
            p.drawEllipse(QPointF(gx,gy), 5, 5)
            p.setBrush(QColor(min(c.red()+40,255),min(c.green()+40,255),min(c.blue()+40,255),120))
            p.drawEllipse(QPointF(gx-1,gy-2), 3, 3)
        p.setPen(QPen(QColor(90,100,120,100),1)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0,0), max(4,r-24), max(4,r-24))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(75,80,95,160)); p.drawEllipse(QPointF(0,0), 8, 8)
        p.setBrush(QColor(140,145,160,200)); p.drawEllipse(QPointF(0,0), 3, 3)
        p.restore()

    # ──────────────────────────────────────────────────────────
    #  磁头 LED 指示灯
    # ──────────────────────────────────────────────────────────

    def _draw_led(self, p, s):
        """左下角小长方形呼吸灯，位于可视化切换螺丝上方"""
        if not self.audio.playing and self.audio.current_index < 0:
            return   # 停止状态不显示
        mg  = int(18 * s)
        sx  = mg + int(28 * s)                     # 螺丝中心 x
        sy  = self.height() - mg - int(24 * s)      # 螺丝中心 y
        lw_ = max(5, int(6*s))                      # 长方形宽度
        lh_ = max(2, int(3*s))                      # 长方形高度
        lx  = sx - lw_ // 2                         # 居中对齐螺丝
        ly  = sy - int(18 * s)                      # 螺丝上方

        if self.audio.playing:
            breath = 0.35 + 0.65 * math.sin(self._led_phase)
            base   = QColor(255, 240, 206) if BODY_MATERIAL == 'orange' else QColor(80, 220, 100)
            alpha  = int(100 + breath * 155)
            label  = "PLAY"
        else:
            base  = QColor(255, 198, 152) if BODY_MATERIAL == 'orange' else QColor(255, 160, 50)
            alpha = 140
            label = "PAUSE"

        # 呼吸光晕
        glow_a = alpha // 5
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(base.red(), base.green(), base.blue(), glow_a))
        p.drawRoundedRect(QRectF(lx - lw_*0.3, ly - lh_*0.3,
                                  lw_ * 1.6, lh_ * 1.6), max(1, int(2*s)), max(1, int(2*s)))
        # 主体
        p.setBrush(QColor(base.red(), base.green(), base.blue(), alpha))
        p.drawRoundedRect(QRectF(lx, ly, lw_, lh_), max(1, int(1*s)), max(1, int(1*s)))
        # 高光
        p.setBrush(QColor(255, 255, 255, alpha // 3))
        p.drawRoundedRect(QRectF(lx + int(1*s), ly + int(1*s), lw_ // 2, lh_ // 2),
                          max(1, int(1*s)), max(1, int(1*s)))
        # 状态文字
        p.setFont(QFont("Consolas", max(6, int(7*s))))
        p.setPen(QColor(base.red(), base.green(), base.blue(), min(255, alpha + 30)))
        p.drawText(QRectF(lx + lw_ + int(4*s), ly - int(1*s),
                          int(32*s), lh_ + int(2*s)),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)

    # ──────────────────────────────────────────────────────────
    #  控制按钮
    # ──────────────────────────────────────────────────────────

    def _draw_buttons(self, p, w, reel_y, reel_sp, s):
        btn_s  = int(44*s); btn_sp = int(reel_sp*0.50)
        cx     = w // 2; btn_y = reel_y - btn_s//2
        p.setFont(QFont("Segoe UI Symbol", max(10, int(20*s))))
        btns = [
            (cx-btn_sp-btn_s//2, btn_y, btn_s, "⏮"),
            (cx-btn_s//2,        btn_y, btn_s, self._btn_play_text),
            (cx+btn_sp-btn_s//2, btn_y, btn_s, "⏭"),
        ]
        self._btn_regions = []
        for i, (bx,by_,bs,sym) in enumerate(btns):
            r = QRectF(bx, by_, bs, bs)
            self._btn_regions.append(r)
            p.setPen(QColor(255,255,255,255) if self._btn_hover==i
                    else (QColor(255,242,224,220) if BODY_MATERIAL == 'orange'
                          else QColor(180,180,180,180)))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, sym)

    # ──────────────────────────────────────────────────────────
    #  播放模式图标
    # ──────────────────────────────────────────────────────────

    def _draw_play_mode(self, p, w, s):
        """右下角循环模式图标，与左下角 LED 对称"""
        mode_icons = ["→", "↺", "⇄"]
        icon = mode_icons[self.audio.play_mode]
        mg  = int(18 * s)
        # 对齐右下方螺丝（静音切换），放在它的正上方，和 LED 对称
        sx  = w - mg - int(28 * s)
        sy  = self.height() - mg - int(24 * s)
        sz  = int(14 * s)
        cx  = sx
        cy  = sy - int(18 * s)
        self._mode_btn_rect = QRectF(cx - sz//2, cy - sz//2, sz, sz)
        hovered = (hasattr(self,'_mode_hover') and self._mode_hover)
        p.setFont(QFont("Segoe UI Symbol", max(7, int(11*s))))
        p.setPen(QColor(255,250,240,235) if hovered else _ink(150))
        p.drawText(self._mode_btn_rect, Qt.AlignmentFlag.AlignCenter, icon)

    # ──────────────────────────────────────────────────────────
    #  四角螺丝
    # ──────────────────────────────────────────────────────────

    def _draw_screws(self, p, w, mg, cb, s):
        sr = int(7*s); top_off = int(18*s); bot_off = int(26*s)
        self._screw_positions = [
            (mg+top_off,              mg+top_off+int(7*s)),
            (w-mg-top_off,            mg+top_off+int(7*s)),
            (mg+bot_off+int(2*s),     cb-bot_off+int(2*s)),
            (w-mg-bot_off-int(2*s),   cb-bot_off+int(2*s)),
        ]
        for idx, (sx, sy) in enumerate(self._screw_positions):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(165,170,180,170)); p.drawEllipse(QPointF(sx,sy), sr, sr)
            p.setBrush(QColor(135,140,150,190)); p.drawEllipse(QPointF(sx,sy), sr-int(3*s), sr-int(3*s))
            lw = int(2*s)
            if idx == 0:
                p.setPen(QPen(QColor(220,225,235,200), max(1,lw)))
                d = int(3*s)
                p.drawLine(int(sx-d),int(sy),int(sx+d),int(sy))
                p.drawLine(int(sx),int(sy-d),int(sx),int(sy+d))
            elif idx == 1:
                p.setPen(QPen(QColor(220,225,235,200), max(1,lw)))
                d = int(2*s)
                p.drawLine(int(sx-d),int(sy-d),int(sx+d),int(sy+d))
                p.drawLine(int(sx+d),int(sy-d),int(sx-d),int(sy+d))
            elif idx == 2:
                p.setPen(QPen(QColor(255,90,100,200), max(1,lw)))
                d = int(3*s)
                p.drawLine(int(sx-d),int(sy-d),int(sx),int(sy+d))
                p.drawLine(int(sx+d),int(sy-d),int(sx),int(sy+d))
            else:
                muted = self.audio.muted
                color = QColor(255,80,80,200) if muted else QColor(160,220,160,200)
                p.setPen(QPen(color, max(1,lw)))
                d = int(2*s)
                if muted:
                    p.drawLine(int(sx-d),int(sy-d),int(sx+d),int(sy+d))
                    p.drawLine(int(sx+d),int(sy-d),int(sx-d),int(sy+d))
                else:
                    p.drawLine(int(sx-d),int(sy-d),int(sx+d),int(sy))
                    p.drawLine(int(sx+d),int(sy),int(sx-d),int(sy+d))
                    p.drawLine(int(sx-d),int(sy-d),int(sx-d),int(sy+d))

    # ──────────────────────────────────────────────────────────
    #  音量条
    # ──────────────────────────────────────────────────────────

    def _draw_volume_bar(self, p, w, mg, bh, s):
        bw_ = int(6*s); bh_ = int(bh*0.45)
        bx  = w - mg - int(14*s); by_ = mg + (bh-bh_)//2
        vol = self.audio.volume
        self._vol_bar_rect = QRectF(bx-int(4*s), by_-int(4*s), bw_+int(8*s), bh_+int(8*s))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255,255,255,20))
        p.drawRoundedRect(QRectF(bx, by_, bw_, bh_), 3, 3)
        fh = int(bh_*vol)
        if fh > 0:
            fg = QLinearGradient(0, by_+bh_-fh, 0, by_+bh_)
            fg.setColorAt(0, QColor(255,225,170,235)); fg.setColorAt(1, QColor(255,190,110,205))
            p.setBrush(fg)
            p.drawRoundedRect(QRectF(bx, by_+bh_-fh, bw_, fh), 3, 3)
        ky = by_ + bh_ - fh
        p.setBrush(QColor(220,230,220,230))
        p.drawEllipse(QPointF(bx+bw_/2, ky), int(5*s), int(5*s))
        p.setFont(QFont("Consolas", max(7,int(8*s))))
        p.setPen(_ink(150))
        p.drawText(QRectF(bx-int(6*s), by_+bh_+int(3*s), bw_+int(12*s), int(14*s)),
                   Qt.AlignmentFlag.AlignCenter, f"{int(vol*100)}")

    # ──────────────────────────────────────────────────────────
    #  进度条（含拖拽气泡）
    # ──────────────────────────────────────────────────────────

    def _draw_progress(self, p, wsx, wex, wtw, base_y, wh_, s, cb):
        prog_y = base_y - wh_ - int(24*s)
        dur    = self.audio.duration(); pos_ms = self.audio.position()

        def _fmt(ms):
            if ms <= 0: return "00:00"
            sec = ms//1000; return f"{sec//60:02d}:{sec%60:02d}"

        p.setFont(QFont("Consolas", max(9,int(12*s))))
        # [ChatGPT 诊断] 透明机身+浅色壁纸，用深色文字
        p.setPen(_ink(235))
        p.drawText(QRectF(wsx-int(70*s), prog_y-int(12*s), int(65*s), int(20*s)),
                   Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter, _fmt(pos_ms))
        p.drawText(QRectF(wex+int(5*s), prog_y-int(12*s), int(65*s), int(20*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                   "-"+_fmt(max(0, dur-pos_ms)))

        ph = int(4*s)
        self._progress_rect = QRectF(wsx, prog_y, wtw, ph)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255,246,232,70) if BODY_MATERIAL == 'orange' else QColor(255,255,255,30))
        p.drawRoundedRect(self._progress_rect, 2, 2)

        frac = 0.0
        if dur > 0:
            frac = min(pos_ms/dur, 1.0)
            fw   = int(self._progress_rect.width()*frac)
            if fw > 0:
                p.setBrush(QColor(255,249,238,240) if BODY_MATERIAL == 'orange' else QColor(220,200,150,180))
                p.drawRoundedRect(QRectF(self._progress_rect.x(),
                                         self._progress_rect.y(), fw, ph), 2, 2)
            dot_x = self._progress_rect.x() + self._progress_rect.width()*frac
            dot_y = self._progress_rect.center().y()
            # 用纯矢量菱形+圆代替 Emoji，彻底消除字形 bbox 残留
            dr = max(5, int(6*s))
            p.setPen(Qt.PenStyle.NoPen)
            # 光晕
            p.setBrush(QColor(255, 100, 130, 60))
            p.drawEllipse(QPointF(dot_x, dot_y), dr+3, dr+3)
            # 菱形主体
            diamond = QPainterPath()
            diamond.moveTo(dot_x,        dot_y - dr)
            diamond.lineTo(dot_x + dr,   dot_y)
            diamond.lineTo(dot_x,        dot_y + dr)
            diamond.lineTo(dot_x - dr,   dot_y)
            diamond.closeSubpath()
            p.setBrush(QColor(255,250,242,250) if BODY_MATERIAL == 'orange' else QColor(255, 100, 130, 230))
            p.drawPath(diamond)
            # 高光
            p.setBrush(QColor(255,255,255,210) if BODY_MATERIAL == 'orange' else QColor(255, 200, 210, 160))
            p.drawEllipse(QPointF(dot_x - dr*0.25, dot_y - dr*0.35), dr*0.3, dr*0.3)

        # 拖拽气泡
        if self._seek_bubble_x is not None and self._seek_bubble_t is not None:
            bx  = self._seek_bubble_x
            by_ = prog_y - int(28*s)
            bw_ = int(48*s); bht = int(18*s)
            bp  = QPainterPath()
            bp.addRoundedRect(QRectF(bx-bw_//2, by_, bw_, bht), 4, 4)
            # 小三角
            bp.moveTo(bx-int(5*s), by_+bht)
            bp.lineTo(bx+int(5*s), by_+bht)
            bp.lineTo(bx, by_+bht+int(5*s))
            bp.closeSubpath()
            p.setPen(Qt.PenStyle.NoPen)
            p.fillPath(bp, QColor(40,40,50,200))
            p.setFont(QFont("Consolas", max(8,int(10*s))))
            p.setPen(QColor(220,210,180,240))
            p.drawText(QRectF(bx-bw_//2, by_, bw_, bht),
                       Qt.AlignmentFlag.AlignCenter, _fmt(self._seek_bubble_t))

    # ════════════════════════════════════════════════════════
    #  频谱可视化
    # ════════════════════════════════════════════════════════

    def _bar_color(self, i, t, n):
        if self._viz_style < 6:
            if BODY_MATERIAL == "orange":
                # 橙红机身：柱子用米白→暖金，与橙底协调且对比清晰
                pal = [(255,243,224),(255,232,198),(252,222,182),(255,238,208),
                       (248,226,190),(255,235,206),(250,220,184),(255,240,214)]
            else:
                pal = [(185,150,145),(200,180,165),(155,170,150),(145,155,175),
                       (170,165,180),(180,160,155),(160,170,170),(190,175,160)]
            idx = int((i/n * len(pal) + self._hue_offset * len(pal)) % len(pal))
            r,g,b = pal[idx]; sc = 0.6 + t*0.4
            return QColor(min(255,int(r*sc)), min(255,int(g*sc)), min(255,int(b*sc)))
        else:
            hue = (i/n + self._hue_offset) % 1.0
            sat = 0.75; val = 0.75 + t*0.25; chroma = val*sat
            h6  = hue*6; hx = chroma*(1-abs(h6%2-1)); cm = val-chroma
            if   h6<1: rf,gf,bf = chroma,hx,0
            elif h6<2: rf,gf,bf = hx,chroma,0
            elif h6<3: rf,gf,bf = 0,chroma,hx
            elif h6<4: rf,gf,bf = 0,hx,chroma
            elif h6<5: rf,gf,bf = hx,0,chroma
            else:      rf,gf,bf = chroma,0,hx
            return QColor(min(255,int((rf+cm)*255)), min(255,int((gf+cm)*255)),
                          min(255,int((bf+cm)*255)))

    def _draw_spectrum(self, p, sx, ex, base_y, max_h, s):
        # 空风格：什么都不画（Source 覆写会负责清掉旧画面）
        if self._viz_style < 0:
            return

        tw = ex-sx; n = min(60, len(self._bars)); self._bar_count = n

        # 【修复】：使用动态长度，防止以后增删方法时越界
        method_index = self._viz_style % len(self._viz_methods)
        self._viz_methods[method_index](p, sx, ex, base_y, max_h, s, n, tw)

    def _draw_bars(self, p, sx, ex, base_y, max_h, s, n, tw):
        cw = tw/n; bw = max(2.0, cw*0.7)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            t = self._bars[i]; bh = max(2, int(t*max_h))
            bx = sx+i*cw; by = base_y-bh; c = self._bar_color(i,t,n)
            for alpha,pad in [(30,3),(80,1),(240,0)]:
                p.setBrush(QColor(c.red(),c.green(),c.blue(),alpha))
                p.drawRoundedRect(QRectF(bx-pad, by-pad*2, bw+pad*2, bh+pad*3), 2, 2)
            # 高光：温和提亮一点即可。原来 c+80/alpha200/高度25% 会把柱顶
            # 提成接近纯白，在浅色背景下看起来像"白色柱子叠在深色柱子上"
            # ——被误认为双影。这里降到 c+30/alpha120/高度12%，只留立体感。
            p.setBrush(QColor(min(c.red()+30,255),min(c.green()+30,255),min(c.blue()+30,255),120))
            p.drawRoundedRect(QRectF(bx,by,bw,max(2,int(bh*0.12))), 2, 2)

    def _draw_radar(self, p, sx, ex, base_y, max_h, s, n, tw):
        cx=(sx+ex)/2; cy=base_y-max_h/2-int(10*s)
        mr=min(tw,max_h)/2+int(2*s); ir=mr*0.05; ast=2*math.pi/n
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            t=self._bars[i]; bl=int(ir+t*(mr-ir)); a=i*ast-math.pi/2
            c=self._bar_color(i,t,n); ex2=cx+math.cos(a)*bl; ey2=cy+math.sin(a)*bl
            bw_=max(1.5,tw/n*0.55)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),50))
            p.drawEllipse(QPointF(ex2,ey2), bw_+4, bw_+4)
            p.setPen(QPen(QColor(c.red(),c.green(),c.blue(),230), bw_))
            p.drawLine(QPointF(cx+math.cos(a)*ir, cy+math.sin(a)*ir), QPointF(ex2,ey2))
            p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(220,220,240,200)); p.drawEllipse(QPointF(cx,cy), 1, 1)

    def _draw_waveform(self, p, sx, ex, base_y, max_h, s, n, tw):
        cy=base_y-max_h/2; hh=max_h/2; sc=max(200,int(tw))
        samples=self.audio._decoder.get_waveform(self.audio.position(), sc)
        if not samples or len(samples)<2: return
        pts=[QPointF(sx+i*tw/(sc-1), cy-v*hh*0.9) for i,v in enumerate(samples[:sc])]
        path=QPainterPath(); path.moveTo(pts[0].x(),cy)
        for pt in pts: path.lineTo(pt)
        path.lineTo(pts[-1].x(),cy); path.closeSubpath()
        mc=self._bar_color(n//2,0.6,1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(mc.red(),mc.green(),mc.blue(),25)); p.drawPath(path)
        for i in range(len(pts)-1):
            c=self._bar_color(i,0.7,len(pts))
            p.setPen(QPen(QColor(c.red(),c.green(),c.blue(),220), max(1.5,2.5*s)))
            p.drawLine(pts[i],pts[i+1])

    def _draw_mirror(self, p, sx, ex, base_y, max_h, s, n, tw):
        cy=base_y-max_h/2; hh=max_h/2-int(3*s); cw=tw/n; bw=max(2*s,cw*0.65)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            t=self._bars[i]; bh=max(2*s,int(t*hh)); bx=sx+i*cw; c=self._bar_color(i,t,n)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),200))
            p.drawRoundedRect(QRectF(bx,cy-bh,bw,bh),1,1)
            # 温和柱顶高光（原 +60/高度30% 在浅底上过于发白）
            p.setBrush(QColor(min(c.red()+30,255),min(c.green()+30,255),min(c.blue()+30,255),110))
            p.drawRoundedRect(QRectF(bx,cy-bh,bw,max(2*s,int(bh*0.12))),1,1)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),120))
            p.drawRoundedRect(QRectF(bx,cy,bw,bh),1,1)
        p.setPen(QPen(QColor(255,255,255,40),1))
        p.drawLine(QPointF(sx,cy),QPointF(ex,cy))

    def _draw_particles(self, p, sx, ex, base_y, max_h, s, n, tw):
        cy=base_y-max_h/2; hh=max_h/2-int(6*s)
        if not self._particles or len(self._particles)!=40 or getattr(self,'_ptw',0)!=tw:
            self._particles=[{'frac':random.random(),'y':cy,'ty':cy,
                               'sz':random.uniform(2,5)*s,'hue':random.random()} for _ in range(40)]
            self._ptw=tw
        p.setPen(Qt.PenStyle.NoPen)
        for pi,pt in enumerate(self._particles):
            px=sx+pt['frac']*tw; bi=max(0,min(n-1,int(pt['frac']*n))); t=self._bars[bi]
            pt['ty']=cy-t*hh*(1.0 if pi%2 else -1.0)
            pt['y']+=(pt['ty']-pt['y'])*0.12; pt['sz']=max(2*s,(3+t*4)*s)
            c=self._bar_color(bi,t,n); sz=pt['sz']
            p.setBrush(QColor(c.red(),c.green(),c.blue(),40))
            p.drawEllipse(QPointF(px,pt['y']),sz+2*s,sz+2*s)
            p.setBrush(QColor(c.red(),c.green(),c.blue(),220))
            p.drawEllipse(QPointF(px,pt['y']),sz,sz)

    def _draw_pulse(self, p, sx, ex, base_y, max_h, s, n, tw):
        cx=(sx+ex)/2; cy=base_y-max_h/2-int(10*s); mr=min(tw,max_h)/2+int(2*s)
        bass=sum(self._bars[:10])/10; mid=sum(self._bars[10:30])/20
        high=sum(self._bars[30:])/max(1,n-30)
        rings=[(0.25*mr,bass,self._bar_color(0,0.8,n)),
               (0.55*mr,mid,self._bar_color(n//3,0.7,n)),
               (0.85*mr,high,self._bar_color(n*2//3,0.6,n))]
        # 【残影修复】透明窗口上半透明填充(alpha 15/40/120)无法被
        # Clear 真正清除，会累积成灰色同心圆残影。改为只画不透明
        # 描边圆环，不用任何半透明填充——Source 覆写能彻底擦干净。
        for br,energy,color in rings:
            r=max(6,int(br+energy*mr*0.35))
            # 只用不透明描边，颜色压深一点保证清晰壁纸上看得见
            p.setPen(QPen(QColor(
                min(255,int(color.red()*0.75)),
                min(255,int(color.green()*0.75)),
                min(255,int(color.blue()*0.75)), 255), max(2.0,2.8*s)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx,cy),r,r)
        dc=self._bar_color(0,bass,1)
        # 中心点也改成不透明
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(
            min(255,int(dc.red()*0.8)), min(255,int(dc.green()*0.8)),
            min(255,int(dc.blue()*0.8)), 255))
        p.drawEllipse(QPointF(cx,cy),max(2,int(3+bass*4)),max(2,int(3+bass*4)))

    def _draw_tape_ripple(self, p, sx, ex, base_y, max_h, s, n, tw):
        cy=base_y-max_h*0.5; amp=max_h*0.38; num_lines=5; gap=max_h*0.16
        pts_n=max(120,int(tw))
        for li in range(num_lines):
            lcy=cy+(li-num_lines//2)*gap; br_t=0.3+li*0.15
            c=self._bar_color(int(li/num_lines*n), br_t, n)
            path=QPainterPath()
            for xi in range(pts_n):
                xf=xi/(pts_n-1); x=sx+xf*tw; bi=max(0,min(n-1,int(xf*n)))
                energy=self._bars[bi]
                phase=self._hue_offset*2*math.pi*3+li*0.8
                y=lcy-math.sin(xf*math.pi*6+phase)*amp*energy*0.55
                if xi==0: path.moveTo(x,y)
                else:     path.lineTo(x,y)
            alpha=160+int(br_t*80); lw=max(1.5,(1.5+br_t)*s)
            p.setPen(QPen(QColor(c.red(),c.green(),c.blue(),alpha),lw))
            p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)
            p.setPen(QPen(QColor(255,220,160,30), max(1,int(s*0.8)))); p.drawPath(path)

    # ──────────────────────────────────────────────────────────
    #  播放列表侧边栏
    # ──────────────────────────────────────────────────────────

    def _draw_sidebar(self, p, w, h, s):
        """从左边缘滑入的半透明播放列表"""
        sb_w   = int(min(260*s, w*0.55))
        frac   = self._sidebar_frac
        x0     = int(-sb_w * (1.0 - frac))   # 左边起始 x（负值到 0）
        mg     = int(18*s)

        # 背景
        p.setPen(Qt.PenStyle.NoPen)
        grad = QLinearGradient(x0, 0, x0+sb_w, 0)
        grad.setColorAt(0,   QColor(20, 22, 30, 220))
        grad.setColorAt(0.85,QColor(30, 33, 42, 200))
        grad.setColorAt(1,   QColor(30, 33, 42,   0))
        p.fillRect(QRectF(x0, mg, sb_w, h-mg*2), grad)

        # 右边缘淡出
        edge_g = QLinearGradient(x0+sb_w-int(20*s), 0, x0+sb_w, 0)
        edge_g.setColorAt(0, QColor(0,0,0,0)); edge_g.setColorAt(1, QColor(0,0,0,0))
        p.fillRect(QRectF(x0+sb_w-int(20*s), mg, int(20*s), h-mg*2), edge_g)

        if not self.audio.playlist: return

        # 标题栏
        p.setFont(QFont("Microsoft YaHei", max(9,int(12*s))))
        p.setPen(QColor(200,190,160,180))
        p.drawText(QRectF(x0+int(10*s), mg+int(6*s), sb_w-int(20*s), int(22*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                   f"播放列表  ({len(self.audio.playlist)})")

        # 分隔线
        p.setPen(QPen(QColor(200,190,160,40),1))
        p.drawLine(int(x0+int(8*s)), int(mg+int(28*s)),
                   int(x0+sb_w-int(20*s)), int(mg+int(28*s)))

        # 歌曲列表
        item_h    = int(24*s)
        list_top  = mg + int(32*s)
        list_h    = h - mg*2 - int(32*s) - int(8*s)
        visible_n = max(1, list_h // item_h)
        cur       = self.audio.current_index
        # 居中显示当前歌曲
        scroll_start = max(0, cur - visible_n // 2)
        scroll_start = min(scroll_start, max(0, len(self.audio.playlist) - visible_n))

        p.setFont(QFont("Microsoft YaHei", max(8,int(11*s))))
        for vi in range(visible_n):
            idx = scroll_start + vi
            if idx >= len(self.audio.playlist): break
            iy     = list_top + vi * item_h
            is_cur = (idx == cur)
            hov    = (self._sidebar_hover == idx)
            name   = Path(self.audio.playlist[idx]).stem

            # 当前行高亮背景
            if is_cur:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(200,180,120,60))
                p.drawRoundedRect(QRectF(x0+int(6*s), iy, sb_w-int(26*s), item_h), 3, 3)
            elif hov:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255,255,255,18))
                p.drawRoundedRect(QRectF(x0+int(6*s), iy, sb_w-int(26*s), item_h), 3, 3)

            col = QColor(240,220,160,220) if is_cur else QColor(190,185,175,160)
            p.setPen(col)

            # 序号
            p.setFont(QFont("Consolas", max(7,int(9*s))))
            p.drawText(QRectF(x0+int(8*s), iy, int(20*s), item_h),
                       Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,
                       str(idx+1))
            # 歌名（截断）
            p.setFont(QFont("Microsoft YaHei", max(8,int(11*s))))
            p.drawText(QRectF(x0+int(30*s), iy, sb_w-int(50*s), item_h),
                       Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                       name)
            # 当前播放指示
            if is_cur:
                p.setFont(QFont("Segoe UI Symbol", max(7,int(9*s))))
                p.drawText(QRectF(x0+int(6*s), iy, int(18*s), item_h),
                           Qt.AlignmentFlag.AlignCenter, "▶")

        # 保存侧边栏区域供点击检测
        self._sidebar_rect   = QRectF(x0, mg, sb_w-int(20*s), h-mg*2)
        self._sidebar_list_y = list_top
        self._sidebar_item_h = item_h
        self._sidebar_scroll = scroll_start
        self._sidebar_vis_n  = visible_n
        self._sidebar_x0     = x0

    # ════════════════════════════════════════════════════════
    #  操作
    # ════════════════════════════════════════════════════════

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择音乐文件夹")
        if folder:
            cnt = self.audio.load_folder(folder)
            if cnt > 0:
                self.audio.play_index(0); self._update_track_info()
                self._btn_play_text = "⏸"; self.update()
            else:
                self._track_title = "未找到音乐文件"; self._track_artist = folder

    def _play_pause(self):
        if not self.audio.playlist: self._open_folder(); return
        if not self.audio.playing and self.audio.current_index < 0:
            self.audio.play_index(0); self._update_track_info()
        else:
            self.audio.toggle()
        self._btn_play_text = "⏸" if self.audio.playing else "▶"
        self.update()

    def _next(self):
        if self.audio.playlist:
            self._start_transition()
            self.audio.next(); self._update_track_info()
            self._btn_play_text = "⏸"; self.update()

    def _prev(self):
        if self.audio.playlist:
            self._start_transition()
            self.audio.prev(); self._update_track_info()
            self._btn_play_text = "⏸"; self.update()

    def _auto_next(self):
        self._next()

    def _start_transition(self):
        """触发歌曲切换过渡动画"""
        self._transition    = self._TRANS_FRAMES
        self._title_slide_x = self.width() * 0.25

    def _cycle_viz(self):
        # -1(空) → 0 → 1 → ... → 6 → -1(空)，循环 8 档
        self._viz_style = -1 if self._viz_style >= 6 else self._viz_style + 1
        # repaint() 同步整幅重绘，强制每个像素都用新帧覆写。
        self._particles = []             # 清除粒子位置缓存
        if hasattr(self, '_ptw'):
            del self._ptw                # 强制下次重建粒子
        self.repaint()
        # 透明窗口上 repaint 只更新 backing store，合成 surface 仍缓存旧帧。
        # resize ±1px 强制重建 surface 丢弃缓存——这是之前验证过的清除手段。
        win = self.window()
        if win is not None and hasattr(win, 'invalidate_surface'):
            win.invalidate_surface()

    def _toggle_mute(self):
        self.audio.toggle_mute(); self.update()

    def _toggle_sidebar(self):
        self._sidebar_open = not self._sidebar_open

    def _cycle_play_mode(self):
        self.audio.cycle_play_mode()
        self._settings.setValue("play_mode", self.audio.play_mode)
        self.update()

    def _update_track_info(self):
        if 0 <= self.audio.current_index < len(self.audio.playlist):
            path = self.audio.playlist[self.audio.current_index]
            meta = AudioEngine.get_metadata(path)
            self._track_title  = meta['title']
            self._track_artist = meta['artist']
            self._cover_pixmap = meta['cover']
            self._lrc_lines    = LrcParser.load(path)
            self._lrc_idx      = -1
            self._save_state()

    def _save_state(self):
        if self.audio.playlist and self.audio.current_index >= 0:
            self._settings.setValue("last_folder",
                str(Path(self.audio.playlist[0]).parent))
            self._settings.setValue("last_index", self.audio.current_index)

    def _restore_state(self):
        folder = self._settings.value("last_folder")
        if folder and os.path.isdir(folder):
            cnt = self.audio.load_folder(folder)
            if cnt > 0:
                idx = self._settings.value("last_index", 0, type=int)
                self.audio.play_index(min(idx, cnt-1))
                self._update_track_info()
                self._btn_play_text = "⏸"; self.update(); return
        self._track_title = "未播放"; self._track_artist = "请打开音乐文件夹"

    # ════════════════════════════════════════════════════════
    #  鼠标 & 键盘
    # ════════════════════════════════════════════════════════

    def _corner_at(self, pos):
        z = 30; w, h = self.width(), self.height()
        if pos.x()<z     and pos.y()<z:   return 0
        if pos.x()>w-z   and pos.y()<z:   return 1
        if pos.x()<z     and pos.y()>h-z: return 2
        if pos.x()>w-z   and pos.y()>h-z: return 3
        return None

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton: return
        pos = event.position()

        # 侧边栏点击（列表项切歌）
        if (self._sidebar_frac > 0.3 and hasattr(self,'_sidebar_rect')
                and self._sidebar_rect.contains(pos)):
            # 关闭按钮区（标题行）
            ly = pos.y() - self._sidebar_list_y
            if ly >= 0:
                item_idx = self._sidebar_scroll + int(ly // self._sidebar_item_h)
                if 0 <= item_idx < len(self.audio.playlist):
                    self._start_transition()
                    self.audio.play_index(item_idx)
                    self._update_track_info()
                    self._btn_play_text = "⏸"; self.update()
            return

        # 播放模式按钮
        if hasattr(self,'_mode_btn_rect') and self._mode_btn_rect.contains(pos):
            self._cycle_play_mode(); return

        # 控制按钮
        for i, r in enumerate(self._btn_regions):
            if r.contains(pos):
                [self._prev, self._play_pause, self._next][i](); return

        # 进度条
        if (hasattr(self,'_progress_rect') and self.audio.duration()>0
                and self._progress_rect.contains(pos)):
            self._seeking = True
            frac = max(0.0,min(1.0,(pos.x()-self._progress_rect.x())/self._progress_rect.width()))
            ms   = int(self.audio.duration()*frac)
            self.audio.seek(ms)
            self._seek_bubble_x = pos.x(); self._seek_bubble_t = ms
            return

        # 音量条
        if self._vol_bar_rect and self._vol_bar_rect.contains(pos):
            self._vol_dragging = True; self._update_volume_from_pos(pos); return

        # 角落缩放
        corner = self._corner_at(pos)
        if corner is not None:
            self._resize_corner = corner
            self._resize_start  = event.globalPosition().toPoint()
            self._resize_min    = self.window().minimumSize()
            g = self.window().geometry()
            self._resize_ratio  = g.width()/g.height(); return

        # 螺丝
        if hasattr(self,'_screw_positions'):
            r = 10*(self.width()/680)
            for idx in range(4):
                sx,sy = self._screw_positions[idx]
                if ((pos.x()-sx)**2+(pos.y()-sy)**2)**0.5 <= r:
                    [self._open_folder, self.window().close,
                     self._cycle_viz,   self._toggle_mute][idx](); return

        self._drag_start = event.globalPosition().toPoint()

    def _update_volume_from_pos(self, pos):
        if not self._vol_bar_rect: return
        r    = self._vol_bar_rect
        frac = 1.0 - max(0.0, min(1.0,(pos.y()-r.y())/r.height()))
        self.audio.set_volume(frac); self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()

        if self._seeking and event.buttons() & Qt.MouseButton.LeftButton:
            if hasattr(self,'_progress_rect') and self.audio.duration()>0:
                frac = max(0.0,min(1.0,(pos.x()-self._progress_rect.x())/self._progress_rect.width()))
                ms   = int(self.audio.duration()*frac)
                self.audio.seek(ms)
                self._seek_bubble_x = pos.x(); self._seek_bubble_t = ms
            return

        if self._vol_dragging and event.buttons() & Qt.MouseButton.LeftButton:
            self._update_volume_from_pos(pos); return

        if (self._resize_corner is not None
                and event.buttons() & Qt.MouseButton.LeftButton):
            np_ = event.globalPosition().toPoint()
            d   = np_ - self._resize_start
            g   = self.window().geometry()
            mw,mh = self._resize_min.width(), self._resize_min.height()
            ow,oh = g.width(), g.height()
            c     = self._resize_corner
            ratio = getattr(self,'_resize_ratio',680/420)

            # 原始目标尺寸（未钳位）
            raw_w = ow + (d.x() if c in (1,3) else -d.x())
            raw_h = oh + (d.y() if c in (2,3) else -d.y())

            # 按变化量更大的一维驱动，另一维跟随比例
            dw = abs(raw_w - ow)
            dh = abs(raw_h - oh)
            if dw > dh:
                w_ = raw_w
                h_ = w_ / ratio
            else:
                h_ = raw_h
                w_ = h_ * ratio

            # 钳位到最小尺寸
            w_ = max(mw, w_)
            h_ = max(mh, h_)

            x = g.x() + (ow - int(w_) if c in (0,2) else 0)
            y = g.y() + (oh - int(h_) if c in (0,1) else 0)
            self.window().setGeometry(int(x), int(y), int(w_), int(h_))
            self._resize_start = np_

        elif self._drag_start and event.buttons() & Qt.MouseButton.LeftButton:
            d = event.globalPosition().toPoint()-self._drag_start
            self.window().move(self.window().pos()+d)
            self._drag_start = event.globalPosition().toPoint()

        else:
            # 悬停检测
            hc = -1
            for i,r in enumerate(self._btn_regions):
                if r.contains(pos): hc = i; break
            if hc != self._btn_hover: self._btn_hover = hc; self.update()

            prev_mode_hover = getattr(self, '_mode_hover', False)
            self._mode_hover = (hasattr(self,'_mode_btn_rect')
                                and self._mode_btn_rect.contains(pos))
            if self._mode_hover != prev_mode_hover:
                self.update()

            # 侧边栏 hover
            if (self._sidebar_frac > 0.3 and hasattr(self,'_sidebar_list_y')
                    and hasattr(self,'_sidebar_rect') and self._sidebar_rect.contains(pos)):
                ly  = pos.y()-self._sidebar_list_y
                hov = (self._sidebar_scroll+int(ly//self._sidebar_item_h)
                       if ly >= 0 else -1)
                if hov != self._sidebar_hover:
                    self._sidebar_hover = hov; self.update()
                self.setCursor(Qt.CursorShape.PointingHandCursor); return
            else:
                self._sidebar_hover = -1

            if (hasattr(self,'_progress_rect') and self._progress_rect.contains(pos)
                    and self.audio.duration()>0):
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif self._vol_bar_rect and self._vol_bar_rect.contains(pos):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            elif self._btn_hover >= 0 or self._mode_hover:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                c = self._corner_at(pos)
                if   c in (0,3): self.setCursor(Qt.CursorShape.SizeFDiagCursor)
                elif c in (1,2): self.setCursor(Qt.CursorShape.SizeBDiagCursor)
                else:            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event):
        self._seeking = False
        self._seek_bubble_x = None; self._seek_bubble_t = None
        self._vol_dragging = False
        self._resize_corner = None; self._drag_start = None

    def mouseDoubleClickEvent(self, event):
        """双击切换侧边栏"""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            # 不在进度条、按钮区域时才触发
            in_btn = any(r.contains(pos) for r in self._btn_regions)
            in_prog = hasattr(self,'_progress_rect') and self._progress_rect.contains(pos)
            if not in_btn and not in_prog:
                self._toggle_sidebar()

    def keyPressEvent(self, event):
        k = event.key()
        if   k == Qt.Key.Key_Space: self._play_pause()
        elif k == Qt.Key.Key_Right: self._next()
        elif k == Qt.Key.Key_Left:  self._prev()
        elif k == Qt.Key.Key_M:     self._toggle_mute()
        elif k == Qt.Key.Key_T:     self.player._cycle_body_tint()
        elif k == Qt.Key.Key_B:     self.player._cycle_body_material()
        elif k == Qt.Key.Key_L:     self._toggle_sidebar()
        elif k == Qt.Key.Key_R:     self._cycle_play_mode()
        elif k == Qt.Key.Key_Up:
            self.audio.set_volume(min(1.0,self.audio.volume+0.05)); self.update()
        elif k == Qt.Key.Key_Down:
            self.audio.set_volume(max(0.0,self.audio.volume-0.05)); self.update()

    def closeEvent(self, event):
        self._save_state(); self.audio.stop()
        self._anim_timer.stop(); event.accept()


# ════════════════════════════════════════════════════════════
#  主窗口
# ════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(680, 420); self.setMinimumSize(500, 320)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setStyleSheet("background: transparent;")
        # 窗口保持不透明——透明与毛玻璃完全交给 AppKit 的 NSVisualEffectView
        # （在 showEvent 中安装）。它位于 Qt backing store 之下，由 WindowServer
        # 实时合成，前景不掺任何半透明像素，因此切换效果零残影。
        self.setWindowOpacity(1.0)
        self._appkit_layers = None   # (effectView, overlayView) 引用，防重复安装
        self._surf_invalidating = False  # 防止 surface 重建时递归
        self.player = CassettePlayer()
        self.setCentralWidget(self.player)
        self._updateMask()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._updateMask()
        self._sync_appkit_frames()
        self.player._refresh_backdrop(force=True)

    def moveEvent(self, event):
        super().moveEvent(event)
        # 拖动时壁纸要跟着换，否则机身里显示的还是旧位置的那块桌面
        if BODY_MATERIAL == "wallpaper":
            self.player._refresh_backdrop(force=True)

    def showEvent(self, event):
        # 原生透明配置：告诉 NSWindow 此窗口透明（setOpaque_/clearColor），
        # 这是 macOS 上让 WA_TranslucentBackground 真正生效的前提，必须保留。
        # 但不再安装 AppKit 毛玻璃层——机身底色改由 Qt 自己画半透明纱
        # （见 paintEvent）。原生模糊层是双影的来源，拿掉它换掉整条路径。
        super().showEvent(event)
        self._configure_native_transparency()

    def changeEvent(self, event):
        """窗口从后台切回时，强制刷新 NSWindow layer + 重绘 widget。
        macOS 会缓存 layer 内容，切回瞬间若不失效会显示旧帧残影。"""
        super().changeEvent(event)
        if event.type() in (QEvent.Type.WindowActivate,
                            QEvent.Type.Show):
            self._invalidate_layer()
            self.player.repaint_clean()
            self.invalidate_surface()   # 重建合成 surface，丢弃缓存残影
            QTimer.singleShot(80, self._invalidate_layer)
            QTimer.singleShot(80, self.player.repaint_clean)

    def _invalidate_layer(self):
        """强制 NSWindow contentView 的 CALayer 标记重绘，丢弃缓存帧。"""
        try:
            import objc
            from ctypes import c_void_p
            win_id = int(self.winId())
            ns_view = objc.objc_object(c_void_p=win_id)
            ns_window = ns_view.window()
            if ns_window is None:
                return
            cv = ns_window.contentView()
            if cv is None:
                return
            layer = cv.layer()
            if layer is not None:
                layer.setNeedsDisplay()          # 整层失效
            cv.setNeedsDisplay_(True)            # view 也标记重绘
            ns_window.setViewsNeedDisplay_(True) # 窗口级：递归所有子视图
        except Exception as e:
            print(f"[LayerInvalidate] {e}")

    # ── AppKit 层与机身几何对齐的辅助方法 ──────────────────

    def _body_radius(self):
        """与 paintEvent / _updateMask 一致的机身圆角半径（随窗口缩放）。"""
        return 22.0 * (self.width() / 680.0)

    def _body_frame(self, qt_view):
        """返回磁带机身在 AppKit 坐标系中的 NSRect。

        Qt 机身内缩 mg = 18*s，尺寸 bw x bh；AppKit 原点在左下，
        由于机身上下边距相等，y 仍为 mg，不需要翻转。
        """
        from Foundation import NSMakeRect
        w, h = self.width(), self.height()
        s  = w / 680.0
        mg = 18 * s
        return NSMakeRect(mg, mg, w - 2 * mg, h - 2 * mg)

    @staticmethod
    def _round_layer(view, radius):
        """让 AppKit 视图按机身圆角裁剪，杜绝圆角外的直角残留。"""
        layer = view.layer()
        if layer is not None:
            layer.setCornerRadius_(radius)
            layer.setMasksToBounds_(True)

    def _install_appkit_layers(self):
        """在 QNSView 下方插入两层 AppKit 原生视图，提供毛玻璃机身背景。

        层级（自下而上）：NSVisualEffectView（毛玻璃）→ 深色 overlay
        → QNSView（Qt 前景绘制）。透明由 WindowServer 实时合成，
        不写入 Qt backing store，因此切换可视化效果零残影。

        只在 showEvent 里安装一次；QNSView 的 superview（NSNextStepFrame）
        才是正确的插入容器——QNSView 本身就是 contentView，无法往它
        "下面"再插子视图。
        """
        if self._appkit_layers is not None:
            return
        try:
            import objc
            from ctypes import c_void_p
            from AppKit import (
                NSVisualEffectView, NSVisualEffectMaterialHUDWindow,
                NSVisualEffectBlendingModeBehindWindow,
                NSVisualEffectStateActive, NSWindowBelow, NSWindowAbove,
                NSView, NSColor,
            )
            # 最透的窗口背景材质；老系统没有则回退到 HUDWindow
            try:
                from AppKit import NSVisualEffectMaterialUnderWindowBackground
                material = NSVisualEffectMaterialUnderWindowBackground
            except ImportError:
                material = NSVisualEffectMaterialHUDWindow

            qt_view = objc.objc_object(c_void_p=int(self.winId()))
            container = qt_view.superview()          # NSNextStepFrame
            if container is None:
                print("[AppKit] QNSView 无 superview，跳过毛玻璃安装")
                return

            # 关键：AppKit 层必须与 Qt 绘制的磁带机身严格对齐。
            # 旧实现用 qt_view.frame() 铺满整个窗口矩形，四角是直角，
            # 于是圆角机身的四个圆角之外露出灰色直角——正是"四个尖角"。
            # 现在改为内缩 mg 的机身矩形，并给 CALayer 加同样的圆角裁剪。
            frame  = self._body_frame(qt_view)
            radius = self._body_radius()

            # 层 1：毛玻璃（采样窗口背后的壁纸实时模糊）
            # 材质选 UnderWindowBackground——这是系统为窗口背景设计的
            # 最透材质。HUDWindow 会把壁纸压成深蓝灰（不透明感的真正来源），
            # 换这个后壁纸几乎完整透出。
            effect = NSVisualEffectView.alloc().initWithFrame_(frame)
            effect.setMaterial_(material)
            effect.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
            effect.setState_(NSVisualEffectStateActive)
            effect.setWantsLayer_(True)
            self._round_layer(effect, radius)
            # 启用毛玻璃，给机身一点通透的层次感（壁纸仍清晰可见）。
            # alphaValue 控制强度：0.0=完全透明，1.0=完整毛玻璃。
            # 当前 0.22 是"轻微层次"，想更明显可往上调（如 0.35）。
            effect.setAlphaValue_(0.22)
            effect.setHidden_(False)
            container.addSubview_positioned_relativeTo_(effect, NSWindowBelow, qt_view)

            # 层 2：完全透明，不再叠加任何遮罩——峰哥要的就是诊断时
            # "一闪而过"的那个最透效果（壁纸几乎完整透出）。
            # 保留这层 NSView 只为维持图层结构与圆角裁剪，背景设为 clear。
            overlay = NSView.alloc().initWithFrame_(frame)
            overlay.setWantsLayer_(True)
            self._round_layer(overlay, radius)
            overlay.setBackgroundColor_(NSColor.clearColor())

            container.addSubview_positioned_relativeTo_(overlay, NSWindowAbove, effect)

            self._appkit_layers = (effect, overlay, container)
            print(f"[AppKit] 毛玻璃已安装，视图层级: "
                  f"{[v.className() for v in container.subviews()]}")

        except Exception as e:
            print(f"[AppKit] 毛玻璃安装失败，回退到原透明方案: {e}")
            self._appkit_layers = None

    def invalidate_surface(self):
        """机身底色现在由 Qt 每帧整幅重画（QImage → Source 覆写），
        不再需要 resize ±1 去重建 WindowServer 合成 surface。

        那个土办法本身就有副作用：resize 的一瞬间新 surface 会用旧 backing
        store 填充，屏幕上就会闪一下"上一帧"——正是被当成残留的现象；而且
        每切一次效果窗口就抖一下。这里只做一次同步重绘。
        """
        self.player.repaint()

    def _do_invalidate_surface(self):
        if self._surf_invalidating:
            return
        self._surf_invalidating = True
        w, h = self.width(), self.height()
        try:
            self.resize(w + 1, h)
            self.resize(w, h)
        finally:
            self._surf_invalidating = False
        # resize 会用旧 backing store 填充新 surface；必须在其 resizeEvent
        # / setMask 全部处理完后（下一事件循环）再重绘当前帧，否则屏幕
        # 会停留在「上一帧」——正是用户看到的上一帧残留。
        QTimer.singleShot(0, self.player.repaint)

    def _sync_appkit_frames(self):
        """窗口 resize 时同步 AppKit 层的 frame，避免毛玻璃尺寸错位。"""
        if not self._appkit_layers:
            return
        try:
            effect, overlay, _ = self._appkit_layers
            import objc
            from ctypes import c_void_p
            qt_view = objc.objc_object(c_void_p=int(self.winId()))
            frame  = self._body_frame(qt_view)
            radius = self._body_radius()
            effect.setFrame_(frame);  self._round_layer(effect, radius)
            overlay.setFrame_(frame); self._round_layer(overlay, radius)
        except Exception as e:
            print(f"[AppKit] frame 同步失败: {e}")

    def _configure_native_transparency(self):
        """通过 AppKit 配置 NSWindow 原生透明——从 macOS 底层绕过 Qt 的 bug。"""
        try:
            import objc
            from ctypes import c_void_p
            from AppKit import NSColor

            win_id = int(self.winId())
            ns_view = objc.objc_object(c_void_p=win_id)
            ns_window = ns_view.window()
            if ns_window is None:
                print("[NativeTransparency] could not get NSWindow")
                return

            ns_window.setOpaque_(False)
            ns_window.setBackgroundColor_(NSColor.clearColor())
            ns_window.setHasShadow_(True)

            # content view layer 透明
            content_view = ns_window.contentView()
            content_view.setWantsLayer_(True)
            ns_layer = content_view.layer()
            if ns_layer is not None:
                ns_layer.setOpaque_(False)

        except Exception as e:
            print(f"[NativeTransparency] {e}")

    def _updateMask(self):
        """创建圆角矩形位图蒙版，裁剪窗口为磁带机身形状"""
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        s    = w / 680
        mg   = int(18 * s)
        bw   = w - mg * 2
        bh   = h - mg * 2

        bitmap = QBitmap(w, h)
        bitmap.fill(Qt.GlobalColor.color0)       # 全透明
        p = QPainter(bitmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(Qt.GlobalColor.color1)        # 全不透明
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(mg, mg, bw, bh, 22, 22)
        p.end()
        self.setMask(bitmap)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(pal.ColorRole.Window, QColor(10,12,20))
    app.setPalette(pal)
    w = MainWindow(); w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()