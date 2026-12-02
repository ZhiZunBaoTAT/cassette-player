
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

import sys, os, math, random, threading, io, time, colorsys
from pathlib import Path
from PyQt6.QtGui import QPainter, QImage, QPainterPath, QColor
import numpy as np
from scipy.fft import rfft
from pydub import AudioSegment

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QFileDialog,
                              QMenu, QLineEdit)
from PyQt6.QtCore    import QProcess
from PyQt6.QtCore    import (Qt, QTimer, QRectF, QPointF, QUrl, QSettings,
                             QEasingCurve, QEvent, QLineF)
from PyQt6.QtGui     import (QPainter, QColor, QBrush, QPen, QFont,
                              QLinearGradient, QPainterPath,
                              QPixmap, QImage, QBitmap, QIcon)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput

from mutagen import File as MutagenFile
from mutagen.mp3 import MP3


# ════════════════════════════════════════════════════════════
#  机身材质
#  "orange"    —— 烤漆实色机身：不透明，锐利，残影无藏身处。
#  "wallpaper" —— 把窗口背后的桌面像素烤进机身：看得见壁纸，机身内部
#                 仍然完全不透明（alpha=255），WindowServer 无从混合。
#  材质不再是独立状态，而是由当前皮肤决定（见 _apply_skin_material）：
#  "透明玻璃"那套皮肤走 wallpaper，其余七套漆色都是烤漆。
#  BODY_TINT_ALPHA 是透明皮肤上那层雾的默认浓度，越大越"实"、壁纸越淡。
# ════════════════════════════════════════════════════════════
BODY_MATERIAL   = "orange"
BODY_TINT_ALPHA = 112

# ════════════════════════════════════════════════════════════
#  皮肤（漆色系列）
# ════════════════════════════════════════════════════════════
#  换漆只换 5 组颜色，不换五金：
#    body   机身三段渐变（顶光/中段/底部）
#    ink    主墨（文字、图标、进度、音量）
#    ink2   次墨（副标题、小字）
#    label  铭牌纸（纸底/纸边/装饰线/印字/小字/角标）
#    bars   频谱柱 8 档
#    led    左下角状态灯（亮/暗两态）
#
#  磁带本体、卷盘、四角螺丝、LED 分段电平表属于"五金与指示"，
#  任何皮肤下都不动 —— 见 _draw_reel / _draw_screws / _draw_led_meter。
#  一条机器的不同配色若连指示灯语义色都换了，就不像同一台机器了。
#
#  按 P 换皮肤（色相循环），按 T 在当前皮肤内调明度（浅/标准/深）。
SKINS = [
    dict(key="crimson", name="亮橙红", desc="暖调醒目",
         body=[(255, 110, 72), (255, 86, 48), (232, 56, 20)],
         ink=(255, 246, 232), ink2=(255, 228, 206),
         label=dict(paper=(255, 244, 226), edge=(198, 158, 116),
                    rule=(178, 136, 98), ink=(72, 48, 26),
                    ink2=(120, 90, 60), tag=(158, 120, 86)),
         bars=[(255, 243, 224), (255, 232, 198), (252, 222, 182), (255, 238, 208),
               (248, 226, 190), (255, 235, 206), (250, 220, 184), (255, 240, 214)],
         led=((255, 240, 206), (255, 198, 152))),

    dict(key="amber", name="琥珀金", desc="七十年代音响",
         body=[(255, 193, 112), (240, 162, 36), (198, 120, 8)],
         ink=(60, 36, 8), ink2=(96, 62, 20),
         label=dict(paper=(255, 251, 240), edge=(150, 100, 28),
                    rule=(175, 128, 52), ink=(64, 40, 10),
                    ink2=(112, 76, 28), tag=(140, 98, 36)),
         bars=[(192, 94, 16), (158, 68, 10), (212, 118, 28), (140, 56, 6),
               (202, 104, 20), (172, 78, 14), (222, 130, 34), (150, 62, 8)],
         led=((170, 40, 10), (140, 70, 20))),

    dict(key="celadon", name="青瓷蓝", desc="冷调 · 配爵士",
         body=[(127, 180, 221), (61, 127, 184), (36, 90, 140)],
         ink=(234, 244, 255), ink2=(206, 228, 248),
         label=dict(paper=(238, 246, 255), edge=(150, 190, 220),
                    rule=(120, 168, 205), ink=(20, 50, 82),
                    ink2=(48, 86, 122), tag=(96, 140, 178)),
         bars=[(234, 246, 255), (210, 234, 250), (186, 220, 244), (222, 240, 252),
               (198, 228, 246), (240, 248, 255), (206, 232, 248), (216, 238, 252)],
         led=((200, 232, 255), (140, 196, 240))),

    dict(key="olive", name="橄榄绿", desc="户外装备感",
         body=[(168, 181, 122), (119, 135, 74), (85, 99, 47)],
         ink=(242, 245, 224), ink2=(218, 226, 196),
         label=dict(paper=(246, 248, 232), edge=(150, 163, 110),
                    rule=(126, 142, 90), ink=(40, 50, 22),
                    ink2=(76, 90, 46), tag=(112, 128, 72)),
         bars=[(238, 244, 214), (218, 230, 186), (198, 214, 158), (226, 236, 200),
               (206, 222, 170), (244, 248, 228), (214, 228, 180), (222, 234, 192)],
         led=((232, 246, 186), (178, 200, 118))),

    dict(key="cream", name="奶油米", desc="经典卡座 · 深色铭牌",
         body=[(246, 240, 225), (229, 217, 192), (198, 184, 156)],
         ink=(56, 50, 40), ink2=(92, 82, 66),
         label=dict(paper=(84, 72, 52), edge=(118, 102, 76),
                    rule=(142, 126, 98), ink=(252, 246, 232),
                    ink2=(226, 214, 192), tag=(186, 172, 146)),
         bars=[(108, 88, 58), (132, 110, 74), (92, 74, 48), (146, 122, 84),
               (116, 94, 62), (80, 64, 42), (138, 114, 78), (102, 84, 54)],
         led=((198, 58, 36), (240, 152, 64))),

    dict(key="nebula", name="星云紫", desc="深空紫 · 星点",
         body=[(114, 60, 158), (76, 34, 122), (46, 20, 78)],
         ink=(238, 230, 255), ink2=(204, 192, 238),
         label=dict(paper=(242, 237, 254), edge=(160, 132, 200),
                    rule=(142, 114, 184), ink=(44, 24, 76),
                    ink2=(92, 62, 130), tag=(86, 60, 126)),
         bars=[(238, 224, 255), (212, 186, 250), (188, 156, 244), (226, 204, 252),
               (200, 170, 246), (246, 236, 255), (206, 178, 248), (218, 194, 252)],
         led=((246, 236, 255), (186, 152, 232))),

    dict(key="charcoal", name="炭黑", desc="夜间 · 琥珀灯",
         body=[(85, 85, 90), (49, 49, 53), (28, 28, 31)],
         ink=(240, 237, 230), ink2=(206, 202, 194),
         label=dict(paper=(240, 235, 222), edge=(150, 148, 140),
                    rule=(170, 166, 156), ink=(50, 46, 40),
                    ink2=(94, 88, 78), tag=(126, 120, 108)),
         bars=[(255, 190, 110), (255, 206, 142), (250, 178, 96), (255, 214, 158),
               (246, 170, 88), (255, 198, 124), (252, 186, 104), (255, 210, 150)],
         led=((255, 180, 84), (200, 120, 50))),

    # 透明不是一种"漆色"，所以它的 body 不参与绘制：机身直接烤进窗口背后的
    # 桌面像素，只盖一层雾（T 键调浓度）。前景墨色按"壁纸与雾混合后的亮度"
    # 自动切换深浅，小字再垫一圈反色光晕 —— 与七套漆色共用同一套绘制路径。
    dict(key="glass", name="透明玻璃", desc="透出桌面壁纸", material="wallpaper",
         body=[(238, 240, 245), (232, 234, 240), (222, 225, 232)],
         ink=(45, 50, 58), ink2=(80, 86, 96),
         label=dict(paper=(72, 64, 50), edge=(180, 170, 140),
                    rule=(200, 190, 160), ink=(240, 235, 220),
                    ink2=(200, 190, 170), tag=(200, 190, 160)),
         bars=[(214, 176, 168), (228, 208, 190), (180, 196, 176), (170, 182, 204),
               (196, 190, 206), (208, 188, 180), (186, 198, 198), (220, 204, 186)],
         led=((80, 220, 100), (255, 160, 50))),
]

SKIN_KEYS  = [s["key"] for s in SKINS]
SKIN       = SKINS[0]     # 当前皮肤（模块级缓存，切换时由 _set_skin 重设）
SKIN_TONE  = 1            # 明度档：0 浅 / 1 标准 / 2 深

# 频谱显示增益：全曲基准让每根柱子在自己的最响处到 1.0，这里再整体抬一点，
# 让副歌真正顶到天花板；抬太多会常驻截顶，反而又丢了动态。
SPEC_DISPLAY_GAIN = 1.00

# 皮肤与材质是同一件事：透明那套走壁纸机身，其余七套都是烤漆实色。
# 之所以不再让 BODY_MATERIAL 独立存在，是因为"漆色 + 材质"两根轴会打架 ——
# 选了透明却又留着橙红漆色的状态没有任何意义，只是又一批 if 分支要维护。
GLASS_INDEX = next(i for i, s in enumerate(SKINS)
                   if s.get("material") == "wallpaper")


def _skin_material(skin=None):
    """当前皮肤的机身材质：'wallpaper'（透明）或 'paint'（烤漆）。"""
    return (skin or SKIN).get("material", "paint")


# 透明皮肤下机身底色是"桌面"，亮度谁也不知道。这里存底图的平均亮度，
# 让墨色自动翻转：浅底用深字 + 白光晕，深底用浅字 + 暗光晕。
# 否则同一套深墨在夜色壁纸上等于没写字。
#   BODY_LUMA  底图自身的平均亮度，由 _backdrop_luma() 更新
#   BODY_FOG   当前雾的 alpha，绘制时同步（见 paintEvent）
# 判断能不能用深字，看的不是壁纸多亮，而是**字符实际压在什么颜色上**：
# 雾浓到 225 时底几乎就是白的，哪怕壁纸是纯黑，深字照样正确；
# 雾薄到 55 时底基本就是壁纸，这时才轮到壁纸的亮暗说话。
BODY_LUMA = 245.0
BODY_FOG  = BODY_TINT_ALPHA
_FOG_RGB  = (245, 247, 251)      # 与机身绘制里那层雾保持同一个颜色


def _skin_hue():
    """机身主色的色相（0~1），给"彩虹要躲开底色"用。

    只有**真正带色**的机身才需要躲：炭黑、透明玻璃、奶油米这类
    饱和度很低的机身，色相在视觉上没有意义，躲它反而白丢一段颜色
    （奶油米原本被躲掉整个暖色端，彩虹只剩青蓝紫，看着像褪色）。
    所以阈值定在 0.30，只有橙红/琥珀/青瓷/橄榄/星云这种实色才让路。
    """
    r, g, b = SKIN["body"][1]
    h, sat, _v = colorsys.rgb_to_hsv(r/255.0, g/255.0, b/255.0)
    return h if sat > 0.30 else None


def _body_luma_now():
    """当前机身（壁纸与雾混合后）的等效亮度。"""
    a = max(0.0, min(1.0, BODY_FOG / 255.0))
    fog_luma = 0.299*_FOG_RGB[0] + 0.587*_FOG_RGB[1] + 0.114*_FOG_RGB[2]
    return BODY_LUMA * (1 - a) + fog_luma * a


def _on_dark_backdrop():
    """透明皮肤且机身偏暗 —— 前景要反过来用浅墨。"""
    return _skin_material() == "wallpaper" and _body_luma_now() < 135


def _apply_skin_material():
    """把皮肤的材质写进 BODY_MATERIAL —— 所有绘制分支读的都是这一个全局。"""
    globals()["BODY_MATERIAL"] = ("wallpaper" if _skin_material() == "wallpaper"
                                  else "orange")


def _set_skin(idx=None, tone=None):
    """写入当前的皮肤与明度档（绘制时各函数直接读 SKIN / SKIN_TONE）。"""
    global SKIN, SKIN_TONE
    if idx is not None:
        SKIN = SKINS[max(0, min(int(idx), len(SKINS)-1))]
    if tone is not None:
        SKIN_TONE = max(0, min(int(tone), 2))
    _apply_skin_material()


def _crgb(t, a=255):
    return QColor(t[0], t[1], t[2], a)


def _mix(t, u, k):
    """把颜色 t 朝 u 混进 k（0~1）"""
    return (int(t[0] + (u[0]-t[0])*k),
            int(t[1] + (u[1]-t[1])*k),
            int(t[2] + (u[2]-t[2])*k))


def _skin_body():
    """当前皮肤的三段机身色，按 SKIN_TONE 整体提亮或压暗。

    三档明度全部由一组基色算出来，皮肤配置里就不用写 3×6 份渐变。
    """
    b = SKIN["body"]
    if SKIN_TONE == 1:
        return b
    tgt = (255, 255, 255) if SKIN_TONE == 0 else (0, 0, 0)
    k   = 0.11 if SKIN_TONE == 0 else 0.13
    return [_mix(c, tgt, k) for c in b]


def _on_light_body():
    """机身是否是亮底（琥珀金、奶油米）。

    亮底上白光倒角会糊成一片、浅色进度轨道会看不见，这些地方要反过来打光。
    """
    if BODY_MATERIAL != "orange":
        return False        # 壁纸/浅灰机身沿用原参数，行为不变
    r, g, b = SKIN["body"][1]
    return 0.299*r + 0.587*g + 0.114*b > 165


def _ink(alpha=235):
    """机身前景文字/图标的墨色。

    烤漆机身用皮肤的墨色；透明机身看桌面亮暗自动翻转（深底配浅字）。
    """
    if BODY_MATERIAL == "orange":
        return _crgb(SKIN["ink"], alpha)
    if _on_dark_backdrop():
        return QColor(243, 246, 250, alpha)
    return QColor(45, 50, 58, alpha)


def _ink2(alpha=215):
    """次要文字：副标题、小字标注。"""
    if BODY_MATERIAL == "orange":
        return _crgb(SKIN["ink2"], alpha)
    if _on_dark_backdrop():
        return QColor(214, 220, 230, alpha)
    return QColor(80, 86, 96, alpha)


def _lb(key, alpha=255):
    """铭牌配色：paper / edge / rule / ink / ink2 / tag"""
    return _crgb(SKIN["label"][key], alpha)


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
        # 编码不能写死 utf-8。国内一大半 .lrc 是 GBK/GB18030 存的，用 utf-8
        # 加 errors='ignore' 读出来是空字符串 —— 歌词在，但一个字都不显示，
        # 界面上跟"这首歌没有歌词"完全一样，很容易被当成没做这个功能。
        try:
            data = lrc_path.read_bytes()
        except Exception:
            return []
        text = None
        for enc in ("utf-8-sig", "gb18030", "big5"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = data.decode("utf-8", errors="ignore")

        import re
        lines = []
        for raw in text.splitlines():
            raw = raw.strip()
            # 匹配 [mm:ss.xx] 或 [mm:ss]
            for m in re.finditer(r'\[(\d+):(\d+)(?:[.:](\d+))?\]', raw):
                mins  = int(m.group(1))
                secs  = int(m.group(2))
                frac  = int(m.group(3) or 0)
                ms    = (mins * 60 + secs) * 1000 + frac * 10
                # 去掉剩余时间标签
                tail  = re.sub(r'\[\d+:\d+(?:[.:]\d+)?\]', '', raw[m.end():]).strip()
                if tail:
                    lines.append((ms, tail))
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
    REF_BARS = 60        # 全曲基准按这个柱数预先算好（与界面柱数一致）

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
        self._bin_w       = None      # (频点数 × 柱数) 的分配权重
        self._bin_map     = None      # 旧的一对一映射，已弃用
        self._bin_counts  = None
        self._bar_count   = 0
        # 全曲基准：每柱的 99 分位峰值 + 全曲响度参考值。
        # 没有它就只能逐帧归一化，而逐帧归一化会把每一帧的峰值都拉成 1.0,
        # 安静前奏和副歌在画面上一样满 —— 看起来"在动但不跟歌走"。
        self._peak_ref    = None
        self._e_lo        = 0.0      # 全曲响度 12 分位
        self._e_hi        = 1.0      # 全曲响度 97 分位

    @property
    def ready(self): return self._ready

    def is_current(self, fp): return self._current_file == fp

    def reset(self):
        with self._lock:
            self._pcm = None; self._sample_rate = 0
            self._total_samples = 0; self._ready = False
            self._current_file = None
            self._window = self._bin_map = self._bin_counts = None
            self._bin_w = None
            self._bar_count = 0
            self._peak_ref = None
            self._e_lo = 0.0; self._e_hi = 1.0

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
            if self._window is None or len(self._window) != self._fft_size:
                self._window = np.hanning(self._fft_size).astype(np.float32)
            # 全曲基准在锁外算完再一次性发布：换歌时不会出现
            # "新 PCM 配旧基准"的中间态。此时 _ready 仍是 False，
            # 绘制线程不会读到半成品。
            self._build_bin_map(self.REF_BARS, sr)
            ref = self._compute_peak_ref(samples, sr, self.REF_BARS)
            with self._lock:
                self._pcm = samples; self._sample_rate = sr
                self._total_samples = len(samples)
                self._current_file = fp; self._ready = True
                self._peak_ref = ref
        except Exception as e:
            print(f"[Decoder] 失败: {fp} — {e}")

    def _compute_peak_ref(self, pcm, sr, bar_count):
        """扫一遍全曲，给每根柱子定一个"满格"参考值。

        取 99 分位而不是最大值：偶发的爆音会把最大值抬到很高，
        之后整首歌的柱子都被压在三分之一。同时记下全曲响度的 97 分位，
        播放时当"响度门"用 —— 没有这道门，本来就很弱的柱子会被自己的
        底噪填满，安静段落等于白压了。
        """
        n   = self._fft_size
        hop = max(n // 2, int(sr * 0.25))
        frames, energies = [], []
        for idx in range(0, max(0, len(pcm) - n), hop):
            win  = pcm[idx:idx + n] * self._window
            mag  = np.abs(np.fft.rfft(win))
            b    = np.sqrt(mag @ self._bin_w)
            frames.append(b); energies.append(float(b.mean()))
        if not frames:
            self._e_lo, self._e_hi = 0.0, 1.0
            return None
        arr = np.array(frames, dtype=np.float32)
        ref = np.percentile(arr, 99, axis=0)
        # 整首歌都没什么能量的那一柱，99 分位接近 0，直接除等于放大底噪
        ref = np.maximum(ref, ref.max() * 0.06)
        # 响度的两端：12 分位（安静段的下沿）到 97 分位（副歌高位）。
        # 之前只存 97 分位再用 min(1.0, ...) 截断，等于把九成帧都压到 1.0，
        # 于是"安静"和"很响"算出来一样 —— 白做了基准。
        self._e_lo = float(np.percentile(energies, 12))
        self._e_hi = float(np.percentile(energies, 97)) or 1.0
        return ref.astype(np.float32)

    def get_spectrum(self, pos_ms, bar_count):
        if not self._ready or self._pcm is None or bar_count < 1: return None
        if self._bin_w is None or self._bar_count != bar_count:
            self._build_bin_map(bar_count)
        sr    = self._sample_rate; total = self._total_samples; n = self._fft_size
        idx   = max(0, min(int(pos_ms / 1000.0 * sr), total - n))
        win   = (self._pcm[idx:idx+n] * self._window if idx+n <= total
                 else np.pad(self._pcm[idx:total] * self._window[:total-idx],
                             (0, n-(total-idx))))
        mag   = np.abs(rfft(win))
        bars  = np.sqrt(mag @ self._bin_w)
        ref   = self._peak_ref
        if ref is not None and len(ref) == bar_count:
            # 两层：形状 × 响度。
            # 形状 = 每柱除以它自己在这首歌里的 99 分位，回答"这根柱子此刻
            #        相对它自己的最响处到了几成"，跨帧可比；
            # 响度 = 本帧整体能量在全曲能量分布里的位置，线性映射到
            #        0.18~1.10，回答"现在是安静段还是副歌"。
            # 少了第二层，安静段每根柱子都顶到自己的峰值，画面依旧很满。
            energy = float(bars.mean())
            lo, hi = self._e_lo, self._e_hi
            t      = 0.0 if hi <= lo else (energy - lo) / (hi - lo)
            loud   = 0.20 + 0.90 * max(0.0, min(1.0, t))
            # shape 开一次方：安静段每根柱子只有峰值的 10%，直接线性映射会
            # 整排贴地、看着像没在放。0.8 次幂把弱信号抬起来，强信号几乎不动。
            bars   = ((bars / ref) ** 0.8) * loud * SPEC_DISPLAY_GAIN
        else:
            # 基准还没算好（刚切歌）时退回逐帧归一化，至少画面不会空
            mx = bars.max()
            if mx > 0: bars /= mx
        return np.clip(bars, 0.02, 1.0).tolist()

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

    def _build_bin_map(self, bar_count, sr=None):
        # 换歌时基准要在发布新 PCM 之前算好，那会儿 self._sample_rate 还是旧值
        # （甚至为 0），所以允许显式传入采样率
        sr     = sr or self._sample_rate
        freqs  = np.fft.rfftfreq(self._fft_size, 1.0 / sr)
        n_bins = len(freqs)
        df     = sr / self._fft_size
        edges  = np.logspace(np.log10(30.0), np.log10(min(sr/2.0, 10000.0)), bar_count+1)

        # 原来是"每个 bin 归到第几段"的一对一映射，问题在于对数分档在低频段
        # 比 FFT 分辨率还窄：30~100Hz 有十几段，而 1024 点 / 22.05kHz 的 bin
        # 宽是 21.5Hz，于是大部分低频段一个 bin 都分不到，值恒为 0。
        # 以前逐帧归一化把这排空白盖住了（0 除任何数还是 0），换成全曲基准后
        # 就直接表现为"低频缺几根柱子"。
        # 改成按频率重叠分配：一个 bin 跨过几段，就把能量按覆盖宽度切开分给它们，
        # 再按列归一化成加权平均。这样每一段都连续、都有值。
        W = np.zeros((n_bins, bar_count), dtype=np.float32)
        for bi in range(n_bins):
            f0 = freqs[bi]; f1 = f0 + df
            lo = max(0, int(np.searchsorted(edges, f0, side="right")) - 1)
            hi = min(bar_count - 1, int(np.searchsorted(edges, f1, side="right")) - 1)
            span = max(f1 - f0, 1e-6)
            for b in range(lo, hi + 1):
                ov = min(f1, edges[b+1]) - max(f0, edges[b])
                if ov > 0: W[bi, b] = ov / span
        colsum = W.sum(axis=0, keepdims=True)
        self._bin_w      = W / np.maximum(colsum, 1e-6)
        self._bin_map    = None          # 旧的一对一映射已弃用
        self._bin_counts = None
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

    AUDIO_EXTS = {'.mp3', '.flac', '.wav', '.ogg', '.m4a', '.aac'}

    def load_folder(self, folder):
        self._playlist = sorted(str(f) for ext in self.AUDIO_EXTS
                                for f in Path(folder).rglob(f'*{ext}'))
        self._index = -1
        return len(self._playlist)

    def set_playlist(self, paths):
        """整体替换歌单（用于启动时恢复上次的列表）。"""
        self._playlist = [str(p) for p in paths]
        self._index    = -1
        return len(self._playlist)

    def pop_index(self, idx):
        """从歌单里删掉第 idx 首，并把当前索引移到正确的位置。

        删的是当前曲目时索引指向"原来的下一首"（删到末尾就指向前一首）；
        删的是它前面的歌时，索引要整体前移一位，否则会播错歌。
        """
        if not (0 <= idx < len(self._playlist)):
            return False
        self._playlist.pop(idx)
        if idx < self._index:
            self._index -= 1
        elif idx == self._index:
            self._index = min(idx, len(self._playlist) - 1)
        return True

    def add_paths(self, paths):
        """把文件/文件夹**追加**到歌单末尾，重复的跳过，返回新增数量。

        之前只有 load_folder()，一调用就整份替换，所以"再添一个文件夹"等于
        把上一批歌全丢掉；这也是"添加的歌单下次打开就没了"的一半原因。
        """
        seen  = set(self._playlist)
        added = 0
        for p in paths:
            p = str(p)
            if os.path.isdir(p):
                cand = sorted(str(f) for ext in self.AUDIO_EXTS
                              for f in Path(p).rglob(f'*{ext}'))
            elif Path(p).suffix.lower() in self.AUDIO_EXTS:
                cand = [p]
            else:
                cand = []
            for c in cand:
                if c not in seen:
                    seen.add(c)
                    self._playlist.append(c)
                    added += 1
        return added

    def play_index(self, idx, autoplay=True):
        """切到第 idx 首。

        autoplay=False 只装载不发声：启动恢复"上次听到哪儿"时用得上 ——
        以前每次打开应用都会立刻开始放歌，一开机就外放，很冒犯。
        """
        if 0 <= idx < len(self._playlist):
            path = self._playlist[idx]
            self._player.setSource(QUrl.fromLocalFile(path))
            if autoplay:
                self._player.play()
            self._playing = autoplay
            self._index = idx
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
#  侧边栏搜索框
# ════════════════════════════════════════════════════════════

class SearchEdit(QLineEdit):
    """侧边栏里的搜索输入框。

    用真的 QLineEdit 而不是自绘，关键原因是**中文输入法**：
    自绘控件只能收到已上屏的 keyPress，用拼音打"真爱"时候选词进不来，
    一个字都搜不到。这里只在 QLineEdit 上加两个按键语义：
      Esc   → 取消搜索；搜索框已空则收起侧边栏
      Enter → 立刻播放第一条结果（搜索时最顺手的动作）
    """

    def __init__(self, on_escape, on_enter, parent=None):
        super().__init__(parent)
        self._on_escape = on_escape
        self._on_enter  = on_enter

    def keyPressEvent(self, event):
        k = event.key()
        if k == Qt.Key.Key_Escape:
            self._on_escape(); event.accept(); return
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._on_enter(); event.accept(); return
        super().keyPressEvent(event)


# ════════════════════════════════════════════════════════════
#  macOS 媒体键 / 正在播放
# ════════════════════════════════════════════════════════════

class MediaSession:
    """把播放状态交给 macOS 的「正在播放」，并接住键盘上的媒体键。

    为什么值得做：这是个摆在桌面上的物件，想切歌还得先点回窗口，就废掉了
    它最核心的用法。接上之后 F8/F9、AirPods 双击、控制中心、锁屏都能控制它。

    实现上有两个坑：
      1. pyobjc 没有 MediaPlayer 框架的静态绑定，得用 objc.loadBundle 动态
         加载，类名靠字典取。
      2. MPRemoteCommand 不接受 block 处理器（pyobjc 拿不到 block 签名），
         但接受 target/action。走 action 时方法必须显式声明返回
         MPRemoteCommandHandlerStatus，否则抛
         "Unsupported action method signature" —— 用 @objc.signature(b"q@:@")
         标一个 NSInteger 返回值就行。

    全程 try/except：没有 pyobjc、系统版本对不上、框架加载失败，都只是失去
    这个功能，绝不能让播放器起不来。
    """

    def __init__(self, player):
        self._player = player
        self._np   = None      # MPNowPlayingInfoCenter 类
        self._ok   = False
        self._target = None    # action 目标，必须持引用，否则被回收

    def install(self):
        try:
            import objc
            from Foundation import NSObject
        except Exception:
            return False
        try:
            d = {}
            objc.loadBundle("MediaPlayer", d,
                            bundle_path="/System/Library/Frameworks/MediaPlayer.framework")
            CC  = d.get("MPRemoteCommandCenter")
            NPC = d.get("MPNowPlayingInfoCenter")
            if CC is None or NPC is None:
                return False

            player = self._player
            center = CC.sharedCommandCenter()

            class _Target(NSObject):
                # q = NSInteger（MPRemoteCommandHandlerStatus），@ = 对象
                @objc.signature(b"q@:@")
                def playCmd_(self, event):
                    player._media_play(); return 0

                @objc.signature(b"q@:@")
                def pauseCmd_(self, event):
                    player._media_pause(); return 0

                @objc.signature(b"q@:@")
                def toggleCmd_(self, event):
                    player._play_pause(); return 0

                @objc.signature(b"q@:@")
                def nextCmd_(self, event):
                    player._next(); return 0

                @objc.signature(b"q@:@")
                def prevCmd_(self, event):
                    player._prev(); return 0

                @objc.signature(b"q@:@")
                def seekCmd_(self, event):
                    try:
                        player.audio.seek(int(event.positionTime() * 1000))
                    except Exception:
                        pass
                    return 0

            t = _Target.alloc().init()
            self._target = t
            for cmd, sel in (
                (center.playCommand(),                  b"playCmd:"),
                (center.pauseCommand(),                 b"pauseCmd:"),
                (center.togglePlayPauseCommand(),       b"toggleCmd:"),
                (center.nextTrackCommand(),             b"nextCmd:"),
                (center.previousTrackCommand(),         b"prevCmd:"),
                (center.changePlaybackPositionCommand(), b"seekCmd:"),
            ):
                try:
                    cmd.addTarget_action_(t, sel)
                    cmd.setEnabled_(True)
                except Exception as e:
                    print(f"[媒体键] 注册失败 {sel}: {e}", flush=True)

            self._np = NPC
            self._ok = True
            return True
        except Exception as e:
            print(f"[媒体键] 未启用: {e}", flush=True)
            return False

    def sync(self):
        """把当前曲目/进度/播放状态推给系统。只在状态变化时调用，别每帧调。"""
        if not self._ok or self._np is None:
            return
        p = self._player
        try:
            dur = p.audio.duration() / 1000.0
            info = {
                "title":  p._track_title or "未播放",
                "artist": p._track_artist or "",
                "MPMediaItemPropertyPlaybackDuration": max(0.0, float(dur)),
                "MPNowPlayingInfoPropertyElapsedPlaybackTime":
                    max(0.0, p.audio.position() / 1000.0),
                "MPNowPlayingInfoPropertyPlaybackRate":
                    1.0 if p.audio.playing else 0.0,
            }
            self._np.defaultCenter().setNowPlayingInfo_(info)
        except Exception:
            pass

    def clear(self):
        if not self._ok or self._np is None:
            return
        try:
            self._np.defaultCenter().setNowPlayingInfo_(None)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════
#  磁带播放器主控件
# ════════════════════════════════════════════════════════════

class CassettePlayer(QWidget):

    def __init__(self):
        super().__init__()
        # QWidget 默认 NoFocus，键盘事件根本不会投递到这里 —— 焦点一旦拿不到，
        # 空格/方向键/M/P/T/B/L/R 全部静默失灵。必须显式要求焦点。
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.audio = AudioEngine(self)
        self.audio._auto_next_cb = self._auto_next
        # 系统媒体键 / 正在播放（装不上就只是没有这个功能）
        self._media = MediaSession(self)

        self._settings = QSettings("CassettePlayer", "CassettePlayer")
        # 音量也记住。之前写死 0.8，每天开机第一次放歌都被 80% 的音量吓一跳。
        try:
            self.audio.set_volume(float(self._settings.value("volume", 0.8)))
        except (TypeError, ValueError):
            self.audio.set_volume(0.8)
        # 机身的"实"度：越大越实、壁纸越淡（按 T 键循环切换并记住）
        self._body_tint = int(self._settings.value("body_tint", BODY_TINT_ALPHA))
        # 皮肤：P 换色相、T 换明度，两者正交，都记住选择
        self._skin_idx  = max(0, min(int(self._settings.value("skin_idx", 0)),
                                     len(SKINS)-1))
        self._skin_tone = max(0, min(int(self._settings.value("skin_tone", 1)), 2))
        _set_skin(self._skin_idx, self._skin_tone)
        # B 键从透明切回时要回到"你最后用的那套漆色"，而不是永远回到亮橙红
        self._last_paint_idx = (self._skin_idx
                                if _skin_material() != "wallpaper" else 0)
        # 材质不再单独持久化：它跟着皮肤走，旧配置里的 body_material 一律忽略。

        # ── 可视化 ──
        self._viz_style       = int(self._settings.value("viz_style", 0))
        # 柱子配色：0 = 跟皮肤走，1 = 频段彩虹（默认彩虹：频谱本来就该是彩色的）
        # 键名带 v2：老配置里存着 0，沿用旧键会让老用户永远看不到新默认值。
        self._color_mode      = int(self._settings.value("color_mode_v2", 1))

        # ── 频谱柱 ──
        self._bar_count   = 60
        self._bars        = [0.05] * self._bar_count
        self._bar_targets = [0.05] * self._bar_count
        self._peaks       = [0.05] * self._bar_count   # 峰值保持（柱顶细线）
        self._peak_hold   = [0] * self._bar_count      # 触顶后停留的帧数
        self._breath      = 0.0                        # 整体胀缩（0~1）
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

        # ── 快捷键反馈：右上角闪一下的小标签 ──
        # 界面上一共有八九个单键快捷键，但按下去没有任何反馈（只有终端里
        # print 一行），新用户永远不知道自己按对没按对。给每次切换闪一个
        # 小标签，成本几乎为零，却是"这个键能用"的唯一证据。
        self._toast_text = ""
        self._toast_t0   = 0.0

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

        # ── 歌单搜索 ──
        self._search_text    = ""    # 当前搜索词
        self._pl_view        = []    # 当前列表实际显示的曲目索引（搜索时是过滤结果）
        self._search_rect    = QRectF()  # 搜索框在窗口内的位置（供布局/点击）
        self._search_edit    = None  # QLineEdit 子控件（在 _setup_ui 里创建）
        self._pl_scroll      = 0     # 列表顶部显示的索引（可滚）
        self._pl_follow      = True  # 是否跟随当前曲目自动滚动（滚一下滚轮就关掉）

        # ── 歌词 ──
        self._lrc_lines = []   # [(ms, text), ...]
        self._lrc_idx   = -1   # 当前行
        # 歌词整体偏移（毫秒）。LRC 差半秒是常态，不同压制版本还不一样，
        # 没有这个只能忍。正数 = 歌词提前出现。
        self._lrc_offset = int(self._settings.value("lrc_offset", 0) or 0)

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
        self._IDLE_INTERVAL  = 100   # ms，画面静止时的"省电帧率"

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
        # 暂停降帧后，一按播放最多要等 100ms 才恢复 30fps —— 手感上就是
        # "按下去愣了一下"。所以状态一变就立刻把帧率提回来。
        self.audio._player.playbackStateChanged.connect(lambda _s: self._wake())

        self._setup_ui()
        self._restore_state()

    def _setup_ui(self):
        # 高宽必须同比例：MainWindow 会把窗口钉在 680:420，这里若还留 320，
        # 最小宽度 500 时算出的 309 会被这层卡住，比例锁定就永远收敛不了。
        self.setMinimumSize(500, round(500 * 420 / 680))
        self.setMouseTracking(True)
        self.setAcceptDrops(True)          # 接收拖入的音频文件/文件夹
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setStyleSheet("background: transparent;")
        self._btn_play_text = "▶"
        self._btn_regions   = []
        self._btn_hover     = -1
        self._build_search_edit()

    def _build_search_edit(self):
        """侧边栏里的搜索框。

        为什么用真的 QLineEdit，而不是在 paintEvent 里自己画一个：
        自己画就得自己处理键盘、光标、退格、选中……还有最要命的**中文输入法**。
        非输入框控件收到的是已上屏的 keyPress，中文候选词根本进不来，
        用户搜"真爱"会一个字都打不出。QLineEdit 天生带输入法支持，
        所以这里用控件，只把外观剥掉（无边框、半透明、圆角）融进侧边栏。
        """
        e = SearchEdit(self._escape, self._play_first_match, self)
        e.setPlaceholderText("搜索歌曲…")
        e.setVisible(False)
        e.setStyleSheet("""
            QLineEdit {
                background: rgba(255, 255, 255, 20);
                border: 1px solid rgba(214, 200, 168, 46);
                border-radius: 11px;
                color: #EDE6D4;
                padding-left: 2px;
                padding-right: 6px;
                selection-background-color: rgba(240, 220, 160, 120);
                selection-color: #1A1C22;
            }
            QLineEdit:focus {
                background: rgba(255, 255, 255, 32);
                border: 1px solid rgba(240, 220, 160, 120);
            }
        """)
        e.textChanged.connect(self._on_search_changed)
        # 放大镜：手绘一个 pixmap 当 action 图标，不用 emoji（不同机器字形差异大）
        pm = QPixmap(20, 20)
        pm.fill(Qt.GlobalColor.transparent)
        pp = QPainter(pm)
        pp.setRenderHint(QPainter.RenderHint.Antialiasing)
        pp.setPen(QPen(QColor(214, 200, 168, 190), 1.8))
        pp.drawEllipse(QRectF(4.5, 4.5, 8, 8))
        pp.drawLine(QLineF(12.0, 12.0, 15.5, 15.5))
        pp.end()
        e.addAction(QIcon(pm), QLineEdit.ActionPosition.LeadingPosition)

        cm = QPixmap(16, 16)
        cm.fill(Qt.GlobalColor.transparent)
        cp = QPainter(cm)
        cp.setRenderHint(QPainter.RenderHint.Antialiasing)
        cp.setPen(QPen(QColor(214, 200, 168, 170), 1.6))
        cp.drawLine(5, 5, 11, 11)
        cp.drawLine(11, 5, 5, 11)
        cp.end()
        self._clear_act = e.addAction(QIcon(cm), QLineEdit.ActionPosition.TrailingPosition)
        self._clear_act.setToolTip("清空")
        self._clear_act.triggered.connect(e.clear)
        self._clear_act.setVisible(False)      # 空的时候不占位置

        self._search_edit = e

    def _escape(self):
        """Esc 分两层退：先退搜索，再收侧边栏。

        正在搜索时按 Esc，要的是"取消这次搜索"而不是把列表整个关掉，
        所以搜索框有字就先只清空（列表恢复全量，焦点留在框里可以重打）。
        其余情况（搜索框已空、或焦点根本不在搜索框上 —— 点过歌、点过机身
        都会 clearFocus）一次 Esc 就把侧边栏收回去。

        返回是否真的处理了；没处理就让调用方把事件交回父类（全屏退出等）。
        """
        se = self._search_edit
        if se is not None and se.hasFocus() and se.text():
            se.clear()                     # textChanged → 列表恢复全量
            return True

        if not self._sidebar_open:
            return False

        # 收侧边栏时顺带清掉残留的搜索词，否则下次展开看到的是一份过滤过的列表
        if se is not None and se.text():
            se.clear()
        self._search_text = ""
        self._sidebar_open = False
        self._pl_follow    = True
        if se is not None:
            se.clearFocus()
        self.update()
        return True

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
                self._backdrop_luma()
        except Exception:
            # 抓不到就退化成纯色机身，绝不因为底图失败而影响播放
            pass

    def _backdrop_luma(self):
        """底图平均亮度，写进模块级 BODY_LUMA 供 _ink 决定用深字还是浅字。

        缩到 1×1 再取色，等于整幅的平均；结果按底图对象缓存，
        逐帧重绘时不会重复做缩放。
        """
        bd = self._backdrop
        if bd is None or bd.isNull():
            globals()["BODY_LUMA"] = 245.0
            return 245.0
        if getattr(self, "_bd_luma_key", None) == id(bd):
            return self._bd_luma
        tiny = bd.scaled(1, 1, Qt.AspectRatioMode.IgnoreAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
        c = tiny.pixelColor(0, 0)
        self._bd_luma = 0.299*c.red() + 0.587*c.green() + 0.114*c.blue()
        self._bd_luma_key = id(bd)
        globals()["BODY_LUMA"] = self._bd_luma
        return self._bd_luma

    # 透明皮肤的雾浓度预设：数字是盖在壁纸上的雾的 alpha，越大越实
    _TINT_STEPS = [(225, "纯色感·最清晰"), (178, "很实·壁纸很淡"),
                   (145, "中等"), (112, "偏透·默认"), (82, "很透"),
                   (55, "最透·接近玻璃")]

    _TONE_NAMES = ["浅", "标准", "深"]

    # 可视化编号 → 中文名（快捷键反馈标签用）
    _VIZ_NAMES = {-1: "关闭", 0: "柱状", 1: "雷达", 2: "波形", 3: "镜像",
                  4: "粒子", 5: "脉冲", 6: "涟漪"}

    def _tint_index(self):
        """当前雾浓度在档位表里的下标；命中不了就取最接近的一档。"""
        vals = [v for v, _ in self._TINT_STEPS]
        if self._body_tint in vals:
            return vals.index(self._body_tint)
        return min(range(len(vals)), key=lambda i: abs(vals[i] - self._body_tint))

    def _cycle_skin(self):
        """按 P：换皮肤，循环一圈。记住选择。

        七套漆色之后是"透明玻璃"，它把材质切成壁纸机身 —— 材质由皮肤
        决定，所以这里不再需要"切回烤漆"的兜底分支。
        """
        self._skin_idx = (self._skin_idx + 1) % len(SKINS)
        _set_skin(self._skin_idx, self._skin_tone)
        self._settings.setValue("skin_idx", self._skin_idx)
        sk = SKINS[self._skin_idx]
        if _skin_material(sk) == "wallpaper":
            self._refresh_backdrop(force=True)   # 立刻抓一次当前桌面
            self._toast(sk['name'])
        else:
            self._toast(f"{sk['name']} · {self._TONE_NAMES[self._skin_tone]}")
        print(f"[皮肤] {sk['name']} · {sk['desc']}", flush=True)
        self.update()

    def _cycle_body_tint(self):
        """按 T：烤漆皮肤调明度（浅/标准/深）；透明皮肤调雾的浓度。"""
        if _skin_material() != "wallpaper":
            self._skin_tone = (self._skin_tone + 1) % 3
            _set_skin(self._skin_idx, self._skin_tone)
            self._settings.setValue("skin_tone", self._skin_tone)
            sk = SKINS[self._skin_idx]
            self._toast(f"{sk['name']} · {self._TONE_NAMES[self._skin_tone]}")
            print(f"[皮肤] {sk['name']} · {self._TONE_NAMES[self._skin_tone]}", flush=True)
            self.update()
            return
        i = (self._tint_index() + 1) % len(self._TINT_STEPS)
        self._body_tint = self._TINT_STEPS[i][0]
        self._settings.setValue("body_tint", self._body_tint)
        self._toast(f"雾 {i+1}/{len(self._TINT_STEPS)} · "
                    f"{self._TINT_STEPS[i][1].split('·')[0]}")
        print(f"[机身] {self._TINT_STEPS[i][1]}  (tint={self._body_tint})", flush=True)
        self.update()

    def _cycle_body_material(self):
        """按 B：在"当前漆色"和"透明玻璃"之间直切 —— P 键的快捷方式。

        以前这里是独立的三态材质（烤漆/壁纸/浅灰），既记在配置里又和皮肤
        各自为政，切了透明再按 P 会互相覆盖。现在材质是皮肤的属性，
        B 只是跳过中间那六种漆色，并在切回来时回到你最后用的那套漆色。
        """
        if _skin_material() == "wallpaper":
            idx = getattr(self, "_last_paint_idx", 0)
        else:
            self._last_paint_idx = self._skin_idx
            idx = GLASS_INDEX
        self._skin_idx = idx
        _set_skin(idx, self._skin_tone)
        self._settings.setValue("skin_idx", idx)
        sk = SKINS[idx]
        if _skin_material(sk) == "wallpaper":
            self._refresh_backdrop(force=True)
            self._toast(sk['name'])
        else:
            self._toast(f"{sk['name']} · {self._TONE_NAMES[self._skin_tone]}")
        print(f"[皮肤] {sk['name']} · {sk['desc']}", flush=True)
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

        # ── 磁带音符：推进与淘汰 ──
        # 这一段必须在**暂停时也跑**。它原来躺在上面的 playing 分支里，
        # 一按暂停音符就冻在半空中，一直挂到下次播放 —— 屏幕上几颗不动的
        # 音符，看着像卡死了。暂停后让它们快速淡掉（life 掉得快 8 倍），
        # 半秒内清空，别拖住降帧。
        for note in self._tape_notes:
            if playing:
                note['x']     += note['vx']
                note['phase'] += 0.18
                note['life']  -= 0.006
            else:
                note['life']  -= 0.05
        self._tape_notes = [n for n in self._tape_notes
                            if n['life'] > 0 and n['x'] < 1.05]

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

            # ── 磁带音符生成 ──
            note_chars = ['♪', '♫', '♩', '♬']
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
            # 节拍增益也要衰减。它原来只在播放分支里 *0.6，暂停后就永远停在
            # 最后那个值上，`_is_visually_idle` 于是永远认为"还在动"。
            self._beat_boost *= 0.6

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
            for i in range(self._bar_count): self._bar_targets[i] = 0.02

        # 平滑按真实时间算，不按帧数：帧率会在 30~50ms 之间自适应浮动，
        # 写死"每帧 0.18"会让手感跟着电脑负载变 —— 负载高时整体变钝。
        # 基准取定时器的**实际**间隔（暂停时会掉到 100ms），否则暂停降帧后
        # 一切按"帧"推进的动画（LED 呼吸、色相漂移）会跟着慢三倍。
        _dt = max(0.3, min(4.0, self._anim_timer.interval() / 33.0))
        for i in range(self._bar_count):
            cur = self._bars[i]; tgt = self._bar_targets[i]
            # 上升快、回落慢：鼓点要立刻立起来，但要慢慢沉下去才有余韵。
            # 原来两个方向都是 0.18，对称的包络听起来"软"，也不像有惯性。
            a   = 0.55 if tgt > cur else 0.065
            eff = 1.0 - (1.0 - a) ** _dt
            self._bars[i] = cur + (tgt - cur) * eff

            # 峰值保持：柱顶拖一条细线，停一下再缓缓下坠。
            # 这是专业频谱仪的语言，让人感到每个鼓点"打出去还有余力"。
            if self._bars[i] >= self._peaks[i]:
                self._peaks[i]      = self._bars[i]
                self._peak_hold[i]  = 7
            elif self._peak_hold[i] > 0:
                self._peak_hold[i] -= 1
            else:
                self._peaks[i] = max(self._bars[i],
                                     self._peaks[i] - 0.009 * _dt)

        # 整体呼吸：全曲能量让可视化区微微胀缩，安静段收一口气
        _avg = sum(self._bars) / max(1, self._bar_count)
        self._breath += (_avg - self._breath) * (1.0 - (1.0 - 0.10) ** _dt)

        self._hue_offset = (self._hue_offset + 0.003 * _dt) % 1.0

        # ── LED 呼吸相位 ──
        self._led_phase = (self._led_phase + 0.12 * _dt) % (2 * math.pi)

        # ── 歌词更新 ──
        if self._lrc_lines:
            self._lrc_idx = LrcParser.current_line(self._lrc_lines,
                                                   pos + self._lrc_offset)

        # ── 侧边栏动画 ──
        target_frac = 1.0 if self._sidebar_open else 0.0
        self._sidebar_frac += (target_frac - self._sidebar_frac) * 0.18

        # ── 壁纸底图定期刷新（桌面内容会变；拖动/缩放由事件即时刷新）──
        if BODY_MATERIAL == "wallpaper" and time.monotonic() - self._backdrop_t > 1.2:
            self._refresh_backdrop()

        # 用 repaint() 代替 update()：同步全量绘制，绕过 Qt 脏区域合并。
        # update() 在 resize 期间会被合并为部分区域更新，导致旧帧像素残留（残影）。
        self.repaint()

        # ── 帧率 ──
        # 画面完全静止时（暂停、柱子弹回、动画收敛完）降到 10fps：
        # 这是个要开一整天的桌面物件，暂停时还在 28fps 全窗口重绘，
        # 纯粹白烧电、白发热。LED 呼吸这类慢动作 10fps 完全看不出差别。
        if self._is_visually_idle():
            want = self._IDLE_INTERVAL
        else:
            # 播放 / 动画进行中：按实际耗时自适应，慢就降帧保流畅
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if elapsed_ms > self._tick_interval * 0.8:
                self._tick_slow_count += 1
                if self._tick_slow_count >= 5:
                    self._tick_interval = min(50, self._tick_interval + 5)
                    self._tick_slow_count = 0
            else:
                self._tick_slow_count = 0
                if self._tick_interval > 30:
                    self._tick_interval = max(30, self._tick_interval - 1)
            want = self._tick_interval
        if self._anim_timer.interval() != want:
            self._anim_timer.setInterval(want)

    def _wake(self):
        """立刻从省电帧率回到正常帧率（播放开始、拖动进度等）。"""
        if getattr(self, "_anim_timer", None) is not None:
            if self._anim_timer.interval() != self._tick_interval:
                self._anim_timer.setInterval(self._tick_interval)

    def _is_visually_idle(self):
        """画面是否已经静止到"再画也是同一张"。

        判断放得很保守：只要还有任何一件事在动就返回 False。宁可多画几帧，
        也不能在动画中途掉到 10fps —— 那会看到明显的卡顿。
        """
        if self.audio.playing or self._transition > 0:
            return False
        if self._toast_t0 > 0.0 and time.monotonic() - self._toast_t0 < 0.95:
            return False                    # 提示标签还在淡出
        if self._seeking or self._vol_dragging:
            return False
        target = 1.0 if self._sidebar_open else 0.0
        if abs(self._sidebar_frac - target) > 0.01:
            return False
        if self._slack < 0.995:                 # 磁带还在松弛
            return False
        if self._tape_notes:                    # 音符还在飞
            return False
        if self._viz_style == 4:
            # 粒子视图里 _particles 是常驻列表（长度固定 40），不能拿"非空"
            # 当"还在动"，得看它们有没有真的落到目标高度。
            if any(abs(pt['y'] - pt['ty']) > 0.4 for pt in self._particles):
                return False
        if self._beat_boost > 0.05:
            return False
        # 柱子还在往 0.02 回落：等它们真的落定再降帧，
        # 否则暂停瞬间的画面会以 10fps 慢慢塌下去。
        for b, t in zip(self._bars, self._bar_targets):
            if abs(b - t) > 0.004:
                return False
        # 柱顶的峰值细线还在往下坠，同样是"还在动"
        for pk, b in zip(self._peaks, self._bars):
            if pk - b > 0.02:
                return False
        return True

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

        # 透明皮肤的墨色要跟着桌面亮暗翻，画之前先把底图亮度与雾浓度同步一次
        if BODY_MATERIAL == "wallpaper":
            globals()["BODY_FOG"] = self._body_tint
            self._backdrop_luma()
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
            c0, c1, c2 = _skin_body()
            body_grad = QLinearGradient(0, mg, 0, cb)
            body_grad.setColorAt(0.00, QColor(c0[0], c0[1], c0[2], 255))
            body_grad.setColorAt(0.45, QColor(c1[0], c1[1], c1[2], 255))
            body_grad.setColorAt(1.00, QColor(c2[0], c2[1], c2[2], 255))
            p.fillPath(body, body_grad)
        else:
            # 透明皮肤：烤进桌面像素 + 一层可调的雾（T 键）
            # 抓不到底图时（没装 pyobjc、屏幕录制权限没给）会退化成浅灰底，
            # 这时的重试要节流，否则每帧都去调一次 CGWindowList 很贵。
            if self._backdrop is None and time.monotonic() - self._backdrop_t > 1.0:
                self._refresh_backdrop(force=True)
            if self._backdrop is not None:
                p.drawImage(QRectF(mg, mg, bw, bh), self._backdrop)
            else:
                p.fillPath(body, QColor(238, 240, 245, 255))
            # 极薄一层雾：压住壁纸存在感，前景文字和柱子保持清晰（不模糊）
            p.fillPath(body, QColor(_FOG_RGB[0], _FOG_RGB[1], _FOG_RGB[2],
                                    self._body_tint))
        p.setPen(Qt.PenStyle.NoPen)

        self._draw_bevels(p, mg, cb, bw, bh, s)
        self._draw_texture(p, mg, cb, bw, bh, s)
        self._draw_label(p, w, h, s, mg, cb)
        self._draw_toast(p, w, s, mg)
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
        elif self._search_edit is not None and self._search_edit.isVisible():
            # 侧边栏收完后要主动藏掉子控件：它是真控件，不会跟着 paintEvent 一起消失
            self._search_edit.clearFocus()
            self._search_edit.setVisible(False)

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
        # 亮底机身：白光压下去、黑影也收一点，否则顶部糊成一片白、底部显脏
        light = _on_light_body()
        hi = 26 if light else 55
        lo = 24 if light else 45
        tg = QLinearGradient(0, mg, 0, mg+e)
        tg.setColorAt(0, QColor(255,255,255,hi)); tg.setColorAt(1, QColor(255,255,255,0))
        tp = QPainterPath(); tp.addRoundedRect(QRectF(mg, mg, bw, e), 20, 20)
        p.fillPath(tp, tg)
        bg = QLinearGradient(0, cb-e, 0, cb)
        bg.setColorAt(0, QColor(0,0,0,0)); bg.setColorAt(1, QColor(0,0,0,lo))
        bp = QPainterPath(); bp.addRoundedRect(QRectF(mg, cb-e, bw, e), 0, 0)
        p.fillPath(bp, bg)
        lg = QLinearGradient(mg, 0, mg+e, 0)
        lg.setColorAt(0, QColor(255,255,255,int(hi*0.72))); lg.setColorAt(1, QColor(255,255,255,0))
        p.fillRect(QRectF(mg, mg+e, e, bh-e*2), lg)
        rg = QLinearGradient(mg+bw-e, 0, mg+bw, 0)
        rg.setColorAt(0, QColor(0,0,0,0)); rg.setColorAt(1, QColor(0,0,0,int(lo*0.78)))
        p.fillRect(QRectF(mg+bw-e, mg+e, e, bh-e*2), rg)

    # ──────────────────────────────────────────────────────────
    #  磨砂纹理（细点噪声）
    # ──────────────────────────────────────────────────────────

    def _draw_texture(self, p, mg, cb, bw, bh, s):
        """在机身上叠加稀疏点噪声，模拟磨砂塑料质感。

        噪声用固定种子，图案本身从不变化 —— 但原来是每帧把几百个点重画
        一遍，实测占掉单帧 45ms（整帧才 50ms），帧率被压到 20fps，律动看着
        发卡。现在按尺寸缓存成一张图，之后每帧只 drawImage 一次。
        """
        key = (int(bw), int(bh), round(float(s), 2), _on_light_body())
        tex = getattr(self, "_tex_img", None)
        if tex is None or getattr(self, "_tex_key", None) != key:
            tex = QImage(int(bw) + 2, int(bh) + 2,
                         QImage.Format.Format_ARGB32_Premultiplied)
            tex.fill(0)
            qp = QPainter(tex)
            qp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            qp.setPen(Qt.PenStyle.NoPen)
            rng = random.Random(42)
            step = max(4, int(5 / s))
            dot_alpha = 12
            light = _on_light_body()
            for dx in range(0, int(bw), step):
                for dy in range(0, int(bh), step):
                    if rng.random() > 0.35: continue
                    # 坐标改成相对机身左上角，绘制时整张图左移一像素
                    x = dx + rng.randint(0, step-1)
                    y = dy + rng.randint(0, step-1)
                    # 确保在圆角机身内（粗略过滤角落）
                    if x < 22 and y < 22: continue
                    if x > bw-22 and y < 22: continue
                    if light:
                        v = rng.randint(0, 70)
                        qp.setBrush(QColor(v, v, v, dot_alpha - 2))
                    else:
                        b_ = rng.randint(180, 255)
                        qp.setBrush(QColor(b_, b_, b_, dot_alpha))
                    qp.drawEllipse(QPointF(x + 1, y + 1), 0.8, 0.8)
            qp.end()
            self._tex_img = tex; self._tex_key = key
        p.drawImage(QPointF(mg - 1, mg - 1), tex)

    # ──────────────────────────────────────────────────────────
    #  标签区
    # ──────────────────────────────────────────────────────────

    def _draw_toast(self, p, w, s, mg):
        """右上角的状态小标签：换肤、换配色、换可视化时闪 0.95 秒。

        位置放在铭牌右上方的空白处 —— 那里本来就是留白（歌名左对齐，
        右侧空着），不会挡住任何信息。
        """
        if self._toast_t0 <= 0.0:
            return
        age = time.monotonic() - self._toast_t0
        life = 0.95
        if age > life:
            self._toast_t0 = 0.0
            return
        # 前 0.55s 保持全实，之后线性淡出 —— 直接整块消失太生硬
        a = 1.0 if age < 0.55 else max(0.0, 1.0 - (age - 0.55) / (life - 0.55))

        txt = self._toast_text
        f = QFont("Microsoft YaHei", max(9, int(11 * s)))
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(txt)
        hgt = int(24 * s)
        pad = int(12 * s)
        bw_ = tw + pad * 2
        x2 = w - mg - int(26 * s)
        x1 = x2 - bw_
        y1 = mg + int(10 * s) + int(20 * s)

        # 深色药丸 + 亮字，八套皮肤通用。试过按皮肤墨色取值（亮底深底各一套），
        # 结果炭黑那种"深机身 + 米色铭牌"的组合会取到浅墨 —— 浅药丸压在米色
        # 铭牌上，只剩一圈细边能看见。铭牌颜色和机身颜色是两回事，别猜。
        bg = QColor(22, 22, 26, int(226 * a))
        fg = QColor(247, 247, 250, int(250 * a))
        p.setPen(QPen(QColor(255, 255, 255, int(64 * a)), max(1.0, 1.0 * s)))
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(x1, y1, bw_, hgt), hgt / 2, hgt / 2)
        p.setPen(fg)
        p.drawText(QRectF(x1, y1, bw_, hgt),
                   Qt.AlignmentFlag.AlignCenter, txt)
        p.setPen(Qt.PenStyle.NoPen)

    def _toast(self, text):
        self._toast_text = text
        self._toast_t0   = time.monotonic()
        self._wake()            # 暂停时也立刻回到正常帧率，别让标签卡着不动
        self.update()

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
        p.fillPath(lp, _lb("paper", 246) if BODY_MATERIAL == 'orange'
                    else QColor(72, 64, 50, 160))
        p.setPen(QPen(_lb("edge", 120) if BODY_MATERIAL == 'orange'
                      else QColor(180,170,140,90), 1)); p.drawPath(lp)
        p.fillPath(trap(tl_x+int(2*s), tr_x-int(2*s), bl_x+int(4*s), br_x-int(4*s),
                        top_y+int(1*s), top_y+int(8*s), int(5*s)), QColor(255,255,255,35))
        gg = QLinearGradient(0, top_y, 0, bot_y)
        gg.setColorAt(0, QColor(255,255,255,100)); gg.setColorAt(0.3, QColor(255,255,255,30))
        gg.setColorAt(1, QColor(255,255,255,0))
        p.fillPath(trap(tl_x, tr_x, bl_x, br_x, top_y, bot_y, cr), gg)

        # 装饰横线
        p.setPen(QPen(_lb("rule", 70) if BODY_MATERIAL == 'orange'
                      else QColor(200,190,160,80), max(1,int(s))))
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
        p.setPen(_lb("tag", 175) if BODY_MATERIAL == 'orange' else QColor(200,190,160,120))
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
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(_lb("rule", 110) if BODY_MATERIAL == 'orange'
                                                 else QColor(150,138,110,70))
            p.drawRoundedRect(QRectF(cx0,cy0,cs,cs), 5, 5)
            p.setPen(_lb("ink2", 140) if BODY_MATERIAL == 'orange' else QColor(150,140,120,80))
            p.setFont(QFont("Segoe UI Emoji", max(10,int(16*s))))
            p.drawText(QRectF(cx0,cy0,cs,cs), Qt.AlignmentFlag.AlignCenter, "♫")

        # 歌名 / 艺术家（过渡时从右侧滑入）
        tx0 = cx0 + cs + int(8*s) + self._title_slide_x
        tw  = br_x - int(16*s) - tx0
        tf  = QFont("Microsoft YaHei", max(11, int(15*s))); tf.setBold(True)
        p.setFont(tf); p.setPen(_lb("ink", 245) if BODY_MATERIAL == 'orange'
                                else QColor(240,235,220,220))
        p.save(); p.setClipRect(QRectF(cx0+cs+int(4*s), top_y, tr_x-cx0-cs-int(4*s), label_h))
        p.drawText(QRectF(tx0, top_y+int(6*s), tw, int(22*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter, self._track_title)
        af = QFont("Microsoft YaHei", max(9, int(12*s)))
        p.setFont(af); p.setPen(_lb("ink2", 215) if BODY_MATERIAL == 'orange'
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
                if BODY_MATERIAL == 'orange':
                    p.setPen(_ink(238))
                elif _skin_material() == "wallpaper":
                    p.setPen(_ink(238))          # 底是未知桌面，跟着亮暗翻转
                else:
                    p.setPen(QColor(240, 220, 160, 220))
            else:
                font_sz = max(8, int(11*s)); p.setFont(QFont("Microsoft YaHei", font_sz))
                alpha   = 80 if abs(offset) == 2 else 120
                p.setPen(_ink(alpha) if BODY_MATERIAL == 'orange' or
                         _skin_material() == "wallpaper"
                         else QColor(200, 190, 160, alpha))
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
            breath = max(0.0, min(1.0, breath))
            base   = _crgb(SKIN["led"][0]) if BODY_MATERIAL == 'orange' else QColor(80, 220, 100)
            # 亮底机身上的灯芯是深色，alpha 下限要抬高，否则呼吸到低谷就消失了
            lo_a   = 170 if _on_light_body() else 125
            alpha  = int(lo_a + breath * (255 - lo_a))
            # 节拍闪：让指示灯跟着低频一起跳。同一拍在磁带轮和灯上各响应
            # 一次，画面就有两处同步的"心跳"，节拍感立刻清楚。
            if self._beat_boost > 1.2:
                alpha = min(255, alpha + int(self._beat_boost * 20))
            label  = "PLAY"
        else:
            base  = _crgb(SKIN["led"][1]) if BODY_MATERIAL == 'orange' else QColor(255, 160, 50)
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
        if ((_on_light_body() and BODY_MATERIAL == 'orange')
                or _skin_material() == "wallpaper"):
            # 亮底机身：灯芯本身就是暗红，标签再用暗红就彻底糊进底色了；
            # 透明皮肤的底色是桌面，同样不能拿灯芯色当字色
            p.setPen(_ink2(min(255, alpha + 30)))
        else:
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
                    else (_ink(220) if BODY_MATERIAL == 'orange'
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
        p.setPen(_ink(255) if hovered else _ink(150))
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
        p.setBrush(_ink(70))
        p.drawRoundedRect(QRectF(bx, by_, bw_, bh_), 3, 3)
        fh = int(bh_*vol)
        if fh > 0:
            fg = QLinearGradient(0, by_+bh_-fh, 0, by_+bh_)
            fg.setColorAt(0, _ink(240)); fg.setColorAt(1, _ink(205))
            p.setBrush(fg)
            p.drawRoundedRect(QRectF(bx, by_+bh_-fh, bw_, fh), 3, 3)
        ky = by_ + bh_ - fh
        p.setBrush(_ink(232))
        p.drawEllipse(QPointF(bx+bw_/2, ky), int(5*s), int(5*s))
        p.setFont(QFont("Consolas", max(7,int(8*s))))
        p.setPen(_ink(150))
        p.drawText(QRectF(bx-int(6*s), by_+bh_+int(3*s), bw_+int(12*s), int(14*s)),
                   Qt.AlignmentFlag.AlignCenter, f"{int(vol*100)}")

    # ──────────────────────────────────────────────────────────
    #  进度条（含拖拽气泡）
    # ──────────────────────────────────────────────────────────

    def _readable_text(self, p, rect, align, text):
        """透明机身上的小字：先垫一圈反色光晕，任何壁纸下都读得清。

        漆色机身的底是已知的，深字自然够对比；透明机身的底是桌面，
        可能是一张深色壁纸、也可能是一张白色文档。光晕颜色跟着底图翻：
        浅底垫白光、深底垫暗光，字本身则由 _ink 自动切成深/浅。
        """
        col = p.pen().color()
        if _skin_material() != "wallpaper":
            p.drawText(rect, align, text)
            return
        p.setPen(QColor(0, 0, 0, 150) if _on_dark_backdrop()
                 else QColor(255, 255, 255, 150))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p.drawText(rect.translated(dx, dy), align, text)
        p.setPen(col)
        p.drawText(rect, align, text)

    def _draw_progress(self, p, wsx, wex, wtw, base_y, wh_, s, cb):
        prog_y = base_y - wh_ - int(24*s)
        dur    = self.audio.duration(); pos_ms = self.audio.position()

        def _fmt(ms):
            if ms <= 0: return "00:00"
            sec = ms//1000; return f"{sec//60:02d}:{sec%60:02d}"

        p.setFont(QFont("Consolas", max(9,int(12*s))))
        # 时间码在透明机身上是深字压壁纸，需要一圈白色光晕才站得住
        p.setPen(_ink(235))
        self._readable_text(p, QRectF(wsx-int(70*s), prog_y-int(12*s), int(65*s), int(20*s)),
                            Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter, _fmt(pos_ms))
        self._readable_text(p, QRectF(wex+int(5*s), prog_y-int(12*s), int(65*s), int(20*s)),
                            Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                            "-"+_fmt(max(0, dur-pos_ms)))

        ph = int(4*s)
        self._progress_rect = QRectF(wsx, prog_y, wtw, ph)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_ink(70) if BODY_MATERIAL == 'orange' else QColor(255,255,255,30))
        p.drawRoundedRect(self._progress_rect, 2, 2)

        frac = 0.0
        if dur > 0:
            frac = min(pos_ms/dur, 1.0)
            fw   = int(self._progress_rect.width()*frac)
            if fw > 0:
                p.setBrush(_ink(242) if BODY_MATERIAL == 'orange' else QColor(220,200,150,180))
                p.drawRoundedRect(QRectF(self._progress_rect.x(),
                                         self._progress_rect.y(), fw, ph), 2, 2)
            dot_x = self._progress_rect.x() + self._progress_rect.width()*frac
            dot_y = self._progress_rect.center().y()
            # 用纯矢量菱形+圆代替 Emoji，彻底消除字形 bbox 残留
            dr = max(5, int(6*s))
            p.setPen(Qt.PenStyle.NoPen)
            # 光晕
            p.setBrush(_ink(55))
            p.drawEllipse(QPointF(dot_x, dot_y), dr+3, dr+3)
            # 菱形主体
            diamond = QPainterPath()
            diamond.moveTo(dot_x,        dot_y - dr)
            diamond.lineTo(dot_x + dr,   dot_y)
            diamond.lineTo(dot_x,        dot_y + dr)
            diamond.lineTo(dot_x - dr,   dot_y)
            diamond.closeSubpath()
            p.setBrush(_ink(250) if BODY_MATERIAL == 'orange' else QColor(255, 100, 130, 230))
            p.drawPath(diamond)
            # 高光
            p.setBrush(QColor(255,255,255,200 if _on_light_body() else 120)
                       if BODY_MATERIAL == 'orange' else QColor(255, 200, 210, 160))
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
        if getattr(self, "_color_mode", 1) == 1:
            return self._rainbow_color(i, t, n)
        # 柱数用 len(_viz_methods) 推，不再写死 6 —— 以后加第八种可视化时
        # 这里和 _cycle_viz 都得跟着改，是之前埋下的坑
        if self._viz_style < len(self._viz_methods) - 1:
            # 柱子颜色跟皮肤走：深底用明亮柱、亮底用深色柱、透明底用中间调
            pal = SKIN["bars"]
            idx = int((i/n * len(pal) + self._hue_offset * len(pal)) % len(pal))
            r,g,b = pal[idx]
            # 亮底机身的柱子本身就是深色，再按柱高压暗会连成一排黑栅栏
            sc = (0.86 + t*0.14) if _on_light_body() else (0.6 + t*0.4)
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

    def _rainbow_color(self, i, t, n):
        """频段彩虹：低频到高频走一段连续色相，整段都避开机身色相。

        直接铺满 0→1 会在橙红机身上让红橙段整个消失 —— 和底色同一色相，
        柱子等于画在柱子上。所以取机身色相，把色相带**对称地**摆到它的
        对面：起止两端各离机身色相 0.18（约 65°），总宽 0.64（约 230°）。
        这样既有足够多的颜色，两端又都不会绕回机身色。
        中性机身（炭黑、透明玻璃、奶油米）没有需要躲的色相，直接铺满整圈。

        色相带按位置固定，不随时间整体平移 —— 平移会让整条带慢慢转进
        机身色相里，转一圈总有几秒整排柱子发红，和机身糊成一片。真正的
        动感交给柱子本身的跳动，这里只让色相随柱高轻微摆动约 ±0.02，
        响的时候偏一点、落下去回来，颜色是「活」的但不乱跑。
        """
        base = _skin_hue()
        x = i / max(1, n - 1)

        if base is None:
            hue = 0.96 * x
        else:
            hue = (base + 0.18) + 0.64 * x
        hue = (hue + 0.02 * (t - 0.5)) % 1.0

        if _on_light_body():
            # 亮底（米色、琥珀金）上要靠「深而艳」而不是「深而灰」拉开对比：
            # 饱和度给足，明度压在 0.57 上下。原来 sat 0.72 / val 0.44 会把
            # 彩虹洗成一片脏紫灰，在奶油米上几乎看不出是彩虹。
            sat, val = 0.92, 0.57 + t * 0.23
        else:
            sat, val = 0.96, 0.86 + t * 0.18
        r, g, b = colorsys.hsv_to_rgb(hue, sat, min(1.0, val))
        return QColor(int(r*255), int(g*255), int(b*255))

    def _draw_spectrum(self, p, sx, ex, base_y, max_h, s):
        # 空风格：什么都不画（Source 覆写会负责清掉旧画面）
        if self._viz_style < 0:
            return

        tw = ex-sx; n = min(60, len(self._bars)); self._bar_count = n

        # 整体呼吸：副歌时可视化区微微"胀"起来，安静段收一口气（约 ±3.5%）。
        # 幅度必须很小，大了就成了呼吸灯，抢柱子本身的动。
        max_h = max_h * (0.965 + 0.075 * max(0.0, min(1.0, self._breath)))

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
            # 峰值保持：柱顶上方一条细线，停一下再缓缓落下来。
            # 只有明显高于当前柱才画，否则会和柱顶重合成脏边。
            pk = int(self._peaks[i] * max_h)
            if pk > bh + 4:
                p.setBrush(QColor(c.red(),c.green(),c.blue(),215))
                p.drawRoundedRect(QRectF(bx, base_y-pk, bw, max(1.5, 1.8*s)), 1, 1)

    def _draw_radar(self, p, sx, ex, base_y, max_h, s, n, tw):
        """极坐标频谱：60 根柱子摊成一圈。

        原来是「从圆心拉一根线 + 尖端一个圆点」。问题在尺寸上：频谱带只有
        max_h≈78px 高，半径被压到 39px，60 根柱子的**弧长间距**只有
        2π·39/60 ≈ 4px，而尖端那个圆点直径是 2*(tw/n*0.55+4) ≈ 16px ——
        四倍于间距，相邻尖端必然互相盖住，整圈糊成一个彩色色球，这就是
        「黏在一起」。加大半径没用：再大就顶到上面的进度条。

        改成按**扇区**填色：每根柱子占 360/n 度的一个楔形，外沿随能量伸缩，
        楔形彼此严丝合缝、不会重叠。同一圈内不再有可变的"点"，稠密只是
        纹理稠密，不会糊成团。
        """
        cx = (sx + ex) / 2
        mr = min(tw, max_h) / 2 + int(3 * s)
        cy = base_y - mr - int(6 * s)
        ir = mr * 0.26                     # 中心留孔，给"雷达中心"一点余地
        ast = 2 * math.pi / n
        half = ast / 2

        # 不画底盘、不画刻度环：外圈那条线会把雷达"框住"，看着像给频谱
        # 套了个圆框。柱子本身就是形状，直接浮在机身上，和柱状图一致。
        p.setPen(Qt.PenStyle.NoPen)

        for i in range(n):
            t = self._bars[i]
            bl = ir + (mr - ir) * max(0.0, min(1.0, t))
            # 楔形比一格略宽 6%：相邻两块轻微重叠，抗锯齿的边缘就压在
            # 邻居的颜色上，而不是压在机身底色上 —— 否则 60 条细缝会把
            # 整圈颜色滤成一层橙灰。
            a0 = i * ast - math.pi / 2 - half
            a1 = a0 + ast * 1.06
            c = self._bar_color(i, t, n)
            path = QPainterPath()
            path.moveTo(cx + math.cos(a0) * ir, cy + math.sin(a0) * ir)
            path.lineTo(cx + math.cos(a0) * bl, cy + math.sin(a0) * bl)
            path.lineTo(cx + math.cos(a1) * bl, cy + math.sin(a1) * bl)
            path.lineTo(cx + math.cos(a1) * ir, cy + math.sin(a1) * ir)
            path.closeSubpath()
            p.setBrush(QColor(c.red(), c.green(), c.blue(), 255))
            p.drawPath(path)

        # 中心直接留空（露出机身色），连描边也不画 —— 任何一圈线都会重新
        # 变成"框"。60 个楔形的内角本来就切得整齐，不需要盖。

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
            # 峰值保持：镜像画法，上下各一条细线
            pk = int(self._peaks[i]*hh)
            if pk > bh + 4:
                lh_peak = max(1.5, 1.6*s)
                p.setBrush(QColor(c.red(),c.green(),c.blue(),200))
                p.drawRoundedRect(QRectF(bx, cy-pk, bw, lh_peak),1,1)
                p.drawRoundedRect(QRectF(bx, cy+pk-lh_peak, bw, lh_peak),1,1)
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

        # 背景（比原来稍微实一点：机身是亮的金属铭牌，alpha 200 时歌名压不住底）
        p.setPen(Qt.PenStyle.NoPen)
        grad = QLinearGradient(x0, 0, x0+sb_w, 0)
        grad.setColorAt(0,   QColor(18, 20, 27, 240))
        grad.setColorAt(0.85,QColor(26, 29, 38, 230))
        grad.setColorAt(1,   QColor(26, 29, 38,   0))
        p.fillRect(QRectF(x0, mg, sb_w, h-mg*2), grad)

        # 右边缘淡出
        edge_g = QLinearGradient(x0+sb_w-int(20*s), 0, x0+sb_w, 0)
        edge_g.setColorAt(0, QColor(0,0,0,0)); edge_g.setColorAt(1, QColor(0,0,0,0))
        p.fillRect(QRectF(x0+sb_w-int(20*s), mg, int(20*s), h-mg*2), edge_g)

        if not self.audio.playlist:
            if self._search_edit is not None:
                self._search_edit.setVisible(False)
            return

        # 当前视图：搜索时只含命中项，索引与歌单下标不再一一对应
        view      = self._pl_indices()
        self._pl_view = view
        total_all = len(self.audio.playlist)
        total     = len(view)
        searching = bool(self._search_text.strip())

        # 标题栏
        p.setFont(QFont("Microsoft YaHei", max(9,int(12*s))))
        p.setPen(QColor(200,190,160,180))
        # 缩进到 30（和歌名同一条基线）：机身圆角半径 22px，标题行 y≈24~46
        # 正好落在圆角的弧线里，靠得太左会把"播"字切掉半边。
        title = f"播放列表  ({total}/{total_all})" if searching else f"播放列表  ({total_all})"
        p.drawText(QRectF(x0+int(30*s), mg+int(6*s), sb_w-int(40*s), int(22*s)),
                   Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter, title)

        # 分隔线
        p.setPen(QPen(QColor(200,190,160,40),1))
        p.drawLine(int(x0+int(8*s)), int(mg+int(28*s)),
                   int(x0+sb_w-int(20*s)), int(mg+int(28*s)))

        # 搜索框：真正负责输入的是 QLineEdit 子控件，这里只算位置 + 托底描边
        search_h = int(22*s)
        search_y = mg + int(33*s)
        search_x = x0 + int(16*s)
        search_w = max(int(40*s), sb_w - int(48*s))
        self._search_rect = QRectF(search_x, search_y, search_w, search_h)
        if self._search_edit is not None:
            ed = self._search_edit
            # 侧边栏滑出时才露出来；太早显示会在机身外飘着一个输入框
            if frac > 0.15:
                ed.setGeometry(int(search_x), int(search_y), int(search_w), int(search_h))
                ed.setFont(QFont("Microsoft YaHei", max(8, int(10.5*s))))
                if not ed.isVisible():
                    ed.setVisible(True)
                ed.raise_()
            elif ed.isVisible():
                ed.clearFocus()
                ed.setVisible(False)

        # 歌曲列表
        item_h    = int(24*s)
        list_top  = search_y + search_h + int(7*s)
        list_h    = h - mg*2 - (list_top - mg) - int(8*s)
        visible_n = max(1, list_h // item_h)
        cur       = self.audio.current_index
        max_start = max(0, total - visible_n)

        # 当前曲目在视图里的位置（搜索过滤掉它时就是 -1）
        try:
            cur_pos = view.index(cur) if cur >= 0 else -1
        except ValueError:
            cur_pos = -1

        # 滚动位置：
        #   _pl_follow=True  —— 跟随当前曲目居中（默认，像以前一样）
        #   _pl_follow=False —— 用 _pl_scroll，滚轮能翻到后面的歌
        # 以前这里无条件用"以当前曲目居中"重算 scroll_start，等于每帧都把
        # 用户的滚动位置冲掉，所以永远只能看到当前曲目附近那几首。
        if self._pl_follow and cur_pos >= 0:
            scroll_start = min(max(0, cur_pos - visible_n // 2), max_start)
            self._pl_scroll = scroll_start
        else:
            scroll_start = max(0, min(self._pl_scroll, max_start))
            self._pl_scroll = scroll_start

        if total == 0:
            p.setFont(QFont("Microsoft YaHei", max(8,int(11*s))))
            p.setPen(QColor(170,165,155,140))
            p.drawText(QRectF(x0+int(18*s), list_top+int(18*s), sb_w-int(42*s), int(40*s)),
                       Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop,
                       f"没有找到含“{self._search_text.strip()}”的歌曲")

        p.setFont(QFont("Microsoft YaHei", max(8,int(11*s))))
        for vi in range(visible_n):
            vp = scroll_start + vi
            if vp >= total: break
            idx    = view[vp]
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

            # 序号（显示歌单里的原始序号，搜索时也能一眼对上是哪首）
            # macOS 没有 Consolas，Qt 会回退到更宽的等宽字体 —— 之前框宽 18px
            # 右对齐，两位数会被裁掉首位（"16" 只剩 "6"）。这里给足 26px，
            # 并把可用的等宽字体列出来，免得每次启动都走字体别名查找。
            nf = QFont()
            nf.setFamilies(["Menlo", "Consolas", "DejaVu Sans Mono", "Courier New"])
            nf.setPointSize(max(7, int(9*s)))
            p.setFont(nf)
            p.drawText(QRectF(x0+int(4*s), iy, int(26*s), item_h),
                       Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,
                       str(idx+1))
            # 歌名（截断）
            p.setFont(QFont("Microsoft YaHei", max(8,int(11*s))))
            p.drawText(QRectF(x0+int(36*s), iy, sb_w-int(64*s), item_h),
                       Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                       name)
            # 当前播放指示
            if is_cur:
                p.setFont(QFont("Segoe UI Symbol", max(7,int(9*s))))
                p.drawText(QRectF(x0+int(6*s), iy, int(18*s), item_h),
                           Qt.AlignmentFlag.AlignCenter, "▶")

        # 滚动条：列表装不下时出现，给"还能往下翻"一个可见线索
        if total > visible_n:
            # 放在渐变还没淡掉的区域（靠右太靠外就看不见了）
            bar_x = x0 + sb_w - int(28*s)
            bar_y = list_top
            bar_h = visible_n * item_h
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 30))
            p.drawRoundedRect(QRectF(bar_x, bar_y, int(4*s), bar_h), 2, 2)
            thumb_h = max(item_h * 1.2, bar_h * visible_n / total)
            frac    = scroll_start / max(1, max_start)
            ty      = bar_y + (bar_h - thumb_h) * frac
            p.setBrush(QColor(245, 225, 165, 200))
            p.drawRoundedRect(QRectF(bar_x, ty, int(4*s), thumb_h), 2, 2)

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
        """选文件夹并**追加**到歌单。

        以前这里是 load_folder()，一调用就整份替换：先开 A 文件夹、再开 B，
        A 的歌就被静默丢掉了 —— 用户说的"添加的歌单全丢了"有一半是这个。
        现在改成追加，想清空走右键菜单。
        """
        folder = QFileDialog.getExistingDirectory(self, "选择音乐文件夹（追加到歌单）")
        if not folder:
            return
        was_empty = not self.audio.playlist
        added = self.audio.add_paths([folder])
        if added > 0:
            if was_empty:
                self.audio.play_index(0)
                self._btn_play_text = "⏸"
            self._update_track_info()
            self._save_state()
            self._pl_follow = True
            self._sidebar_open = True      # 展开让人看到加进去了
            self.update()
        elif not self.audio.playlist:
            self._track_title = "未找到音乐文件"; self._track_artist = folder

    def _clear_playlist(self):
        """清空歌单（右键菜单）。连配置里的记录一起删掉，否则重启又回来。"""
        self.audio.stop()
        self.audio.set_playlist([])
        self._settings.remove("playlist_paths")
        self._settings.remove("last_index")
        self._track_title = "未播放"; self._track_artist = "请打开音乐文件夹"
        self._cover_pixmap = None
        self._lrc_lines = []
        self._lrc_idx   = -1
        self._btn_play_text = "▶"
        self._search_text = ""
        if self._search_edit is not None:
            self._search_edit.clear()   # 旧过滤条件留着，下次加歌会看不到新歌
        self.update()

    def contextMenuEvent(self, event):
        """右键菜单：在列表某一行上右键就针对那一首，其它地方是整体操作。"""
        # QContextMenuEvent 没有 position()（那是 QMouseEvent / QSinglePointEvent
        # 的接口），只有 pos()，返回整数 QPoint。这里写错会抛 AttributeError，
        # 而 PyQt 的事件处理函数抛出未捕获异常会直接 qFatal —— 表现就是
        # "右键一下，播放器整个退出"。
        pos = event.pos()
        posf = QPointF(pos)
        row = -1
        if (self._sidebar_frac > 0.3 and hasattr(self, "_sidebar_rect")
                and self._sidebar_rect.contains(posf)):
            ly = pos.y() - self._sidebar_list_y
            if ly >= 0:
                row = self._sidebar_scroll + int(ly // self._sidebar_item_h)
            view = self._pl_indices()
            if not (0 <= row < len(view)):
                row = -1

        menu = QMenu(self)
        if row >= 0:
            idx  = self._pl_indices()[row]
            name = Path(self.audio.playlist[idx]).stem
            if len(name) > 26:
                name = name[:25] + "…"
            title = menu.addAction(name)
            title.setEnabled(False)          # 只当标题用，不可点
            menu.addSeparator()
            menu.addAction("从列表移除", lambda: self._remove_index(idx))
            menu.addAction("在访达中显示", lambda: self._reveal_file(idx))
            menu.addSeparator()
        menu.addAction("添加文件夹…", self._open_folder)
        act = menu.addAction("清空播放列表", self._clear_playlist)
        act.setEnabled(bool(self.audio.playlist))
        menu.exec(event.globalPos())

    def _reveal_file(self, idx):
        pl = self.audio.playlist
        if 0 <= idx < len(pl):
            QProcess.startDetached("open", ["-R", pl[idx]])

    def _remove_index(self, idx):
        """从歌单里删掉一首。

        删的正好是正在放的那首时，把播放位置挪到后一首（保持原来的
        播放状态）；删别的歌时播放不能中断 —— 所以不能简单 set_playlist，
        那样会把当前索引清成 -1，正在响的歌立刻"变成没有曲目"。
        """
        if not (0 <= idx < len(self.audio.playlist)):
            return
        cur = self.audio.current_index
        was_playing = self.audio.playing
        self.audio.pop_index(idx)          # 内部已按规则调好当前索引

        if not self.audio.playlist:
            self.audio.stop()
            self._track_title  = "未播放"
            self._track_artist = "请打开音乐文件夹"
            self._cover_pixmap = None
            self._lrc_lines = []; self._lrc_idx = -1
            self._btn_play_text = "▶"
        elif idx == cur:
            self.audio.play_index(self.audio.current_index, autoplay=was_playing)
            self._update_track_info()
            self._btn_play_text = "⏸" if self.audio.playing else "▶"
        self._pl_follow = True
        self._save_state()
        self.update()

    def _play_pause(self):
        if not self.audio.playlist: self._open_folder(); return
        if not self.audio.playing and self.audio.current_index < 0:
            self.audio.play_index(0); self._update_track_info()
        else:
            self.audio.toggle()
        self._btn_play_text = "⏸" if self.audio.playing else "▶"
        self._media.sync()
        self.update()

    # ── 系统媒体键的回调：只做"让它播/让它停"，不反转状态 ──
    def _media_play(self):
        if self.audio.playing:
            return
        if self.audio.current_index < 0 and self.audio.playlist:
            self.audio.play_index(0); self._update_track_info()
        else:
            self.audio.toggle()
        self._btn_play_text = "⏸"
        self._media.sync(); self.update()

    def _media_pause(self):
        if not self.audio.playing:
            return
        self.audio.toggle()
        self._btn_play_text = "▶"
        self._media.sync(); self.update()

    def _next(self):
        if self.audio.playlist:
            self._pl_follow = True          # 切歌后列表重新跟随当前曲目
            self._start_transition()
            self.audio.next(); self._update_track_info()
            self._btn_play_text = "⏸"; self.update()

    def _prev(self):
        if self.audio.playlist:
            self._pl_follow = True          # 切歌后列表重新跟随当前曲目
            self._start_transition()
            self.audio.prev(); self._update_track_info()
            self._btn_play_text = "⏸"; self.update()

    def _auto_next(self):
        self._next()

    def _start_transition(self):
        """触发歌曲切换过渡动画"""
        self._transition    = self._TRANS_FRAMES
        self._title_slide_x = self.width() * 0.25

    def _cycle_color_mode(self):
        """按 C：柱子配色在「跟随皮肤」与「频段彩虹」之间切换，并记住选择。"""
        self._color_mode = 1 - getattr(self, "_color_mode", 1)
        self._settings.setValue("color_mode_v2", self._color_mode)
        self._toast("配色 · 频段彩虹" if self._color_mode else "配色 · 跟随皮肤")
        print(f"[配色] {'频段彩虹' if self._color_mode else '跟随皮肤'}", flush=True)
        self.repaint()

    def _cycle_viz(self):
        # -1(空) → 0 → 1 → ... → 6 → -1(空)，循环 8 档
        last = len(self._viz_methods) - 1
        self._viz_style = -1 if self._viz_style >= last else self._viz_style + 1
        # repaint() 同步整幅重绘，强制每个像素都用新帧覆写。
        self._particles = []             # 清除粒子位置缓存
        if hasattr(self, '_ptw'):
            del self._ptw                # 强制下次重建粒子
        self._toast("可视化 · " + self._VIZ_NAMES.get(self._viz_style, "关闭"))
        self.repaint()
        # 透明窗口上 repaint 只更新 backing store，合成 surface 仍缓存旧帧。
        # resize ±1px 强制重建 surface 丢弃缓存——这是之前验证过的清除手段。
        win = self.window()
        if win is not None and hasattr(win, 'invalidate_surface'):
            win.invalidate_surface()

    def _shift_lyrics(self, delta_ms):
        """按 [ / ] 微调歌词时间轴，步长 0.1 秒。

        正数是"让歌词提前出现"（把播放位置往未来看），负数是延后。
        没有歌词时也允许调，标签会说明，免得用户以为按键坏了。
        """
        self._lrc_offset = max(-8000, min(8000, self._lrc_offset + delta_ms))
        self._settings.setValue("lrc_offset", self._lrc_offset)
        sec = self._lrc_offset / 1000.0
        if not self._lrc_lines:
            self._toast(f"歌词偏移 {sec:+.1f}s（当前无歌词）")
        else:
            self._toast(f"歌词偏移 {sec:+.1f}s")
        # 立刻重算当前行，不用等下一帧的 tick
        if self._lrc_lines:
            self._lrc_idx = LrcParser.current_line(
                self._lrc_lines, self.audio.position() + self._lrc_offset)
        self.update()

    def _toggle_mute(self):
        self.audio.toggle_mute()
        self._toast("已静音" if self.audio.muted else "取消静音")
        self.update()

    def _toggle_always_on_top(self):
        """按 A：让窗口浮在最上层 / 回到普通层。"""
        win = self.window()
        if hasattr(win, "toggle_always_on_top"):
            win.toggle_always_on_top()

    def _toggle_sidebar(self):
        self._sidebar_open = not self._sidebar_open
        if self._sidebar_open:
            self._pl_follow = True          # 打开时先定位到正在播的那首
        elif self._search_edit is not None:
            self._search_edit.clearFocus()  # 收起来时别留着焦点吃键盘

    # ── 搜索 ──────────────────────────────────────────────────
    def _pl_indices(self):
        """当前列表要显示的曲目索引。

        没有搜索词时就是全部；有搜索词时按歌名/路径（含歌手目录）做
        不区分大小写的子串匹配，歌名命中的排在路径命中的前面，
        这样搜"真爱"时歌名以"真爱"开头的会比路径里恰好含这两个字的更靠前。

        结果按 (歌单长度, 搜索词) 缓存：侧边栏是逐帧重绘的，
        几千首的库每次都做一遍全表匹配没必要。
        """
        key = (len(self.audio.playlist), self._search_text)
        if getattr(self, "_pl_view_key", None) == key and self._pl_view_cache is not None:
            return self._pl_view_cache

        n = len(self.audio.playlist)
        q = self._search_text.strip().lower()
        if not q:
            out = list(range(n))
        else:
            by_name, by_path = [], []
            for i, path in enumerate(self.audio.playlist):
                fp = Path(path)
                if q in fp.stem.lower():
                    by_name.append(i)
                elif q in path.lower() or q in fp.parent.name.lower():
                    by_path.append(i)
            out = by_name + by_path

        self._pl_view_key   = key
        self._pl_view_cache = out
        return out

    def _on_search_changed(self, text):
        self._search_text = text
        if getattr(self, "_clear_act", None) is not None:
            self._clear_act.setVisible(bool(text))
        self._pl_follow = False     # 搜索时列表从第一条结果开始，别去追当前曲目
        self._pl_scroll = 0
        self._pl_view = self._pl_indices()   # 立刻刷新，别等下一帧 paint
        self.update()

    def _focus_search(self):
        """展开侧边栏并把焦点给搜索框（Cmd+F / “/” 触发）。"""
        if not self.audio.playlist or self._search_edit is None:
            return
        self._sidebar_open = True
        self._search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._search_edit.selectAll()

    def _play_row(self, view_pos):
        """按"列表里第几行"（而非歌单索引）播放——搜索后两者不再相等。"""
        view = self._pl_indices()      # 现算，避免用上一帧的过滤结果点错歌
        if 0 <= view_pos < len(view):
            self._start_transition()
            self.audio.play_index(view[view_pos])
            self._update_track_info()
            self._btn_play_text = "⏸"
            self._pl_follow = True      # 点过之后重新跟随选中的这首
            if self._search_edit is not None:
                self._search_edit.clearFocus()   # 交还焦点，空格才是播放/暂停
            self.update()
            return True
        return False

    def _play_first_match(self):
        """回车：播第一条结果，然后把焦点还给主界面（别一直卡在输入框里）。"""
        if not self._pl_view:
            return
        self._play_row(0)
        if self._search_edit is not None:
            self._search_edit.clearFocus()

    def _cycle_play_mode(self):
        self.audio.cycle_play_mode()
        self._settings.setValue("play_mode", self.audio.play_mode)
        self._toast(["播放模式 · 顺序", "播放模式 · 单曲循环",
                     "播放模式 · 随机"][self.audio.play_mode % 3])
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
            self._media.sync()      # 让系统那边的歌名跟着换

    def _save_state(self):
        """把整份歌单 + 当前曲目写进配置。

        以前只存"第一首歌所在的文件夹"，有两个致命问题：
          1. 文件夹按 rglob 递归收集，第一首歌可能在某个子目录里，重启后
             只加载那个子目录 —— 其余全丢；
          2. 拖入/多个文件夹拼起来的歌单根本不属于任何一个文件夹。
        改成直接存路径列表，怎么加的都能原样回来。
        """
        pl = self.audio.playlist
        if pl:
            self._settings.setValue("playlist_paths", list(pl))
            self._settings.setValue("last_index", self.audio.current_index)
            self._settings.setValue("last_folder", str(Path(pl[0]).parent))

    def _restore_state(self):
        paths = self._settings.value("playlist_paths") or []
        if isinstance(paths, str):
            paths = [paths]
        # 过滤掉已经被删掉/挪走的文件，剩下的保持原顺序
        paths = [p for p in paths if os.path.isfile(p)]

        if not paths:                      # 兼容旧版本只存过文件夹的情况
            folder = self._settings.value("last_folder")
            if folder and os.path.isdir(folder):
                self.audio.load_folder(folder)
                paths = list(self.audio.playlist)

        if paths:
            self.audio.set_playlist(paths)
            idx = self._settings.value("last_index", 0, type=int)
            # 只恢复"听到哪儿"，不自动开声
            self.audio.play_index(min(max(idx, 0), len(paths) - 1), autoplay=False)
            self._update_track_info()
            self._btn_play_text = "▶"; self.update(); return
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
            ly = pos.y() - self._sidebar_list_y
            if ly >= 0:
                # 点的是"列表里第几行"，搜索后要经 _pl_view 换算成歌单索引，
                # 直接拿行号当索引会在过滤状态下播到不相干的歌。
                self._play_row(self._sidebar_scroll + int(ly // self._sidebar_item_h))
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
            self._media.sync()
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
        self.audio.set_volume(frac); self._save_volume(); self.update()

    def _save_volume(self):
        try:
            # volume 是 property，不是方法 —— 别写成 volume()
            self._settings.setValue("volume", round(float(self.audio.volume), 3))
        except Exception:
            pass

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
            # 固定比例，不沿用拖动开始时的当前比例：否则第一版只要是被
            # 程序或旧配置带歪过一次，之后怎么拖都歪着走。
            ratio = 680 / 420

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
                vp  = self._sidebar_scroll+int(ly//self._sidebar_item_h) if ly >= 0 else -1
                view = self._pl_view or []
                hov = view[vp] if 0 <= vp < len(view) else -1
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

    def wheelEvent(self, event):
        """侧边栏展开时，滚轮翻歌单。

        以前没有这个函数，滚轮事件直接落到 Qt 默认实现（什么都不做），
        而列表又被强制"以当前曲目居中"，所以永远看不到后面的歌。
        """
        if self._sidebar_frac > 0.3:
            total = len(self._pl_view or self.audio.playlist)
            vis   = getattr(self, '_sidebar_vis_n', 1)
            if total > vis:
                dy = event.angleDelta().y()
                if dy != 0:
                    # 一次滚 3 行；dy>0 是往上滚（看更早的歌）
                    self._pl_follow = False
                    self._pl_scroll = max(0, min(self._pl_scroll + (-3 if dy > 0 else 3),
                                                 total - vis))
                    self.update()
                event.accept()
                return
        super().wheelEvent(event)

    # ── 拖入音频文件：追加到歌单 ──
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not files:
            return
        was_empty = not self.audio.playlist
        n = self.audio.add_paths(files)
        if n <= 0:
            return
        if was_empty:
            self.audio.play_index(0)
            self._btn_play_text = "⏸"
        self._update_track_info()
        self._save_state()
        self._pl_follow = True
        self._sidebar_open = True          # 展开列表，让"加进去了"看得见
        self.update()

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
        elif k == Qt.Key.Key_P:     self._cycle_skin()
        elif k == Qt.Key.Key_T:     self._cycle_body_tint()
        elif k == Qt.Key.Key_B:     self._cycle_body_material()
        elif k == Qt.Key.Key_L:     self._toggle_sidebar()
        elif k == Qt.Key.Key_R:     self._cycle_play_mode()
        elif k == Qt.Key.Key_C:     self._cycle_color_mode()
        elif k == Qt.Key.Key_V:     self._cycle_viz()
        elif k == Qt.Key.Key_A:     self._toggle_always_on_top()
        elif k == Qt.Key.Key_BracketLeft:  self._shift_lyrics(-100)   # [ 歌词提前
        elif k == Qt.Key.Key_BracketRight: self._shift_lyrics(+100)   # ] 歌词延后
        elif k == Qt.Key.Key_Slash: self._focus_search()      # “/” 直接搜
        elif k == Qt.Key.Key_Escape:                          # 收侧边栏 / 退搜索
            if not self._escape():
                super().keyPressEvent(event)                  # 没别的事就交回父类
            return
        elif k == Qt.Key.Key_F and (event.modifiers()
                                    & Qt.KeyboardModifier.ControlModifier):
            self._focus_search()                              # Cmd+F
        elif k == Qt.Key.Key_Up:
            self.audio.set_volume(min(1.0,self.audio.volume+0.05))
            self._save_volume(); self.update()
        elif k == Qt.Key.Key_Down:
            self.audio.set_volume(max(0.0,self.audio.volume-0.05))
            self._save_volume(); self.update()

    def shutdown(self):
        """退出前的收尾。

        注意：这段代码原来写在 CassettePlayer.closeEvent 里，但中央控件
        根本收不到窗口的 closeEvent —— 也就是说**它从来没执行过**。歌单能
        留在配置里，是因为切歌时顺手存了一次，不是靠这里。现在由
        MainWindow.closeEvent 显式调用。
        """
        self._save_state()
        self._save_volume()
        self.audio.stop()
        self._anim_timer.stop()
        try:
            self._media.clear()      # 退出后别在控制中心留一张死封面
        except Exception:
            pass

    def closeEvent(self, event):
        self.shutdown(); event.accept()


# ════════════════════════════════════════════════════════════
#  主窗口
# ════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    # 机身是 680×420 的固定版式：所有内部尺寸都按 w/680 这一个比例缩放，
    # 宽度和高度却是各自独立的。只要窗口被拉成别的比例，竖向空间先不够用
    # （进度条挤进磁带窗、时间码压住卷盘），反过来又会剩一大片死白。
    # 与其去做"任意比例下的响应式重排"——那要重写整套布局——不如把窗口
    # 钉在这个比例上：它本来就是个摆在桌面上的物件，不该被拉成各种形状。
    ASPECT_W, ASPECT_H = 680, 420
    MIN_W = 500

    def __init__(self):
        super().__init__()
        self._settings = QSettings("CassettePlayer", "CassettePlayer")
        self._ratio_guard = False       # 防止 resizeEvent 里的自我修正递归
        self.setMinimumSize(self.MIN_W,
                            round(self.MIN_W * self.ASPECT_H / self.ASPECT_W))
        self.resize(680, 420)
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
        self._always_on_top = bool(self._settings.value("always_on_top", False, type=bool))
        # 位置必须在这里恢复：setWindowFlags 会把窗口几何重置一遍，
        # 放在它之前恢复等于白恢复。
        self._restore_geometry()
        self.player = CassettePlayer()
        self.setCentralWidget(self.player)
        self._updateMask()

    def _restore_geometry(self):
        """恢复上次的窗口位置与大小。

        README 里一直写着"大小与设置会被记住"，但之前只实现了皮肤/歌单那几项，
        窗口每次启动都回到 680×420 的原点 —— 写了没做到，比不写更伤信任。
        """
        raw = self._settings.value("win_geometry")
        if raw is None:
            return
        try:
            self.restoreGeometry(raw)
        except Exception as e:
            print(f"[窗口] 几何恢复失败，用默认尺寸: {e}", flush=True)
            return
        # 外接屏拔掉后，上次的位置可能落在已经不存在的屏幕外 —— 那样窗口
        # 就"消失"了。检查一下中心点是否还落在某块屏幕上，不在就回默认。
        from PyQt6.QtGui import QGuiApplication
        c = self.geometry().center()
        for scr in QGuiApplication.screens():
            if scr.availableGeometry().contains(c):
                return
        self.move(120, 120)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 先纠比例，纠完的那次 resize 会再进来一遍做下面的收尾
        if self._lock_aspect():
            return
        self._updateMask()
        self._sync_appkit_frames()
        self.player._refresh_backdrop(force=True)

    def _lock_aspect(self):
        """把窗口钉回 680:420。返回 True 表示刚刚改过尺寸，本次事件作废。

        只做"高度跟着宽度走"这一件事。反过来（高度变、宽度跟）不行：
        用户拖的是右下角，宽高同时变，按宽度收敛最直观。
        """
        if self._ratio_guard:
            return False
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return False
        target_h = max(1, round(w * self.ASPECT_H / self.ASPECT_W))
        if abs(h - target_h) <= 1:
            return False
        self._ratio_guard = True
        try:
            self.resize(w, target_h)
        finally:
            self._ratio_guard = False
        return True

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
        self._apply_window_level()
        # 媒体键 / 正在播放只装一次（重复装会重复注册 action，按一次跳两首）
        if not getattr(self, "_media_installed", False):
            self._media_installed = True
            if self.player._media.install():
                self.player._media.sync()
        # 启动就把焦点交给播放器，否则第一下空格永远没反应
        self.player.setFocus()

    def _apply_window_level(self):
        """置顶开/关。用 NSWindow 的 level 直接改，不动 Qt 的 windowFlags。

        用 setWindowFlag(WindowStaysOnTopHint) 也能做，但那会重建 NSWindow：
        窗口先消失再出现、位置和焦点都可能丢，对一个摆在桌面上的物件来说
        太粗鲁。setLevel 只是改一个整数。
        """
        level = 3 if self._always_on_top else 0   # 3 = NSFloatingWindowLevel
        try:
            import objc
            from ctypes import c_void_p
            view = objc.objc_object(c_void_p=int(self.winId()))
            win = view.window()
            if win is not None:
                win.setLevel_(level)
                return True
        except Exception as e:
            print(f"[置顶] 设置失败: {e}", flush=True)
        # 没有 pyobjc 时的退路：走 Qt 的窗口标志（会重建窗口，聊胜于无）
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, self._always_on_top)
        self.show()
        return False

    def toggle_always_on_top(self):
        self._always_on_top = not self._always_on_top
        self._settings.setValue("always_on_top", self._always_on_top)
        self._apply_window_level()
        self.player._toast("置顶 · 开" if self._always_on_top else "置顶 · 关")
        return self._always_on_top

    def keyPressEvent(self, event):
        """兜底：焦点不在播放器上时（点过按钮、clearFocus 之后）把按键转给它。

        焦点在搜索框里则放行 —— 那时用户是在输入文字，不是在按快捷键。
        """
        fw = QApplication.focusWidget()
        if isinstance(fw, QLineEdit):
            super().keyPressEvent(event)
            return
        self.player.keyPressEvent(event)

    def closeEvent(self, event):
        """窗口关闭的唯一出口：存几何 + 让播放器收尾。

        中央控件的 closeEvent 不会被转发到这里，所以两边必须各自写。
        """
        self._settings.setValue("win_geometry", self.saveGeometry())
        self._settings.sync()
        self.player.shutdown()
        super().closeEvent(event)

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
    # PyQt 的默认行为是：事件处理函数里抛出的未捕获异常直接 qFatal，
    # 整个进程消失 —— 一个摆件程序因为某个边角 bug 就"右键一下就没了"，
    # 用户完全不知道发生了什么，也没法反馈。这里装一个标准 excepthook：
    # PyQt 检测到已安装就不再 abort，异常被打印而不是拖垮进程。
    def _hook(exc_type, exc, tb):
        import traceback
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        print(text, file=sys.stderr, flush=True)
        try:                          # 顺手落一份日志，甩不掉的偶发问题能查
            log = Path.home() / ".cassette_player.err.log"
            with open(log, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass

    sys.excepthook = _hook

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(pal.ColorRole.Window, QColor(10,12,20))
    app.setPalette(pal)
    w = MainWindow(); w.show()

    def _bye():
        """Cmd+Q 退出时不会走 closeEvent，这里兜一次底。

        不做的话，用 Cmd+Q 的人永远存不下窗口位置 —— 而 macOS 上
        用 Cmd+Q 结束一个后台小工具恰恰是最常见的动作。
        """
        try:
            w._settings.setValue("win_geometry", w.saveGeometry())
            w._settings.sync()
            w.player.shutdown()
        except Exception:
            pass

    app.aboutToQuit.connect(_bye)
    sys.exit(app.exec())

if __name__ == "__main__":
    main()