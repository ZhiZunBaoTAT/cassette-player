#!/usr/bin/env python3
"""毛坯回归：把所有外观/配色/可视化都真渲染一遍，再拿真实按键走一遍快捷键。

为什么要有这个东西：这个项目的验证一直靠"改完手写一个 /tmp 脚本、看一眼
截图"，每次都要重写，而且改过的地方全凭记忆。这个脚本把两件最容易被改坏
的事固定下来 ——

  1. 任意「皮肤 × 配色 × 可视化」组合都能画出来，不抛异常、不画成空白；
  2. 快捷键真的通过事件系统生效（不是直接调函数，那样会漏掉焦点问题 ——
     就是有过一次所有快捷键都没生效、而直接调函数却"通"的经历）。

用法：
    python3 tests/smoke.py            # 只跑检查，约 40 秒
    python3 tests/smoke.py --shots    # 顺便把组合图存到 /tmp/cassette_shots
退出码 0 = 全过，1 = 有失败项。
"""

import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

os.environ.setdefault("QT_PLUGIN_PATH",
                      "/opt/anaconda3/lib/python3.13/site-packages/PyQt6/Qt6/plugins")

from PyQt6.QtWidgets import QApplication, QMenu
from PyQt6.QtCore import QSettings, Qt, QPoint, QPointF, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtGui import QImage, QContextMenuEvent

import main as mod

FAILS = []


def check(name, ok, detail=""):
    print(("  ✓ " if ok else "  ✗ ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)
    return ok


def pump(sec=0.0):
    """跑事件循环。模态/定时器/布局都要靠它推进。"""
    end = time.monotonic() + sec
    while True:
        QApplication.processEvents()
        if time.monotonic() >= end:
            break
        time.sleep(0.005)


def image_has_content(im: QImage) -> bool:
    """粗判"画出来了"：采样几十个点，颜色不能全一样。"""
    seen = set()
    for i in range(1, 20):
        for j in range(1, 20):
            c = im.pixel(im.width() * i // 20, im.height() * j // 20)
            seen.add(c)
            if len(seen) > 3:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", action="store_true", help="把组合截图存到 /tmp/cassette_shots")
    args = ap.parse_args()

    app = QApplication(sys.argv[:1])

    # 测试会改真实配置：先整份存下来，结束时原样写回
    S = QSettings("CassettePlayer", "CassettePlayer")
    keys = ["playlist_paths", "last_index", "last_folder", "skin_idx", "skin_tone",
            "viz_style", "body_tint", "color_mode_v2", "volume", "win_geometry",
            "always_on_top", "lrc_offset", "play_mode"]
    backup = {k: (S.value(k) if S.contains(k) else None) for k in keys}

    outdir = "/tmp/cassette_shots"
    if args.shots:
        os.makedirs(outdir, exist_ok=True)

    try:
        print("\n[1] 启动")
        w = mod.MainWindow()
        w.show()
        p = w.player
        pump(0.3)
        check("窗口起来了", w.isVisible())
        check("默认比例 680:420",
              abs(w.width() / w.height() - 680 / 420) < 0.01,
              f"{w.width()}x{w.height()}")

        print("\n[2] 宽高比锁定")
        for (rw, rh) in [(900, 340), (520, 330), (1000, 900)]:
            w.resize(rw, rh)
            pump(0.15)
            ratio = w.width() / w.height()
            check(f"请求 {rw}x{rh} 后仍为 680:420",
                  abs(ratio - 680 / 420) < 0.02,
                  f"实际 {w.width()}x{w.height()} ({ratio:.3f})")
        w.resize(680, 420)
        pump(0.15)

        print("\n[3] 载入音频")
        demo = "/tmp/demo_music/光年之外.mp3"
        if os.path.isfile(demo):
            p.audio.set_playlist([demo])
            p.audio.play_index(0, autoplay=False)
            p._update_track_info()
            pump(0.5)
            check("曲目信息已读取", bool(p._track_title), p._track_title)
        else:
            print("  ! 没有演示音频，跳过（频谱会用随机数据）")

        print("\n[4] 皮肤 × 配色 × 可视化 全组合渲染")
        combos = 0
        bad = []
        for si in range(len(mod.SKINS)):
            for cm in (0, 1):
                for vi in range(-1, len(p._viz_methods)):
                    mod._set_skin(si, 1)
                    p._color_mode = cm
                    p._viz_style = vi
                    p._bars = [0.02 + (i % 7) / 9.0 for i in range(p._bar_count)]
                    p._peaks = list(p._bars)
                    try:
                        p.repaint()
                        pump(0.01)
                        im = p.grab().toImage()
                        combos += 1
                        if not image_has_content(im):
                            bad.append((mod.SKINS[si]["name"], cm, vi))
                        if args.shots and cm == 1 and vi in (-1, 0, 1, 2, 3, 4, 5, 6):
                            im.save(f"{outdir}/{si:02d}_{vi + 1}.png")
                    except Exception as e:      # noqa: BLE001
                        bad.append((mod.SKINS[si]["name"], cm, vi, repr(e)))
        check(f"{combos} 种组合全部渲染成功", not bad, str(bad[:3]))

        print("\n[5] 快捷键走真实按键事件")
        mod._set_skin(0, 1)
        p._viz_style = 0
        p._color_mode = 1
        p.setFocus()
        pump(0.05)

        sk0 = p._skin_idx
        QTest.keyClick(p, Qt.Key.Key_P)
        pump(0.05)
        check("P 换皮肤", p._skin_idx == (sk0 + 1) % len(mod.SKINS),
              f"{sk0} → {p._skin_idx}")

        cm0 = p._color_mode
        QTest.keyClick(p, Qt.Key.Key_C)
        pump(0.05)
        check("C 换配色", p._color_mode != cm0)
        QTest.keyClick(p, Qt.Key.Key_C)

        v0 = p._viz_style
        QTest.keyClick(p, Qt.Key.Key_V)
        pump(0.05)
        check("V 换可视化", p._viz_style != v0)

        aot0 = w._always_on_top
        QTest.keyClick(p, Qt.Key.Key_A)
        pump(0.05)
        check("A 切换置顶", w._always_on_top != aot0)
        QTest.keyClick(p, Qt.Key.Key_A)

        QTest.keyClick(p, Qt.Key.Key_L)
        pump(0.5)
        check("L 展开侧边栏", p._sidebar_open and p._sidebar_frac > 0.3,
              f"frac={p._sidebar_frac:.2f}")
        QTest.keyClick(p, Qt.Key.Key_Escape)
        pump(0.5)
        check("Esc 收起侧边栏", not p._sidebar_open)

        off0 = p._lrc_offset
        QTest.keyClick(p, Qt.Key.Key_BracketRight)
        pump(0.05)
        check("[ / ] 调歌词偏移", p._lrc_offset == off0 + 100, f"{p._lrc_offset}")

        print("\n[5b] 右键菜单")
        # 右键曾经直接把播放器带走：contextMenuEvent 里写成 event.position()
        # （QContextMenuEvent 只有 pos()），而 PyQt 里事件处理函数抛出的异常
        # 会走 qFatal —— 现象就是"右键一下，窗口整个消失"。顺带还有个
        # QRectF.contains(QPoint) 的类型不匹配。两个都靠这里兜住。
        def popup(x, y):
            seen = []

            def grab():
                for wd in app.topLevelWidgets():
                    if isinstance(wd, QMenu) and wd.isVisible():
                        seen.append([a.text() for a in wd.actions()
                                     if not a.isSeparator()])
                        wd.close()

            ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse,
                                   QPoint(x, y), p.mapToGlobal(QPoint(x, y)))
            QTimer.singleShot(500, grab)
            app.sendEvent(p, ev)
            pump(0.05)
            return seen[-1] if seen else None

        acts = popup(int(p.width() * 0.6), int(p.height() * 0.45))
        check("机身右键弹出菜单", bool(acts) and "清空播放列表" in acts, str(acts))

        p._sidebar_open = True
        p._sidebar_frac = 1.0
        pump(0.1)
        p.repaint()
        pump(0.05)
        rect = getattr(p, "_sidebar_rect", None)
        acts2 = None
        if rect is not None:
            ly = p._sidebar_list_y + p._sidebar_item_h * 0.5
            acts2 = popup(int(rect.left() + rect.width() * 0.5), int(ly))
        check("侧边栏行上右键有单曲操作",
              bool(acts2) and "从列表移除" in acts2, str(acts2))
        p._sidebar_open = False
        p._sidebar_frac = 0.0
        pump(0.05)

        print("\n[6] 暂停降帧")
        if os.path.isfile(demo):
            p.audio._player.play()
            pump(0.4)
            p.audio._player.pause()
            # 柱子回落 + 峰值下坠 + 音符淡出，给它 4 秒收敛
            pump(4.2)
            check("静止后降到 10fps（100ms）",
                  p._anim_timer.interval() == p._IDLE_INTERVAL,
                  f"interval={p._anim_timer.interval()}")
            p.audio._player.play()
            pump(0.2)
            check("一按播放立刻恢复帧率",
                  p._anim_timer.interval() == p._tick_interval,
                  f"interval={p._anim_timer.interval()}")
            p.audio.stop()
        else:
            print("  ! 无音频，跳过")

        print("\n[7] 设置读写")
        p.audio.set_volume(0.42)
        p._save_volume()
        S.sync()
        q = QSettings("CassettePlayer", "CassettePlayer")
        check("音量写入配置", abs(float(q.value("volume", 0)) - 0.42) < 0.01,
              str(q.value("volume")))

        p._settings.setValue("win_geometry", w.saveGeometry())
        p._settings.sync()
        w2 = mod.MainWindow()
        w2.show(); pump(0.2)
        check("窗口几何能恢复",
              abs(w2.width() - w.width()) <= 2 and abs(w2.height() - w.height()) <= 2,
              f"{w2.width()}x{w2.height()} vs {w.width()}x{w.height()}")
        w2.close()
        pump(0.1)

    finally:
        try:
            w.close()
        except Exception:
            pass
        for k, v in backup.items():
            if v is None:
                S.remove(k)
            else:
                S.setValue(k, v)
        S.sync()

    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项：" + "、".join(FAILS))
        return 1
    print("全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
