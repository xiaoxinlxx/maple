"""GUI for stitching overlapping MapleStory screenshots into a clean map image."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk


class PanoramaMaker:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("冒险岛地图全景图制作器")
        root.geometry("1120x800")
        self.files: list[str] = []
        self.result: np.ndarray | None = None
        self.clean_mask: np.ndarray | None = None
        self.display_scale = 1.0
        self.brush_radius = tk.IntVar(value=20)
        self.painting = False
        self.photo = None
        self.crop = tk.DoubleVar(value=0.0)
        self.status = tk.StringVar(value="添加按相邻顺序拍摄、彼此有重叠的地图截图。")
        self._ui()

    def _ui(self) -> None:
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="添加截图…", command=self.add).pack(side="left")
        ttk.Button(bar, text="移除选中", command=self.remove).pack(side="left", padx=5)
        ttk.Button(bar, text="清空", command=self.clear).pack(side="left")
        ttk.Label(bar, text="截图裁边比例").pack(side="left", padx=(20, 5))
        ttk.Scale(bar, from_=0, to=0.25, variable=self.crop, length=160).pack(side="left")
        ttk.Label(bar, text="（去除血条、技能栏等边缘 UI；所有截图应用相同裁边）").pack(side="left", padx=5)
        self.listbox = tk.Listbox(self.root, height=6, selectmode=tk.EXTENDED)
        self.listbox.pack(fill="x", padx=8)
        actions = ttk.Frame(self.root, padding=8)
        actions.pack(fill="x")
        self.stitch_button = ttk.Button(actions, text="拼接全景图", command=self.stitch)
        self.stitch_button.pack(side="left")
        self.save_button = ttk.Button(actions, text="导出 PNG…", command=self.save, state="disabled")
        self.save_button.pack(side="right", padx=6)
        ttk.Button(actions, text="修补标记", command=self.inpaint).pack(side="right", padx=4)
        ttk.Button(actions, text="清除标记", command=self.clear_marks).pack(side="right", padx=4)
        ttk.Label(actions, text="笔刷半径").pack(side="right", padx=4)
        ttk.Spinbox(actions, from_=4, to=80, textvariable=self.brush_radius, width=5).pack(side="right")
        ttk.Label(actions, textvariable=self.status).pack(side="left", padx=12)
        self.preview = ttk.Label(self.root, text="预览", anchor="center")
        self.preview.pack(fill="both", expand=True, padx=8, pady=8)
        self.preview.bind("<ButtonPress-1>", self.paint_start)
        self.preview.bind("<B1-Motion>", self.paint_move)
        self.preview.bind("<ButtonRelease-1>", self.paint_end)
        ttk.Label(self.root, text="拼接后在角色、怪物、掉落物或文字上按住左键涂抹红色标记，再点“修补标记”。检查结果后可继续标记修补。", wraplength=1080).pack(fill="x", padx=10, pady=(0, 8))

    def add(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        for path in paths:
            if path not in self.files:
                self.files.append(path)
                self.listbox.insert("end", Path(path).name)
        self.result = None
        self.clean_mask = None
        self.save_button.configure(state="disabled")

    def remove(self) -> None:
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
            del self.files[index]
        self.result = None
        self.clean_mask = None
        self.save_button.configure(state="disabled")

    def clear(self) -> None:
        self.files.clear()
        self.listbox.delete(0, "end")
        self.result = None
        self.preview.configure(image="", text="预览")
        self.save_button.configure(state="disabled")

    def stitch(self) -> None:
        if len(self.files) < 2:
            messagebox.showinfo("需要多张截图", "至少添加两张有重叠区域的截图。")
            return
        self.stitch_button.configure(state="disabled")
        self.status.set("正在分析重叠区域并拼接…")
        threading.Thread(target=self._stitch_worker, args=(self.files.copy(), float(self.crop.get())), daemon=True).start()

    def _stitch_worker(self, files: list[str], ratio: float) -> None:
        try:
            images = []
            for file in files:
                # cv2.imread does not reliably handle Unicode paths on Windows.
                image_bytes = np.fromfile(file, dtype=np.uint8)
                image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"无法读取图片：{file}")
                h, w = image.shape[:2]
                dx, dy = int(w * ratio), int(h * ratio)
                if dx * 2 >= w or dy * 2 >= h:
                    raise ValueError("裁边比例过大。")
                images.append(image[dy:h-dy or h, dx:w-dx or w])
            stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
            status, panorama = stitcher.stitch(images)
            if status != cv2.Stitcher_OK:
                hints = {1: "图片无法对齐。请确保截图有足够重叠、顺序相邻且缩放一致。", 2: "未能估计相机参数。请使用同一分辨率、同一缩放下的截图。"}
                raise RuntimeError(hints.get(status, f"拼接失败（OpenCV 状态码 {status}）。请增加重叠截图或调整裁边比例。"))
            # Remove black borders produced by panorama warping.
            gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
            mask = (gray > 2).astype(np.uint8)
            points = cv2.findNonZero(mask)
            if points is not None:
                x, y, w, h = cv2.boundingRect(points)
                panorama = panorama[y:y+h, x:x+w]
            self.result = panorama
            self.clean_mask = np.zeros(panorama.shape[:2], dtype=np.uint8)
            self.root.after(0, self._show_result)
        except Exception as exc:
            self.root.after(0, lambda msg=str(exc): self._failed(msg))

    def _show_result(self) -> None:
        image = cv2.cvtColor(self.result, cv2.COLOR_BGR2RGB)
        if self.clean_mask is not None and np.any(self.clean_mask):
            selected = self.clean_mask > 0
            image[selected] = (image[selected] * 0.4 + np.array([255, 40, 40]) * 0.6).astype(np.uint8)
        pil = Image.fromarray(image)
        self.display_scale = min(1500 / pil.width, 950 / pil.height, 1.0)
        pil = pil.resize((max(1, int(pil.width * self.display_scale)), max(1, int(pil.height * self.display_scale))))
        self.photo = ImageTk.PhotoImage(pil)
        self.preview.configure(image=self.photo, text="")
        h, w = self.result.shape[:2]
        self.status.set(f"全景图 {w} × {h}。涂抹要清除的内容。")
        self.save_button.configure(state="normal")
        self.stitch_button.configure(state="normal")

    def paint_start(self, event) -> None:
        self.painting = True
        self._paint(event.x, event.y)

    def paint_move(self, event) -> None:
        if self.painting:
            self._paint(event.x, event.y)

    def paint_end(self, _event) -> None:
        self.painting = False

    def _paint(self, x: int, y: int) -> None:
        if self.result is None or self.clean_mask is None:
            return
        px, py = int(x / self.display_scale), int(y / self.display_scale)
        radius = max(3, int(self.brush_radius.get() / self.display_scale))
        cv2.circle(self.clean_mask, (px, py), radius, 255, -1)
        self._show_result()

    def clear_marks(self) -> None:
        if self.clean_mask is not None:
            self.clean_mask[:] = 0
            self._show_result()

    def inpaint(self) -> None:
        if self.result is None or self.clean_mask is None or not np.any(self.clean_mask):
            messagebox.showinfo("没有标记区域", "先在预览里涂抹要清除的物体或文字。")
            return
        radius = max(3, int(self.brush_radius.get() / max(self.display_scale, 0.1) / 2))
        self.result = cv2.inpaint(self.result, self.clean_mask, radius, cv2.INPAINT_TELEA)
        self.clean_mask[:] = 0
        self._show_result()
        self.status.set("修补完成；如有残留，可继续标记并再次修补。")

    def _failed(self, message: str) -> None:
        self.status.set("拼接未完成。")
        self.stitch_button.configure(state="normal")
        messagebox.showerror("拼接失败", message)

    def save(self) -> None:
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="map_panorama.png")
        if path:
            if not cv2.imwrite(path, self.result):
                messagebox.showerror("导出失败", "无法写入目标文件。")
                return
            self.status.set(f"已导出：{path}")


if __name__ == "__main__":
    root = tk.Tk()
    PanoramaMaker(root)
    root.mainloop()
