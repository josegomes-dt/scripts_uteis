import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


class ImageRegionRotator:
    def __init__(self, root):
        self.root = root
        self.root.title("Seletor de Regiões - Rotação 180°")

        self.image = None
        self.photo = None
        self.regions = []
        self.start_x = self.start_y = 0
        self.current_rect = None
        self.scale = 1.0

        self._build_ui()

    def _build_ui(self):
        toolbar = tk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        tk.Button(toolbar, text="Abrir Imagem", command=self.open_image).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Desfazer Última Seleção", command=self.undo_last).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Limpar Seleções", command=self.clear_regions).pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Aplicar e Salvar", command=self.apply_and_save).pack(side=tk.LEFT, padx=2)

        self.label_info = tk.Label(toolbar, text="Nenhuma imagem carregada", fg="gray")
        self.label_info.pack(side=tk.RIGHT, padx=10)

        frame = tk.Frame(self.root)
        frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(frame, cursor="crosshair", bg="#2b2b2b")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar_y = tk.Scrollbar(frame, orient=tk.VERTICAL, command=self.canvas.yview)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        scrollbar_x = tk.Scrollbar(self.root, orient=tk.HORIZONTAL, command=self.canvas.xview)
        scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)

        self.canvas.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Imagens", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("Todos", "*.*")]
        )
        if not path:
            return

        self.image = Image.open(path).convert("RGB")
        self.regions = []
        self.scale = self._fit_scale()
        self._render_image()
        self.label_info.config(
            text=f"{self.image.width}x{self.image.height}px  |  {path.split('/')[-1]}",
            fg="black"
        )

    def _fit_scale(self):
        screen_w = self.root.winfo_screenwidth() - 50
        screen_h = self.root.winfo_screenheight() - 150
        scale_w = screen_w / self.image.width
        scale_h = screen_h / self.image.height
        return min(1.0, scale_w, scale_h)

    def _render_image(self):
        display = self.image.resize(
            (int(self.image.width * self.scale), int(self.image.height * self.scale)),
            Image.LANCZOS
        )
        self.photo = ImageTk.PhotoImage(display)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, display.width, display.height))
        self._draw_regions()

    def _draw_regions(self):
        for i, (x1, y1, x2, y2) in enumerate(self.regions):
            sx1, sy1 = int(x1 * self.scale), int(y1 * self.scale)
            sx2, sy2 = int(x2 * self.scale), int(y2 * self.scale)
            self.canvas.create_rectangle(sx1, sy1, sx2, sy2, outline="red", width=2)
            self.canvas.create_text(
                sx1 + 4, sy1 + 4, text=str(i + 1), fill="yellow",
                anchor=tk.NW, font=("Arial", 10, "bold")
            )

    def on_press(self, event):
        if self.image is None:
            return
        self.start_x = self.canvas.canvasx(event.x)
        self.start_y = self.canvas.canvasy(event.y)
        self.current_rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y,
            outline="blue", width=2, dash=(4, 4)
        )

    def on_drag(self, event):
        if self.current_rect is None:
            return
        cur_x = self.canvas.canvasx(event.x)
        cur_y = self.canvas.canvasy(event.y)
        self.canvas.coords(self.current_rect, self.start_x, self.start_y, cur_x, cur_y)

    def on_release(self, event):
        if self.current_rect is None or self.image is None:
            return

        end_x = self.canvas.canvasx(event.x)
        end_y = self.canvas.canvasy(event.y)
        self.canvas.delete(self.current_rect)
        self.current_rect = None

        x1 = int(min(self.start_x, end_x) / self.scale)
        y1 = int(min(self.start_y, end_y) / self.scale)
        x2 = int(max(self.start_x, end_x) / self.scale)
        y2 = int(max(self.start_y, end_y) / self.scale)

        # Clamp aos limites da imagem
        x1 = max(0, min(x1, self.image.width))
        y1 = max(0, min(y1, self.image.height))
        x2 = max(0, min(x2, self.image.width))
        y2 = max(0, min(y2, self.image.height))

        if x2 - x1 < 5 or y2 - y1 < 5:
            return  # Ignora seleções muito pequenas

        self.regions.append((x1, y1, x2, y2))
        self._render_image()

    def undo_last(self):
        if self.regions:
            self.regions.pop()
            if self.image:
                self._render_image()

    def clear_regions(self):
        self.regions.clear()
        if self.image:
            self._render_image()

    def apply_and_save(self):
        if self.image is None:
            messagebox.showwarning("Atenção", "Carregue uma imagem primeiro.")
            return
        if not self.regions:
            messagebox.showwarning("Atenção", "Selecione ao menos uma região.")
            return

        result = self.image.copy()
        for x1, y1, x2, y2 in self.regions:
            crop = result.crop((x1, y1, x2, y2))
            rotated = crop.rotate(180)
            result.paste(rotated, (x1, y1))

        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"), ("Todos", "*.*")]
        )
        if not save_path:
            return

        result.save(save_path)
        messagebox.showinfo("Sucesso", f"Imagem salva em:\n{save_path}")

        # Atualiza visualização com resultado
        self.image = result
        self.regions = []
        self._render_image()


if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("900x700")
    app = ImageRegionRotator(root)
    root.mainloop()
