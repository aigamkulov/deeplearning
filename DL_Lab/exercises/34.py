import os
import gzip
import urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Web serverda grafiklarni oynasiz PNG faylga chiqarish
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.widgets import Button


# =============================================================================
# 1-QISM: QATLAMLAR VA MATEMATIK OPERATORLAR
# =============================================================================

class Conv2D:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = self.kw = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        
        # He / Kaiming normal initsializatsiyasi
        scale = np.sqrt(2.0 / (in_channels * self.kh * self.kw))
        self.W = np.random.randn(out_channels, in_channels, self.kh, self.kw) * scale
        self.b = np.zeros(out_channels)
        
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None

    def _pad(self, X: np.ndarray) -> np.ndarray:
        if self.padding == 0:
            return X
        return np.pad(
            X, 
            ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), 
            mode='constant'
        )

    def forward(self, X: np.ndarray) -> np.ndarray:
        N, C, H, W = X.shape
        H_out = (H + 2 * self.padding - self.kh) // self.stride + 1
        W_out = (W + 2 * self.padding - self.kw) // self.stride + 1
        
        X_pad = self._pad(X)
        out = np.zeros((N, self.out_channels, H_out, W_out), dtype=X.dtype)
        
        for h in range(H_out):
            hs = h * self.stride
            he = hs + self.kh
            for w in range(W_out):
                ws = w * self.stride
                we = ws + self.kw
                X_slice = X_pad[:, :, hs:he, ws:we]
                for c in range(self.out_channels):
                    out[:, c, h, w] = np.sum(X_slice * self.W[c], axis=(1, 2, 3)) + self.b[c]
                    
        self.cache = (X, X_pad)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        X, X_pad = self.cache
        N, C, H, W = X.shape
        _, _, H_out, W_out = d_out.shape
        
        dX_pad = np.zeros_like(X_pad)
        self.dW.fill(0.0)
        self.db[:] = np.sum(d_out, axis=(0, 2, 3))
        
        for h in range(H_out):
            hs = h * self.stride
            he = hs + self.kh
            for w in range(W_out):
                ws = w * self.stride
                we = ws + self.kw
                X_slice = X_pad[:, :, hs:he, ws:we]
                for c in range(self.out_channels):
                    grad = d_out[:, c, h, w, np.newaxis, np.newaxis, np.newaxis]
                    self.dW[c] += np.sum(X_slice * grad, axis=0)
                    dX_pad[:, :, hs:he, ws:we] += self.W[c] * grad
                    
        if self.padding > 0:
            return dX_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dX_pad


class ReLU:
    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache = X
        return np.maximum(0, X)
    
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out * (self.cache > 0)


class MaxPool2D:
    def __init__(self, size: int = 2, stride: int = 2):
        self.size = size
        self.stride = stride
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        N, C, H, W = X.shape
        H_out = (H - self.size) // self.stride + 1
        W_out = (W - self.size) // self.stride + 1
        out = np.zeros((N, C, H_out, W_out), dtype=X.dtype)
        
        for h in range(H_out):
            hs = h * self.stride
            he = hs + self.size
            for w in range(W_out):
                ws = w * self.stride
                we = ws + self.size
                out[:, :, h, w] = np.max(X[:, :, hs:he, ws:we], axis=(2, 3))
                
        self.cache = X
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        X = self.cache
        N, C, H, W = X.shape
        _, _, H_out, W_out = d_out.shape
        dX = np.zeros_like(X)
        
        for h in range(H_out):
            hs = h * self.stride
            he = hs + self.size
            for w in range(W_out):
                ws = w * self.stride
                we = ws + self.size
                window = X[:, :, hs:he, ws:we]
                max_val = np.max(window, axis=(2, 3), keepdims=True)
                mask = (window == max_val)
                mask = mask / np.sum(mask, axis=(2, 3), keepdims=True)
                dX[:, :, hs:he, ws:we] += mask * d_out[:, :, h, w, np.newaxis, np.newaxis]
                
        return dX


class Flatten:
    def forward(self, X: np.ndarray) -> np.ndarray:
        self.orig_shape = X.shape
        return X.reshape(X.shape[0], -1)
    
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out.reshape(self.orig_shape)


class Dense:
    def __init__(self, in_features: int, out_features: int):
        scale = np.sqrt(2.0 / in_features)
        self.W = np.random.randn(in_features, out_features) * scale
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache = X
        return X @ self.W + self.b

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        X = self.cache
        self.dW[:] = X.T @ d_out
        self.db[:] = np.sum(d_out, axis=0)
        return d_out @ self.W.T


class SoftmaxCrossEntropy:
    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        self.logits = logits
        self.y = y
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        self.probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        
        N = logits.shape[0]
        loss = -np.mean(np.log(self.probs[np.arange(N), y] + 1e-12))
        return float(loss)

    def backward(self) -> np.ndarray:
        N = self.logits.shape[0]
        d_logits = self.probs.copy()
        d_logits[np.arange(N), self.y] -= 1.0
        return d_logits / N


class MomentumSGD:
    def __init__(self, params_and_grads: list, lr: float = 0.02, momentum: float = 0.9):
        self.params_and_grads = params_and_grads
        self.lr = lr
        self.momentum = momentum
        self.velocities = [np.zeros_like(p) for p, _ in self.params_and_grads]

    def step(self):
        for i, (param, grad) in enumerate(self.params_and_grads):
            self.velocities[i] = self.momentum * self.velocities[i] + self.lr * grad
            param -= self.velocities[i]


# =============================================================================
# 2-QISM: MODEL VA SERIALIZATSIYA
# =============================================================================

class SimpleCNN:
    def __init__(self):
        self.conv = Conv2D(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.relu = ReLU()
        self.pool = MaxPool2D(size=2, stride=2)
        self.flatten = Flatten()
        self.dense = Dense(in_features=8 * 14 * 14, out_features=10)
        
        self.layers = [self.conv, self.relu, self.pool, self.flatten, self.dense]

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_loss: np.ndarray):
        grad = d_loss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def get_params_and_grads(self):
        return [
            (self.conv.W, self.conv.dW),
            (self.conv.b, self.conv.db),
            (self.dense.W, self.dense.dW),
            (self.dense.b, self.dense.db)
        ]

    def state_dict(self) -> dict:
        return {
            "conv.W": self.conv.W,
            "conv.b": self.conv.b,
            "dense.W": self.dense.W,
            "dense.b": self.dense.b,
        }

    def load_state_dict(self, state_dict: dict):
        targets = self.state_dict()
        for k, target in targets.items():
            if k not in state_dict:
                raise KeyError(f"Topilmadi: {k}")
            if target.shape != state_dict[k].shape:
                raise ValueError(f"Shakl nomutanosibligi ({k}): {target.shape} vs {state_dict[k].shape}")
            target[:] = state_dict[k]

    def save_weights(self, filepath: str):
        dir_name = os.path.dirname(filepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        np.savez_compressed(filepath, **self.state_dict())
        print(f"[Saqlandi] Model vaznlari yozildi: {filepath}")

    def load_weights(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Fayl topilmadi: {filepath}")
        with np.load(filepath) as data:
            self.load_state_dict({k: data[k] for k in data.files})
        print(f"[Yuklandi] Model vaznlari tiklandi: {filepath}")


# =============================================================================
# 3-QISM: MA'LUMOTLAR QUVURI (DATASET VA DATALOADER)
# =============================================================================

class MNISTPipeline:
    BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    FILES = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_lbl": "t10k-labels-idx1-ubyte.gz",
    }

    @staticmethod
    def download_and_extract(data_dir: str = "./data/mnist"):
        os.makedirs(data_dir, exist_ok=True)
        for key, fname in MNISTPipeline.FILES.items():
            fpath = os.path.join(data_dir, fname)
            if not os.path.exists(fpath):
                print(f"[Yuklanmoqda] {MNISTPipeline.BASE_URL + fname} ...")
                urllib.request.urlretrieve(MNISTPipeline.BASE_URL + fname, fpath)

        def parse_images(path):
            with gzip.open(path, "rb") as f:
                data = f.read()
            N = int.from_bytes(data[4:8], "big")
            H = int.from_bytes(data[8:12], "big")
            W = int.from_bytes(data[12:16], "big")
            return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(N, 1, H, W).astype(np.float32) / 255.0

        def parse_labels(path):
            with gzip.open(path, "rb") as f:
                data = f.read()
            N = int.from_bytes(data[4:8], "big")
            return np.frombuffer(data, dtype=np.uint8, offset=8).astype(np.int64)

        X_tr = parse_images(os.path.join(data_dir, MNISTPipeline.FILES["train_img"]))
        y_tr = parse_labels(os.path.join(data_dir, MNISTPipeline.FILES["train_lbl"]))
        X_te = parse_images(os.path.join(data_dir, MNISTPipeline.FILES["test_img"]))
        y_te = parse_labels(os.path.join(data_dir, MNISTPipeline.FILES["test_lbl"]))

        return X_tr, y_tr, X_te, y_te


class DataLoader:
    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.N = X.shape[0]

    def __iter__(self):
        indices = np.random.permutation(self.N) if self.shuffle else np.arange(self.N)
        for i in range(0, self.N, self.batch_size):
            b_idx = indices[i : i + self.batch_size]
            yield self.X[b_idx], self.y[b_idx]

    def __len__(self):
        return int(np.ceil(self.N / self.batch_size))


# =============================================================================
# 4-QISM: METRIKALAR VA STATISTIK HISOBOT
# =============================================================================

class ModelEvaluator:
    @staticmethod
    def get_predictions(model: SimpleCNN, X: np.ndarray):
        logits = model.forward(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        return preds, probs

    @staticmethod
    def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
        flat = y_true * num_classes + y_pred
        return np.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)

    @staticmethod
    def full_report(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10):
        cm = ModelEvaluator.compute_confusion_matrix(y_true, y_pred, num_classes)
        tp = np.diag(cm).astype(float)
        fp = np.sum(cm, axis=0).astype(float) - tp
        fn = np.sum(cm, axis=1).astype(float) - tp
        support = np.sum(cm, axis=1)
        total = np.sum(support)

        with np.errstate(divide='ignore', invalid='ignore'):
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
            recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)

        acc = np.sum(tp) / total if total > 0 else 0.0

        print("\n" + "=" * 65)
        print(f"{'Sinf':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
        print("-" * 65)
        for i in range(num_classes):
            print(f"Raqam {i:<4} | {precision[i]:<10.4f} | {recall[i]:<10.4f} | {f1[i]:<10.4f} | {support[i]:<8d}")
        print("-" * 65)
        print(f"{'Accuracy':<10} | {'':<10} | {'':<10} | {acc:<10.4f} | {total:<8d}")
        print(f"{'Macro Avg':<10} | {np.mean(precision):<10.4f} | {np.mean(recall):<10.4f} | {np.mean(f1):<10.4f} | {total:<8d}")
        print("=" * 65)

        return cm, precision, recall, f1, acc


# =============================================================================
# 5-QISM: OYNA BOSHQARUVI, INTERAKTIV PANEL VA DARSLIK TIZIMI
# =============================================================================

class WindowManager:
    """
    Oyna boshqaruvi menejeri: To'liq ekran (Full-Screen F11), Kattalashtirish (Maximize M),
    Kichraytirish (Minimize), o'lcham moslashuvchanligi (Resize flexibility) va
    klaviatura yorliqlari uchun universal boshqaruvchi.
    """
    @staticmethod
    def setup_window(fig, title: str = "MNIST CNN Analyzer", auto_maximize: bool = True, default_save_name: str = "diagnostic.png"):
        try:
            fig.canvas.manager.set_window_title(title)
        except Exception:
            pass

        mng = getattr(fig.canvas, 'manager', None)
        if mng is not None and hasattr(mng, 'window'):
            win = mng.window
            try:
                if hasattr(win, 'setWindowTitle'):
                    win.setWindowTitle(title)
                if auto_maximize:
                    if hasattr(win, 'showMaximized'):
                        win.showMaximized()
                    elif hasattr(win, 'state'):  # Tkinter
                        win.state('zoomed')
            except Exception:
                pass

        def on_key(event):
            if event.key in ['f11', 'f', 'F']:
                WindowManager.toggle_fullscreen(fig)
            elif event.key in ['m', 'M']:
                WindowManager.toggle_maximize(fig)
            elif event.key in ['escape']:
                WindowManager.exit_fullscreen_or_close(fig)
            elif event.key in ['s', 'S']:
                WindowManager.quick_save(fig, default_save_name)
            elif event.key in ['q', 'Q']:
                plt.close(fig)

        fig.canvas.mpl_connect('key_press_event', on_key)

    @staticmethod
    def toggle_fullscreen(fig):
        mng = getattr(fig.canvas, 'manager', None)
        if mng is None:
            return
        if hasattr(mng, 'window'):
            win = mng.window
            if hasattr(win, 'isFullScreen') and hasattr(win, 'showFullScreen'):
                if win.isFullScreen():
                    if hasattr(win, 'showMaximized'):
                        win.showMaximized()
                    else:
                        win.showNormal()
                else:
                    win.showFullScreen()
                fig.canvas.draw_idle()
                return
        if hasattr(mng, 'full_screen_toggle'):
            mng.full_screen_toggle()
            fig.canvas.draw_idle()

    @staticmethod
    def toggle_maximize(fig):
        mng = getattr(fig.canvas, 'manager', None)
        if mng is None:
            return
        if hasattr(mng, 'window'):
            win = mng.window
            if hasattr(win, 'isMaximized') and hasattr(win, 'showNormal'):
                if win.isMaximized():
                    win.showNormal()
                else:
                    win.showMaximized()
                fig.canvas.draw_idle()
                return
            elif hasattr(win, 'state'):  # Tkinter
                try:
                    s = win.state()
                    win.state('normal' if s == 'zoomed' else 'zoomed')
                    fig.canvas.draw_idle()
                except Exception:
                    pass

    @staticmethod
    def minimize(fig):
        mng = getattr(fig.canvas, 'manager', None)
        if mng is None:
            return
        if hasattr(mng, 'window'):
            win = mng.window
            if hasattr(win, 'showMinimized'):
                win.showMinimized()
            elif hasattr(win, 'iconify'):
                win.iconify()

    @staticmethod
    def exit_fullscreen_or_close(fig):
        mng = getattr(fig.canvas, 'manager', None)
        if mng and hasattr(mng, 'window'):
            win = mng.window
            if hasattr(win, 'isFullScreen') and win.isFullScreen():
                if hasattr(win, 'showMaximized'):
                    win.showMaximized()
                else:
                    win.showNormal()
                fig.canvas.draw_idle()
                return
        plt.close(fig)

    @staticmethod
    def quick_save(fig, default_filename: str = "export.png"):
        try:
            fig.savefig(default_filename, dpi=200, bbox_inches="tight")
            print(f"[Saqlandi] Yuqori aniqlikdagi tasvir saqlandi: {default_filename}")
        except Exception as e:
            print(f"[Xatolik] Saqlab bo'lmadi: {e}")


class WindowUIHelper:
    """
    Oyna interfeysi (UI): Zamonaviy yuqori boshqaruv paneli tugmalari,
    Darslik kartasi (Teaching Card) va moslashuvchan (collapsible) joylashuv.
    """
    @staticmethod
    def add_top_control_bar(fig, on_toggle_teach=None, on_save=None, save_filename="diagnostic.png", extra_buttons=None):
        btn_defs = [
            {"label": "[F11] To'liq Ekran (F11)", "color": "#1e293b", "hover": "#334155", "callback": lambda e: WindowManager.toggle_fullscreen(fig)},
            {"label": "[M] Maximize (M)", "color": "#1e293b", "hover": "#334155", "callback": lambda e: WindowManager.toggle_maximize(fig)},
            {"label": "[-] Minimize", "color": "#1e293b", "hover": "#334155", "callback": lambda e: WindowManager.minimize(fig)},
        ]

        if extra_buttons:
            btn_defs.extend(extra_buttons)

        if on_toggle_teach:
            btn_defs.append({
                "label": "[H] Darslik Paneli (H)", "color": "#0369a1", "hover": "#0284c7", "callback": on_toggle_teach
            })

        def default_save(e):
            fig.savefig(save_filename, dpi=200, bbox_inches="tight")
            print(f"[Saqlandi] Tasvir saqlandi: {save_filename}")

        btn_defs.append({"label": "[S] Saqlash (S)", "color": "#047857", "hover": "#059669", "callback": on_save or default_save})
        btn_defs.append({"label": "[X] Yopish (Esc)", "color": "#b91c1c", "hover": "#dc2626", "callback": lambda e: WindowManager.exit_fullscreen_or_close(fig)})

        n_btns = len(btn_defs)
        x_start = 0.02
        total_w = 0.96
        gap = 0.007
        btn_w = (total_w - (n_btns - 1) * gap) / n_btns
        btn_h = 0.038
        y_pos = 0.952

        buttons = []
        for i, bdef in enumerate(btn_defs):
            b_ax = fig.add_axes([x_start + i * (btn_w + gap), y_pos, btn_w, btn_h])
            btn = Button(b_ax, bdef["label"], color=bdef["color"], hovercolor=bdef["hover"])
            btn.label.set_color("white")
            btn.label.set_fontsize(8.5)
            btn.label.set_fontweight("bold")
            btn.on_clicked(bdef["callback"])
            buttons.append(btn)

        if not hasattr(fig, "_ui_buttons_holder"):
            fig._ui_buttons_holder = []
        fig._ui_buttons_holder.extend(buttons)
        return buttons

    @staticmethod
    def create_teaching_card(fig, rect=[0.67, 0.05, 0.31, 0.88], title="PEDAGOGIK TAHLIL VA DARSLIK"):
        teach_ax = fig.add_axes(rect)
        teach_ax.set_facecolor("#f8fafc")
        for spine in teach_ax.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(1.5)
        teach_ax.set_xticks([])
        teach_ax.set_yticks([])

        # Sarlavha
        teach_ax.text(0.04, 0.96, f"[TAHLIL] {title}", fontsize=11, fontweight="bold", color="#0f172a", va="top")
        teach_ax.plot([0.04, 0.96], [0.93, 0.93], color="#cbd5e1", lw=1.2, clip_on=False)

        return teach_ax


# =============================================================================
# 6-QISM: YAXLIT VIZUAL TAHLIL, DIAGNOSTIKA VA DARSLIKLAR
# =============================================================================

class DiagnosticVisualizer:
    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, normalize: bool = False, save_path: str = "out/1_confusion_matrix.png", show: bool = True):
        num_classes = cm.shape[0]
        state = {"normalize": normalize, "teach_visible": True}

        # Model metrikalari
        tp = np.diag(cm).astype(float)
        fp = np.sum(cm, axis=0).astype(float) - tp
        fn = np.sum(cm, axis=1).astype(float) - tp
        with np.errstate(divide='ignore', invalid='ignore'):
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
            recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
        acc = np.sum(tp) / np.sum(cm) if np.sum(cm) > 0 else 0.0

        fig = plt.figure(figsize=(15, 8.5), dpi=120)
        WindowManager.setup_window(fig, title="MNIST — Chalkashlik Matritsasi & Pedagogik Darslik", auto_maximize=True, default_save_name=save_path)

        pos_main_open = [0.06, 0.07, 0.58, 0.85]
        pos_main_full = [0.06, 0.07, 0.90, 0.85]
        pos_teach = [0.67, 0.07, 0.31, 0.85]

        ax_cm = fig.add_axes(pos_main_open)
        ax_teach = WindowUIHelper.create_teaching_card(fig, rect=pos_teach, title="CHALKASHLIK MATRITSASI DARSI")

        interactive_text_holder = {}

        def render_teach_content(custom_msg=None):
            ax_teach.cla()
            ax_teach.set_facecolor("#f8fafc")
            for spine in ax_teach.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.5)
            ax_teach.set_xticks([])
            ax_teach.set_yticks([])

            ax_teach.text(0.04, 0.97, "[TAHLIL] CHALKASHLIK MATRITSASI DARSI", fontsize=11, fontweight="bold", color="#0f172a", va="top")
            ax_teach.plot([0.04, 0.96], [0.94, 0.94], color="#cbd5e1", lw=1.2)

            y = 0.91
            ax_teach.text(0.04, y, "[MAQSAD] 1. Nazariy Konseptsiya:", fontsize=10, fontweight="bold", color="#0369a1", va="top")
            y -= 0.04
            desc1 = ("Chalkashlik matritsasi klassifikatorning har bir sinf\n"
                     "bo'yicha to'g'ri va xato yo'nalishlarini qiyoslaydi.\n"
                     f"• Umumiy Test Aniqligi (Accuracy): {acc*100:.2f}%\n"
                     "• Qatorlar = Haqiqiy sinflar (Ground Truth)\n"
                     "• Ustunlar = Model bashorati (Predictions)")
            ax_teach.text(0.04, y, desc1, fontsize=8.5, color="#334155", va="top")

            y -= 0.16
            ax_teach.text(0.04, y, "[FORMULA] 2. Matematik Formulalar:", fontsize=10, fontweight="bold", color="#0f766e", va="top")
            y -= 0.04
            desc2 = (r"• $TP$ (True Positive): Diagonaldagi to'g'ri sonlar" + "\n"
                     r"• $\text{Precision}_i = \frac{TP_i}{TP_i + FP_i}$ (Aniqlik darajasi)" + "\n"
                     r"• $\text{Recall}_i = \frac{TP_i}{TP_i + FN_i}$ (Qamrab olish darajasi)" + "\n"
                     r"• $\text{F1-Score}_i = 2 \cdot \frac{P \cdot R}{P + R}$ (Garmonik muvozanat)")
            ax_teach.text(0.04, y, desc2, fontsize=8.5, color="#1e293b", va="top")

            y -= 0.16
            ax_teach.text(0.04, y, "[TALQIN] 3. Nega aynan shu raqamlar adashadi?", fontsize=10, fontweight="bold", color="#b45309", va="top")
            y -= 0.04
            desc3 = ("• 4 ↔ 9: Vertikal o'q va yuqori berk/yarim-berk halqa\n"
                     "  tuzilishi konvolyutsiya filtrlarida juda o'xshash.\n"
                     "• 3 ↔ 5: O'rta burilish burchagi va pastki yarim doira\n"
                     "  filtrlar tomonidan osongina chalkashtiriladi.\n"
                     "• 7 ↔ 1: Agar 7 ning tepa gorizontali qisqa bo'lsa,\n"
                     "  model uni vertikal tayoqcha (1) deb xulosa qiladi.")
            ax_teach.text(0.04, y, desc3, fontsize=8.2, color="#334155", va="top")

            y -= 0.18
            ax_teach.text(0.04, y, "[INTERAKTIV] 4. Interaktiv Tahlil (Tanlangan Katak):", fontsize=9.5, fontweight="bold", color="#4338ca", va="top")
            y -= 0.04
            msg = custom_msg or ("Matritsadagi istalgan katakka bosing!\n"
                                 "Shu juftlik bo'yicha aniq xatolar soni\n"
                                 "va matematik talqin bu yerda aks etadi.")
            ax_teach.text(0.04, y, msg, fontsize=8.2, color="#1e1b4b", va="top",
                          bbox=dict(boxstyle="round,pad=0.5", facecolor="#e0e7ff", edgecolor="#a5b4fc", lw=1))

        render_teach_content()

        def draw_cm_plot():
            ax_cm.cla()
            if state["normalize"]:
                row_sums = cm.sum(axis=1, keepdims=True)
                cm_disp = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
                fmt = ".1%"
                title_extra = " (Normalizatsiyalangan Foiz %)"
            else:
                cm_disp = cm
                fmt = "d"
                title_extra = " (Namunalar Soni #)"

            im = ax_cm.imshow(cm_disp, interpolation="nearest", cmap="Blues")

            ax_cm.set_xticks(np.arange(num_classes))
            ax_cm.set_yticks(np.arange(num_classes))
            ax_cm.set_xticklabels([f"Pred {i}" for i in range(num_classes)], fontsize=9, fontweight="bold")
            ax_cm.set_yticklabels([f"True {i}" for i in range(num_classes)], fontsize=9, fontweight="bold")
            ax_cm.set_ylabel("Haqiqiy Sinf (Ground Truth)", fontsize=11, fontweight="bold")
            ax_cm.set_xlabel("Bashorat Qilingan Sinf (Predicted)", fontsize=11, fontweight="bold")
            ax_cm.set_title(f"MNIST Chalkashlik Matritsasi{title_extra}", fontsize=13, fontweight="bold", pad=12)

            thresh = (cm_disp.max() + cm_disp.min()) / 2.0
            for i in range(num_classes):
                for j in range(num_classes):
                    val = cm_disp[i, j]
                    val_str = f"{val:.1%}" if state["normalize"] else f"{int(val)}"
                    color = "white" if val > thresh else "black"
                    fontweight = "bold" if i == j else "normal"
                    ax_cm.text(j, i, val_str, ha="center", va="center", color=color, fontsize=8.5, fontweight=fontweight)

            ax_cm.set_xticks(np.arange(num_classes + 1) - 0.5, minor=True)
            ax_cm.set_yticks(np.arange(num_classes + 1) - 0.5, minor=True)
            ax_cm.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=1.2)
            ax_cm.tick_params(which="minor", bottom=False, left=False)

        draw_cm_plot()

        def toggle_mode(event):
            state["normalize"] = not state["normalize"]
            draw_cm_plot()
            fig.canvas.draw_idle()

        def toggle_teach(event):
            state["teach_visible"] = not state["teach_visible"]
            if state["teach_visible"]:
                ax_cm.set_position(pos_main_open)
                ax_teach.set_visible(True)
            else:
                ax_cm.set_position(pos_main_full)
                ax_teach.set_visible(False)
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes == ax_cm and event.xdata is not None and event.ydata is not None:
                c = int(round(event.xdata))
                r = int(round(event.ydata))
                if 0 <= r < num_classes and 0 <= c < num_classes:
                    count = cm[r, c]
                    total_r = cm[r].sum()
                    pct = (count / total_r * 100) if total_r > 0 else 0
                    if r == c:
                        msg = (f"Tanlandi: To'g'ri Sinf {r}\n"
                               f"• Namunalar: {count} ta ({pct:.1f}% to'g'ri)\n"
                               f"• Precision: {precision[r]:.3f} | Recall: {recall[r]:.3f}\n"
                               f"• F1-Score: {f1[r]:.3f}\n"
                               "Ushbu raqam model tomonidan muvaffaqiyatli o'zlashtirilgan.")
                    else:
                        msg = (f"Tanlandi: Xato chalkashlik: {r} -> {c}\n"
                               f"• Xato namunalar: {count} ta ({pct:.1f}% xato)\n"
                               f"• Nega chalkashdi: {r} va {c} raqamlari\n"
                               f"  umumiy chiziq va burchaklarga ega.\n"
                               "Chuqurroq konvolyutsiya qatlami talab etiladi.")
                    render_teach_content(msg)
                    fig.canvas.draw_idle()

        fig.canvas.mpl_connect('button_press_event', on_click)

        extra_btn = [{"label": "[N] Foiz % / Soni #", "color": "#4338ca", "hover": "#4f46e5", "callback": toggle_mode}]
        WindowUIHelper.add_top_control_bar(
            fig, on_toggle_teach=toggle_teach, on_save=lambda e: WindowManager.quick_save(fig, save_path),
            save_filename=save_path, extra_buttons=extra_btn
        )

        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[Saqlandi] Matritsa saqlandi: {save_path}")

        if show:
            plt.show()
        return fig

    @staticmethod
    def plot_misclassified_gallery(X, y_true, y_pred, probs, target_true=None, target_pred=None, max_images=8, save_path="out/2_misclassified_gallery.png", show: bool = True):
        if target_true is not None and target_pred is not None:
            mask = (y_true == target_true) & (y_pred == target_pred)
        else:
            mask = (y_true != y_pred)

        err_indices = np.where(mask)[0]
        if len(err_indices) == 0:
            print("[Ma'lumot] Belgilangan filtr bo'yicha xatolik topilmadi.")
            return None

        # Eng yuqori xato ishonch bo'yicha tartiblash
        err_indices = sorted(err_indices, key=lambda i: probs[i, y_pred[i]], reverse=True)
        page_state = {"page": 0, "teach_visible": True, "selected_idx": err_indices[0]}

        fig = plt.figure(figsize=(15, 8.5), dpi=120)
        WindowManager.setup_window(fig, title="MNIST — Eng Katta Xatolar Galereyasi & Softmax Tahlil", auto_maximize=True, default_save_name=save_path)

        pos_main_open = [0.04, 0.07, 0.61, 0.85]
        pos_main_full = [0.04, 0.07, 0.92, 0.85]
        pos_teach = [0.67, 0.07, 0.31, 0.85]

        # Teaching card
        ax_teach = WindowUIHelper.create_teaching_card(fig, rect=pos_teach, title="XATOLAR VA ISHONCH DARSLIGI")

        def render_teach(sel_i):
            ax_teach.cla()
            ax_teach.set_facecolor("#f8fafc")
            for spine in ax_teach.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.5)
            ax_teach.set_xticks([])
            ax_teach.set_yticks([])

            ax_teach.text(0.04, 0.97, "[TAHLIL] XATOLAR TAHLILI DARSI", fontsize=11, fontweight="bold", color="#0f172a", va="top")
            ax_teach.plot([0.04, 0.96], [0.94, 0.94], color="#cbd5e1", lw=1.2)

            y = 0.91
            ax_teach.text(0.04, y, "[MAQSAD] 1. Softmax Haddan Tashqari Ishonchi:", fontsize=9.5, fontweight="bold", color="#b91c1c", va="top")
            y -= 0.04
            desc1 = (r"• Softmax: $P(y=k \mid x) = \frac{e^{z_k}}{\sum e^{z_j}}$" + "\n"
                     "• Eksponenta $e^{z}$ xususiyati sababli, kichik logit\n"
                     "  tafovuti ham ehtimollikni 95%-99% ga yetkazadi.\n"
                     "• Natijada model xato qilganda ham 'qat'iy ishonch'\n"
                     "  bilan adashadi (Overconfidence anomaliyasi).")
            ax_teach.text(0.04, y, desc1, fontsize=8.2, color="#334155", va="top")

            y -= 0.17
            ax_teach.text(0.04, y, "[YOZUV] 2. Inson Qo'lyozmasi Noaniqligi:", fontsize=9.5, fontweight="bold", color="#0369a1", va="top")
            y -= 0.04
            desc2 = ("• Ko'p xatoliklar inson ko'zi uchun ham noaniq:\n"
                     "  to'liq yopilmagan 0, tepasi yopilgan 4, yoki egri 7.\n"
                     "• Tarmoq o'rgangan qoliplar har xil yozuvchilarning\n"
                     "  individual uslubiga mos kelmasligi mumkin.")
            ax_teach.text(0.04, y, desc2, fontsize=8.2, color="#334155", va="top")

            y -= 0.15
            ax_teach.text(0.04, y, "[EHTIMOLLIK] 3. Tanlangan Namuna Ehtimolliklari:", fontsize=9.5, fontweight="bold", color="#4338ca", va="top")
            y -= 0.04

            p_true = probs[sel_i, y_true[sel_i]] * 100.0
            p_pred = probs[sel_i, y_pred[sel_i]] * 100.0
            sub_msg = (f"Tanlangan namuna ID #{sel_i}:\n"
                       f"• Haqiqiy Sinf: {y_true[sel_i]} (Ehtimollik: {p_true:.1f}%)\n"
                       f"• Bashorat Sinf: {y_pred[sel_i]} (Ehtimollik: {p_pred:.1f}%)\n"
                       f"• Ishonch farqi: {p_pred - p_true:.1f}%")
            ax_teach.text(0.04, y, sub_msg, fontsize=8.2, color="#1e1b4b", va="top",
                          bbox=dict(boxstyle="round,pad=0.4", facecolor="#fee2e2", edgecolor="#fca5a5", lw=1))

            # Mini bar chart for 10 probabilities
            y_bar = y - 0.14
            ax_bar = fig.add_axes([0.69, 0.09, 0.27, 0.18])
            ax_bar.cla()
            classes = np.arange(10)
            sample_probs = probs[sel_i] * 100.0
            colors = ["#94a3b8"] * 10
            colors[y_true[sel_i]] = "#10b981"  # yashil
            colors[y_pred[sel_i]] = "#ef4444"  # qizil
            ax_bar.bar(classes, sample_probs, color=colors, width=0.6)
            ax_bar.set_xticks(classes)
            ax_bar.set_xticklabels([str(c) for c in classes], fontsize=7.5)
            ax_bar.set_ylabel("P (%)", fontsize=7.5)
            ax_bar.set_ylim(0, 105)
            ax_bar.set_title("10 ta Sinf bo'yicha Softmax Taqsimoti", fontsize=8, fontweight="bold")
            ax_bar.tick_params(labelsize=7)
            ax_teach._mini_bar = ax_bar

        gallery_axes = []

        def draw_gallery():
            nonlocal gallery_axes
            for ax in gallery_axes:
                ax.remove()
            gallery_axes = []

            start_idx = page_state["page"] * max_images
            cur_subset = err_indices[start_idx : start_idx + max_images]
            ncols = 4
            nrows = 2

            curr_pos = pos_main_open if page_state["teach_visible"] else pos_main_full
            x0, y0, w_tot, h_tot = curr_pos

            gw = w_tot / ncols
            gh = h_tot / nrows

            for slot_i, sample_idx in enumerate(cur_subset):
                r = slot_i // ncols
                c = slot_i % ncols
                ax_img = fig.add_axes([x0 + c * gw + 0.01, y0 + (1 - r) * gh - gh + 0.02, gw - 0.02, gh - 0.04])
                ax_img.imshow(X[sample_idx, 0], cmap="gray", interpolation="nearest")
                ax_img.set_xticks([])
                ax_img.set_yticks([])

                p_t = probs[sample_idx, y_true[sample_idx]] * 100.0
                p_p = probs[sample_idx, y_pred[sample_idx]] * 100.0
                ax_img.set_title(f"Haqiqiy: {y_true[sample_idx]} ({p_t:.0f}%)\nBashorat: {y_pred[sample_idx]} ({p_p:.0f}%)",
                                 fontsize=8.5, color="#b91c1c", fontweight="bold", pad=4)

                is_sel = (sample_idx == page_state["selected_idx"])
                border_color = "#4338ca" if is_sel else "#ef4444"
                border_width = 3.0 if is_sel else 1.8
                for sp in ax_img.spines.values():
                    sp.set_color(border_color)
                    sp.set_linewidth(border_width)

                ax_img._sample_idx = sample_idx
                gallery_axes.append(ax_img)

            fig.suptitle(f"Model eng yuqori ishonch bilan adashgan namunalar (Sahifa {page_state['page']+1}/{(len(err_indices)-1)//max_images + 1})",
                         fontsize=12, fontweight="bold", y=0.94)

        draw_gallery()
        render_teach(page_state["selected_idx"])

        def on_click(event):
            for ax in gallery_axes:
                if event.inaxes == ax and hasattr(ax, '_sample_idx'):
                    page_state["selected_idx"] = ax._sample_idx
                    draw_gallery()
                    render_teach(page_state["selected_idx"])
                    fig.canvas.draw_idle()
                    break

        fig.canvas.mpl_connect('button_press_event', on_click)

        def next_page(e):
            max_p = (len(err_indices) - 1) // max_images
            if page_state["page"] < max_p:
                page_state["page"] += 1
                start = page_state["page"] * max_images
                page_state["selected_idx"] = err_indices[start]
                draw_gallery()
                render_teach(page_state["selected_idx"])
                fig.canvas.draw_idle()

        def prev_page(e):
            if page_state["page"] > 0:
                page_state["page"] -= 1
                start = page_state["page"] * max_images
                page_state["selected_idx"] = err_indices[start]
                draw_gallery()
                render_teach(page_state["selected_idx"])
                fig.canvas.draw_idle()

        def toggle_teach(e):
            page_state["teach_visible"] = not page_state["teach_visible"]
            ax_teach.set_visible(page_state["teach_visible"])
            if hasattr(ax_teach, '_mini_bar'):
                ax_teach._mini_bar.set_visible(page_state["teach_visible"])
            draw_gallery()
            fig.canvas.draw_idle()

        extra_btns = [
            {"label": "[<] Oldingi", "color": "#334155", "hover": "#475569", "callback": prev_page},
            {"label": "Keyingi [>]", "color": "#334155", "hover": "#475569", "callback": next_page},
        ]
        WindowUIHelper.add_top_control_bar(fig, on_toggle_teach=toggle_teach, on_save=lambda e: WindowManager.quick_save(fig, save_path),
                                           save_filename=save_path, extra_buttons=extra_btns)

        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[Saqlandi] Xatolar galereyasi saqlandi: {save_path}")

        if show:
            plt.show()
        return fig

    @staticmethod
    def plot_sample_activations(model: SimpleCNN, sample_x: np.ndarray, true_lbl: int, pred_lbl: int, probs: np.ndarray, save_path="out/3_feature_maps_misclassified.png", show: bool = True):
        X = sample_x[np.newaxis, ...] if sample_x.ndim == 3 else sample_x
        conv_raw = model.conv.forward(X)
        conv_relu = model.relu.forward(conv_raw)[0]  # (8, 28, 28)

        fig = plt.figure(figsize=(15, 8.5), dpi=120)
        WindowManager.setup_window(fig, title="MNIST — Qatlamlar Oqimi: Conv2D va ReLU Aktivatsiyalari", auto_maximize=True, default_save_name=save_path)

        pos_teach = [0.68, 0.07, 0.30, 0.85]
        ax_teach = WindowUIHelper.create_teaching_card(fig, rect=pos_teach, title="KONVOLYUTSIYA & RELU DARSI")

        def render_teach(active_filter=None):
            ax_teach.cla()
            ax_teach.set_facecolor("#f8fafc")
            for spine in ax_teach.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.5)
            ax_teach.set_xticks([])
            ax_teach.set_yticks([])

            ax_teach.text(0.04, 0.97, "[TAHLIL] QATLAMLAR VA RELU DARSI", fontsize=11, fontweight="bold", color="#0f172a", va="top")
            ax_teach.plot([0.04, 0.96], [0.94, 0.94], color="#cbd5e1", lw=1.2)

            y = 0.91
            ax_teach.text(0.04, y, "[MAQSAD] 1. Konvolyutsiya Operatsiyasi ($X * W$):", fontsize=9.5, fontweight="bold", color="#0369a1", va="top")
            y -= 0.04
            desc1 = ("• 3x3 yadro tasvir bo'ylab siljib (sliding window),\n"
                     "  mahalliy fazoviy belgilar bilan korrelyatsiyani hisoblaydi.\n"
                     "• Har bir filtr turli geometriyaga (gorizontal, tik,\n"
                     "  doiraviy burilishlar) ixtisoslashadi.")
            ax_teach.text(0.04, y, desc1, fontsize=8.2, color="#334155", va="top")

            y -= 0.16
            ax_teach.text(0.04, y, "[FAOL] 2. ReLU va Siyraklik (Sparsity):", fontsize=9.5, fontweight="bold", color="#b45309", va="top")
            y -= 0.04
            desc2 = (r"• ReLU: $f(x) = \max(0, x)$ — chiziqsizlik kiritadi." + "\n"
                     "• Manfiy javoblar 0 ga tushirilib, Siyraklik hosil qilinadi.\n"
                     "• E'tibor bering: 60%-85% piksellar nolga aylanadi!\n"
                     "• Neyron faqat o'ziga yoqqan belgilardagina uyg'onadi (fire).")
            ax_teach.text(0.04, y, desc2, fontsize=8.2, color="#334155", va="top")

            y -= 0.18
            ax_teach.text(0.04, y, "[TALQIN] 3. Max-Pooling (2x2) Roli:", fontsize=9.5, fontweight="bold", color="#0f766e", va="top")
            y -= 0.04
            desc3 = ("• 2x2 oyna orqali eng kuchli signal tanlab olinadi\n"
                     "  va o'lcham 28x28 dan 14x14 ga qisqartiriladi.\n"
                     "• Bu fazoviy barqarorlik (translation invariance) beradi.")
            ax_teach.text(0.04, y, desc3, fontsize=8.2, color="#334155", va="top")

            y -= 0.16
            ax_teach.text(0.04, y, "[H] 4. Filtr Bo'yicha Tahlil:", fontsize=9.5, fontweight="bold", color="#4338ca", va="top")
            y -= 0.04
            if active_filter is not None:
                fmap = conv_relu[active_filter]
                sp = (fmap == 0.0).mean() * 100.0
                msg = (f"Tanlangan: Filtr #{active_filter}\n"
                       f"• Maksimal amplituda: {fmap.max():.2f}\n"
                       f"• Siyraklik (Nol piksellar): {sp:.1f}%\n"
                       f"• Fazoviy funksiya: Ushbu filtr neyronni\n"
                       "  tasvirdagi asosiy kontrast qirralariga javoban faollashtiradi.")
            else:
                msg = "Istalgan filtr xaritasiga bosing!\nUning amplitudasi va fazoviy roli bu yerda ochiladi."
            ax_teach.text(0.04, y, msg, fontsize=8.2, color="#1e1b4b", va="top",
                          bbox=dict(boxstyle="round,pad=0.4", facecolor="#e0e7ff", edgecolor="#a5b4fc", lw=1))

        render_teach()

        # Chap tomondagi kirish tasviri va 8 ta filtr
        gs_left = fig.add_gridspec(2, 5, left=0.03, right=0.66, bottom=0.07, top=0.91, wspace=0.35, hspace=0.35)

        ax_in = fig.add_subplot(gs_left[:, 0])
        ax_in.imshow(sample_x[0], cmap="gray", interpolation="nearest")
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for spine in ax_in.spines.values():
            spine.set_color("#dc2626")
            spine.set_linewidth(2.2)

        p_true = probs[true_lbl] * 100.0
        p_pred = probs[pred_lbl] * 100.0
        ax_in.set_title(f"KIRISH TASVIRI\nHaqiqiy: {true_lbl} ({p_true:.1f}%)\nBashorat: {pred_lbl} ({p_pred:.1f}%)",
                        fontsize=9.5, fontweight="bold", color="#dc2626", pad=8)

        filter_axes = []
        for f in range(8):
            row = f // 4
            col = (f % 4) + 1
            ax_f = fig.add_subplot(gs_left[row, col])
            fmap = conv_relu[f]
            im = ax_f.imshow(fmap, cmap="magma", interpolation="nearest")
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            sparsity = (fmap == 0.0).mean() * 100.0
            ax_f.set_title(f"Filtr #{f} (ReLU)\nMax: {fmap.max():.2f} | Nol: {sparsity:.0f}%", fontsize=8.2, pad=4)
            cbar = plt.colorbar(im, ax=ax_f, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=6.5)
            ax_f._filter_idx = f
            filter_axes.append(ax_f)

        def on_click(event):
            for ax in filter_axes:
                if event.inaxes == ax and hasattr(ax, '_filter_idx'):
                    render_teach(ax._filter_idx)
                    fig.canvas.draw_idle()
                    break

        fig.canvas.mpl_connect('button_press_event', on_click)

        state = {"teach_visible": True}
        def toggle_teach(e):
            state["teach_visible"] = not state["teach_visible"]
            ax_teach.set_visible(state["teach_visible"])
            right_bound = 0.66 if state["teach_visible"] else 0.95
            gs_left.update(right=right_bound)
            fig.canvas.draw_idle()

        WindowUIHelper.add_top_control_bar(fig, on_toggle_teach=toggle_teach, on_save=lambda e: WindowManager.quick_save(fig, save_path),
                                           save_filename=save_path)

        plt.suptitle("Conv2D + ReLU Qatlamlar Oqimi va Xususiyatlar Xaritasi (Feature Maps)", fontsize=13, fontweight="bold", y=0.96)
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[Saqlandi] Aktivatsiya xaritalari saqlandi: {save_path}")

        if show:
            plt.show()
        return fig

    @staticmethod
    def plot_kernels_and_gradients(kernels: np.ndarray, save_path="out/4_kernels_gradients.png", show: bool = True):
        if kernels.ndim == 4 and kernels.shape[1] == 1:
            kernels = kernels[:, 0, :, :]

        fig = plt.figure(figsize=(15, 8.5), dpi=120)
        WindowManager.setup_window(fig, title="MNIST — Conv2D Yadrolari & Fazoviy Gradiyent Maydoni", auto_maximize=True, default_save_name=save_path)

        pos_teach = [0.68, 0.07, 0.30, 0.85]
        ax_teach = WindowUIHelper.create_teaching_card(fig, rect=pos_teach, title="YADRO VA GRADIYENT DARSI")

        def render_teach(sel_k=None):
            ax_teach.cla()
            ax_teach.set_facecolor("#f8fafc")
            for spine in ax_teach.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.5)
            ax_teach.set_xticks([])
            ax_teach.set_yticks([])

            ax_teach.text(0.04, 0.97, "[TAHLIL] YADRO VA GRADIYENT DARSI", fontsize=11, fontweight="bold", color="#0f172a", va="top")
            ax_teach.plot([0.04, 0.96], [0.94, 0.94], color="#cbd5e1", lw=1.2)

            y = 0.91
            ax_teach.text(0.04, y, "[MAQSAD] 1. Yadro Vaznlari ($W_{i,j}$):", fontsize=9.5, fontweight="bold", color="#0369a1", va="top")
            y -= 0.04
            desc1 = ("• Qizil (+): Kirish tasviridagi yorug' piksel bilan\n"
                     "  uchrashganda signalni kuchaytiradi.\n"
                     "• Ko'k (-): Kirish tasviridagi oq piksel bo'lsa signalni\n"
                     "  bostiradi (tormozlaydi).\n"
                     "• Shunday qilib yadro Chegara Detektori (Edge Filter)\n"
                     "  vazifasini o'rganib oladi.")
            ax_teach.text(0.04, y, desc1, fontsize=8.2, color="#334155", va="top")

            y -= 0.18
            ax_teach.text(0.04, y, r"[FORMULA] 2. Frobenius Normasi ($\|W\|_F$):", fontsize=9.5, fontweight="bold", color="#0f766e", va="top")
            y -= 0.04
            desc2 = (r"• $\|W\|_F = \sqrt{\sum W_{i,j}^2}$ — filtrning umumiy quvvati." + "\n"
                     "• Normasi yuqori filtrlar tasvir signallarini faolroq\n"
                     "  kuchaytiradi va tasniflashda muhim rol o'ynaydi.")
            ax_teach.text(0.04, y, desc2, fontsize=8.2, color="#334155", va="top")

            y -= 0.15
            ax_teach.text(0.04, y, r"[VEKTOR] 3. Fazoviy Gradiyent ($\nabla K$):", fontsize=9.5, fontweight="bold", color="#b45309", va="top")
            y -= 0.04
            desc3 = ("• Yashil strelkalar vaznlarning eng tez o'sish\n"
                     "  fazoviy yo'nalishini ko'rsatadi.\n"
                     r"• Yo'nalish $\theta$: filtr qaysi burchakdagi qirralarni" + "\n"
                     r"  (gorizontal $\theta \approx 0^\circ$ yoki tik $\theta \approx \pm 90^\circ$)\n"
                     "  ilg'ashga sozlanganini bildiradi.")
            ax_teach.text(0.04, y, desc3, fontsize=8.2, color="#334155", va="top")

            y -= 0.17
            ax_teach.text(0.04, y, "[H] 4. Filtr Yadrosi Tahlili:", fontsize=9.5, fontweight="bold", color="#4338ca", va="top")
            y -= 0.04
            if sel_k is not None:
                K = kernels[sel_k]
                gy, gx = np.gradient(K)
                norm_F = np.linalg.norm(K)
                theta = np.degrees(np.arctan2(-np.mean(gy), np.mean(gx)))
                msg = (f"Tanlangan: Filtr #{sel_k}\n"
                       f"• Frobenius Normasi: {norm_F:.3f}\n"
                       f"• Gradiyent Yo'nalishi: {theta:+.1f} daraja\n"
                       f"• Fazoviy xususiyat: " +
                       ("Gorizontal qirralar" if abs(theta) < 35 or abs(theta) > 145 else "Tik / Vertikal qirralar") +
                       " detektori.")
            else:
                msg = "Istalgan filtr ustiga bosing!\nUning aniq normasi va yo'nalishi bu yerda chiqadi."
            ax_teach.text(0.04, y, msg, fontsize=8.2, color="#1e1b4b", va="top",
                          bbox=dict(boxstyle="round,pad=0.4", facecolor="#e0e7ff", edgecolor="#a5b4fc", lw=1))

        render_teach()

        gs_kernels = fig.add_gridspec(2, 4, left=0.03, right=0.66, bottom=0.07, top=0.91, wspace=0.3, hspace=0.35)
        kernel_axes = []

        abs_max = np.max(np.abs(kernels))
        norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0.0, vmax=abs_max)
        X_grid, Y_grid = np.meshgrid(np.arange(3), np.arange(3))

        for idx in range(8):
            r = idx // 4
            c = idx % 4
            ax = fig.add_subplot(gs_kernels[r, c])
            K = kernels[idx]
            gy, gx = np.gradient(K)
            norm_F = np.linalg.norm(K)
            theta = np.degrees(np.arctan2(-np.mean(gy), np.mean(gx)))

            im = ax.imshow(K, cmap="coolwarm", norm=norm, origin="upper", interpolation="nearest")
            for i in range(3):
                for j in range(3):
                    val = K[i, j]
                    ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                            color="white" if abs(val) > abs_max * 0.55 else "black", fontsize=8.5, fontweight="bold")

            mag = np.sqrt(gx**2 + gy**2)
            ngx = np.divide(gx, mag, out=np.zeros_like(gx), where=mag > 1e-5)
            ngy = np.divide(gy, mag, out=np.zeros_like(gy), where=mag > 1e-5)

            ax.quiver(X_grid, Y_grid, ngx, ngy, color="#00FF66", angles="xy", scale_units="xy", scale=3.2,
                      width=0.022, pivot="mid", headwidth=4, headlength=4.5)

            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 1, 2])
            ax.set_xticklabels(["-1", "0", "+1"], fontsize=7.5)
            ax.set_yticklabels(["-1", "0", "+1"], fontsize=7.5)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
            ax.set_title(f"Filtr #{idx}\n$\\|W\\|_F={norm_F:.2f}$ | $\\theta\\approx{theta:+.0f}^\\circ$", fontsize=8.5, pad=5)
            ax._kernel_idx = idx
            kernel_axes.append(ax)

        def on_click(event):
            for ax in kernel_axes:
                if event.inaxes == ax and hasattr(ax, '_kernel_idx'):
                    render_teach(ax._kernel_idx)
                    fig.canvas.draw_idle()
                    break

        fig.canvas.mpl_connect('button_press_event', on_click)

        state = {"teach_visible": True}
        def toggle_teach(e):
            state["teach_visible"] = not state["teach_visible"]
            ax_teach.set_visible(state["teach_visible"])
            right_bound = 0.66 if state["teach_visible"] else 0.95
            gs_kernels.update(right=right_bound)
            fig.canvas.draw_idle()

        WindowUIHelper.add_top_control_bar(fig, on_toggle_teach=toggle_teach, on_save=lambda e: WindowManager.quick_save(fig, save_path),
                                           save_filename=save_path)

        plt.suptitle(r"Conv2D Yadrolari ($3 \times 3$) va Fazoviy Gradiyent Maydoni $\nabla K$", fontsize=13, fontweight="bold", y=0.96)
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            print(f"[Saqlandi] Yadro va gradiyentlar saqlandi: {save_path}")

        if show:
            plt.show()
        return fig

    @staticmethod
    def launch_interactive_studio(model: SimpleCNN, X_test: np.ndarray, y_test: np.ndarray, test_preds: np.ndarray, test_probs: np.ndarray, cm: np.ndarray, show: bool = True):
        """
        Birlashgan Interaktiv Master Studiya (All-In-One CNN Analyzer Studio):
        Barcha diagnostika va darsliklarni bitta to'liq ekranli oynada qulay tablar bilan boshqarish.
        [1: Chalkashlik Matritsasi] [2: Xatolar Galereyasi] [3: Aktivatsiyalar] [4: Yadrolar] [5: To'liq Darslik]
        """
        fig = plt.figure(figsize=(16, 9), dpi=120)
        WindowManager.setup_window(fig, title="MNIST-CNN Master Studio — Interaktiv Analitik & O'quv Markazi", auto_maximize=True, default_save_name="studio_dashboard.png")

        state = {"current_tab": 0, "teach_visible": True}

        # Tab nomlari va tugmalari
        tab_names = [
            "[1] Chalkashlik Matritsasi",
            "[2] Xatolar Galereyasi",
            "[3] Aktivatsiya Xaritalari",
            "[4] Yadro va Gradiyent",
            "[5] Nazariy Darslik & Xulosa"
        ]

        active_axes = []

        def clear_content_axes():
            nonlocal active_axes
            for ax in active_axes:
                try:
                    ax.remove()
                except Exception:
                    pass
            active_axes = []

        def render_current_tab():
            clear_content_axes()
            tab_id = state["current_tab"]

            if tab_id == 0:
                # Tab 1: Confusion Matrix
                ax_cm = fig.add_axes([0.05, 0.08, 0.58, 0.77])
                ax_teach = WindowUIHelper.create_teaching_card(fig, rect=[0.66, 0.08, 0.31, 0.77], title="CHALKASHLIK MATRITSASI")
                active_axes.extend([ax_cm, ax_teach])

                row_sums = cm.sum(axis=1, keepdims=True)
                cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
                im = ax_cm.imshow(cm_norm, cmap="Blues", interpolation="nearest")

                for i in range(10):
                    for j in range(10):
                        val = cm_norm[i, j]
                        color = "white" if val > 0.5 else "black"
                        ax_cm.text(j, i, f"{val:.1%}", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold" if i==j else "normal")

                ax_cm.set_xticks(range(10))
                ax_cm.set_yticks(range(10))
                ax_cm.set_xticklabels([f"P{i}" for i in range(10)], fontsize=9)
                ax_cm.set_yticklabels([f"T{i}" for i in range(10)], fontsize=9)
                ax_cm.set_title("MNIST Chalkashlik Matritsasi (Foiz ko'rinishida)", fontsize=12, fontweight="bold")
                ax_cm.set_xlabel("Bashorat (Predictions)", fontsize=10, fontweight="bold")
                ax_cm.set_ylabel("Haqiqiy (Ground Truth)", fontsize=10, fontweight="bold")

                # Darslik
                acc = np.trace(cm) / np.sum(cm) * 100.0
                ax_teach.text(0.05, 0.90, f"• Umumiy Test Aniqligi: {acc:.2f}%\n"
                                          "• Diagonaldagi to'q kataklar: to'g'ri topilganlar\n"
                                          "• Xatolar sababi: 4 va 9, 3 va 5 kabi raqamlar\n"
                                          "  umumiy geometriyasi sababli chalkashadi.\n\n"
                                          "[FORMULA] Asosiy Formulalar:\n"
                                          r"$\text{Precision} = \frac{TP}{TP + FP}$" + "\n\n"
                                          r"$\text{Recall} = \frac{TP}{TP + FN}$" + "\n\n"
                                          r"$\text{F1} = 2 \cdot \frac{P \cdot R}{P + R}$",
                              fontsize=9, color="#1e293b", va="top")

            elif tab_id == 1:
                # Tab 2: Misclassified Gallery
                err_idx = np.where(y_test != test_preds)[0]
                err_idx = sorted(err_idx, key=lambda i: test_probs[i, test_preds[i]], reverse=True)[:8]

                ncols, nrows = 4, 2
                gw, gh = 0.58 / ncols, 0.77 / nrows
                for s_i, idx in enumerate(err_idx):
                    r, c = s_i // ncols, s_i % ncols
                    ax_img = fig.add_axes([0.05 + c * gw + 0.01, 0.08 + (1 - r) * gh - gh + 0.02, gw - 0.02, gh - 0.04])
                    ax_img.imshow(X_test[idx, 0], cmap="gray", interpolation="nearest")
                    ax_img.set_xticks([])
                    ax_img.set_yticks([])
                    p_t = test_probs[idx, y_test[idx]] * 100
                    p_p = test_probs[idx, test_preds[idx]] * 100
                    ax_img.set_title(f"Haqiqiy: {y_test[idx]} ({p_t:.0f}%)\nBashorat: {test_preds[idx]} ({p_p:.0f}%)",
                                     fontsize=8, color="#dc2626", fontweight="bold")
                    for sp in ax_img.spines.values():
                        sp.set_color("#dc2626")
                        sp.set_linewidth(2)
                    active_axes.append(ax_img)

                ax_teach = WindowUIHelper.create_teaching_card(fig, rect=[0.66, 0.08, 0.31, 0.77], title="XATOLAR TAHLILI")
                ax_teach.text(0.05, 0.90, "[MAQSAD] Softmax Overconfidence Tahlili:\n\n"
                                          "• Neyrotarmoq xato qilgan taqdirda ham\n"
                                          "  90%+ ishonch bilan adashmoqda.\n"
                                          "• Bunga sabab: Softmax formulasidagi\n"
                                          "  eksponenta kichik logit farqini ham\n"
                                          "  juda bo'rttirib yuboradi.\n\n"
                                          "[YOZUV] Yozuvdagi noaniqlik:\n"
                                          "• Ba'zi 4 raqamlari tepasi berkilib 9 ga,\n"
                                          "  ba'zi 7 raqamlari esa 1 ga juda o'xshaydi.",
                              fontsize=9, color="#1e293b", va="top")
                active_axes.append(ax_teach)

            elif tab_id == 2:
                # Tab 3: Feature Maps
                err_idx = np.where(y_test != test_preds)[0]
                sample_i = err_idx[0] if len(err_idx) > 0 else 0
                sample_x = X_test[sample_i:sample_i+1]
                conv_raw = model.conv.forward(sample_x)
                conv_relu = model.relu.forward(conv_raw)[0]

                ax_in = fig.add_axes([0.05, 0.28, 0.15, 0.35])
                ax_in.imshow(sample_x[0, 0], cmap="gray")
                ax_in.set_xticks([])
                ax_in.set_yticks([])
                ax_in.set_title(f"Kirish: {y_test[sample_i]}", fontsize=10, fontweight="bold", color="#dc2626")
                active_axes.append(ax_in)

                for f in range(8):
                    r, c = f // 4, f % 4
                    ax_f = fig.add_axes([0.22 + c * 0.10, 0.48 - r * 0.38, 0.09, 0.33])
                    fmap = conv_relu[f]
                    ax_f.imshow(fmap, cmap="magma")
                    ax_f.set_xticks([])
                    ax_f.set_yticks([])
                    sp = (fmap == 0.0).mean() * 100
                    ax_f.set_title(f"Filtr #{f}\n0: {sp:.0f}%", fontsize=7.5)
                    active_axes.append(ax_f)

                ax_teach = WindowUIHelper.create_teaching_card(fig, rect=[0.66, 0.08, 0.31, 0.77], title="AKTIVATSIYA DARSI")
                ax_teach.text(0.05, 0.90, "[FAOL] ReLU va Siyraklik (Sparsity):\n\n"
                                          "• ReLU manfiy qiymatlarni 0 ga aylantiradi.\n"
                                          "• Piksellarning 60-80% qismi nolga aylanadi.\n"
                                          "• Bu biologik neyronlarga o'xshab faqat\n"
                                          "  kerakli xususiyatlardagina qo'zg'aladi.\n\n"
                                          "[TALQIN] Max-Pooling (2x2):\n"
                                          "• O'lcham 28x28 -> 14x14 ga tushadi va\n"
                                          "  siljishga nisbatan barqarorlik beradi.",
                              fontsize=9, color="#1e293b", va="top")
                active_axes.append(ax_teach)

            elif tab_id == 3:
                # Tab 4: Kernels and Gradients
                kernels = model.conv.W
                if kernels.ndim == 4 and kernels.shape[1] == 1:
                    kernels = kernels[:, 0, :, :]
                abs_max = np.max(np.abs(kernels))
                norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0.0, vmax=abs_max)
                X_grid, Y_grid = np.meshgrid(np.arange(3), np.arange(3))

                for f in range(8):
                    r, c = f // 4, f % 4
                    ax_k = fig.add_axes([0.05 + c * 0.14, 0.48 - r * 0.38, 0.12, 0.33])
                    K = kernels[f]
                    gy, gx = np.gradient(K)
                    norm_F = np.linalg.norm(K)
                    theta = np.degrees(np.arctan2(-np.mean(gy), np.mean(gx)))

                    ax_k.imshow(K, cmap="coolwarm", norm=norm)
                    for i in range(3):
                        for j in range(3):
                            ax_k.text(j, i, f"{K[i, j]:+.1f}", ha="center", va="center", fontsize=7.5, fontweight="bold")
                    mag = np.sqrt(gx**2 + gy**2)
                    ngx = np.divide(gx, mag, out=np.zeros_like(gx), where=mag > 1e-5)
                    ngy = np.divide(gy, mag, out=np.zeros_like(gy), where=mag > 1e-5)
                    ax_k.quiver(X_grid, Y_grid, ngx, ngy, color="#00FF66", angles="xy", scale=3.5, width=0.02)
                    ax_k.set_xticks([])
                    ax_k.set_yticks([])
                    ax_k.set_title(f"Filtr #{f}\n$\\|W\\|_F={norm_F:.2f}$ | $\\theta\\approx{theta:+.0f}^\\circ$", fontsize=7.5)
                    active_axes.append(ax_k)

                ax_teach = WindowUIHelper.create_teaching_card(fig, rect=[0.66, 0.08, 0.31, 0.77], title="YADROLAR VA GRADIYENT")
                ax_teach.text(0.05, 0.90, "[VEKTOR] Yadro Vaznlari ($W_{i,j}$):\n\n"
                                          "• Qizil: signalni kuchaytiruvchi vaznlar\n"
                                          "• Ko'k: signalni bostiruvchi vaznlar\n"
                                          "• Yashil strelkalar: fazoviy gradiyent\n"
                                          "  o'sish yo'nalishi (Sobel analogi).\n\n"
                                          r"• $\|W\|_F$ — Frobenius normasi (kuch)." + "\n"
                                          r"• $\theta$ — Qirra yo'nalish burchagi.",
                              fontsize=9, color="#1e293b", va="top")
                active_axes.append(ax_teach)

            elif tab_id == 4:
                # Tab 5: Comprehensive Theory & Architecture Masterclass
                ax_doc = fig.add_axes([0.05, 0.08, 0.90, 0.77])
                ax_doc.set_facecolor("#f8fafc")
                for sp in ax_doc.spines.values():
                    sp.set_color("#cbd5e1")
                    sp.set_linewidth(1.5)
                ax_doc.set_xticks([])
                ax_doc.set_yticks([])
                active_axes.append(ax_doc)

                doc_text = (
                    "[5] MNIST-CNN TO'LIQ MATEMATIK VA AMALIY DARSLIK\n"
                    "========================================================================================\n\n"
                    "1. CNN ARXITEKTURASI OQIMI:\n"
                    "   [Kirish Tasviri: (1, 28, 28)]\n"
                    "          ↓ Conv2D (8 ta filtr, 3x3, stride=1, pad=1, He normal vaznlar)\n"
                    "   [Qatlam Chiqishi: (8, 28, 28)]\n"
                    "          ↓ ReLU: f(x) = max(0, x) (Siyraklik: 60-80% piksellar 0 ga aylanadi)\n"
                    "   [Aktivatsiya Xaritasi: (8, 28, 28)]\n"
                    "          ↓ MaxPool2D (2x2, stride=2, translation invariance)\n"
                    "   [Fazoviy Siqilgan Xususiyatlar: (8, 14, 14)]\n"
                    "          ↓ Flatten: (1568 vektor)\n"
                    "          ↓ Dense (1568 -> 10, Softmax Cross-Entropy)\n"
                    "   [Bashorat Ehtimolliklari: 10 ta raqam sinfi]\n\n"
                    "2. ASOSIY XULOSA VA TAVSIYALAR:\n"
                    "   • 1 qavatli CNN lokal qirralarni a'lo darajada o'rganadi, ammo global kontekst (masalan, butun raqamning aylanasimonligi)\n"
                    "     uchun 2-3 qavatli chuqurroq konvolyutsiya tarmoqlari tavsiya etiladi.\n"
                    "   • Softmax ehtimolliklariga so'zsiz ishonmaslik lozim: model adashganda ham 90%+ ishonch ko'rsatishi mumkin.\n"
                    "   • To'liq ekranga o'tish uchun [F11], kattalashtirish uchun [M], saqlash uchun [S] tugmalaridan foydalaning!"
                )
                ax_doc.text(0.04, 0.95, doc_text, fontsize=9.5, color="#0f172a", va="top", fontfamily="monospace")

            fig.canvas.draw_idle()

        render_current_tab()

        # Tab tugmalarini qo'shish (Row 2)
        tab_buttons = []
        n_tabs = len(tab_names)
        x_start = 0.02
        tot_w = 0.96
        gap = 0.006
        tw = (tot_w - (n_tabs - 1) * gap) / n_tabs

        for idx, tname in enumerate(tab_names):
            t_ax = fig.add_axes([x_start + idx * (tw + gap), 0.895, tw, 0.038])
            col = "#0284c7" if idx == state["current_tab"] else "#334155"
            btn = Button(t_ax, tname, color=col, hovercolor="#0369a1")
            btn.label.set_color("white")
            btn.label.set_fontsize(8.5)
            btn.label.set_fontweight("bold")

            def make_tab_cb(target_id):
                def cb(event):
                    state["current_tab"] = target_id
                    for b_i, b_obj in enumerate(tab_buttons):
                        b_obj.color = "#0284c7" if b_i == target_id else "#334155"
                    render_current_tab()
                return cb

            btn.on_clicked(make_tab_cb(idx))
            tab_buttons.append(btn)

        fig._tab_buttons = tab_buttons

        # Klaviatura boshqaruvi: 1..5 va Left/Right
        def on_studio_key(event):
            if event.key in ['1', '2', '3', '4', '5']:
                target = int(event.key) - 1
                if 0 <= target < n_tabs:
                    state["current_tab"] = target
                    for b_i, b_obj in enumerate(tab_buttons):
                        b_obj.color = "#0284c7" if b_i == target else "#334155"
                    render_current_tab()
            elif event.key == 'right':
                state["current_tab"] = (state["current_tab"] + 1) % n_tabs
                for b_i, b_obj in enumerate(tab_buttons):
                    b_obj.color = "#0284c7" if b_i == state["current_tab"] else "#334155"
                render_current_tab()
            elif event.key == 'left':
                state["current_tab"] = (state["current_tab"] - 1) % n_tabs
                for b_i, b_obj in enumerate(tab_buttons):
                    b_obj.color = "#0284c7" if b_i == state["current_tab"] else "#334155"
                render_current_tab()

        fig.canvas.mpl_connect('key_press_event', on_studio_key)

        # Yuqori boshqaruv paneli (Row 1)
        WindowUIHelper.add_top_control_bar(
            fig,
            on_save=lambda e: WindowManager.quick_save(fig, f"tab_{state['current_tab']+1}_studio.png"),
            save_filename="studio_dashboard.png"
        )

        if show:
            plt.show()
        return fig


# =============================================================================
# 7-QISM: INTEGRATSIYA VA IJRO ETUVCHI PIPELINE
# =============================================================================

def run_project_pipeline(epochs: int = 3, batch_size: int = 32, lr: float = 0.03):
    print("=================================================================")
    print("         MNIST-CNN NUMPY ANALITIK PIPELINE ISHGA TUSHDI          ")
    print("=================================================================")

    # 1. Datasetni yuklash
    X_train_full, y_train_full, X_test_full, y_test_full = MNISTPipeline.download_and_extract()

    N_train = 128  # Web-demo uchun kichikroq train to‘plami
    N_test = 200  # Web-demo uchun test to‘plami
    X_train, y_train = X_train_full[:N_train], y_train_full[:N_train]
    X_test, y_test = X_test_full[:N_test], y_test_full[:N_test]

    print(f"O'qitish to'plami: {X_train.shape}, Test to'plami: {X_test.shape}")

    # 2. Model initsializatsiyasi
    model = SimpleCNN()
    ckpt_path = "checkpoints/simple_cnn_mnist.npz"

    if os.path.exists(ckpt_path):
        print("\nMavjud checkpoint topildi. Yuklanmoqda...")
        model.load_weights(ckpt_path)
    elif os.path.exists("simple_cnn_mnist.npz"):
        print("\nMavjud ildiz checkpoint topildi. Yuklanmoqda...")
        model.load_weights("simple_cnn_mnist.npz")
    else:
        print("\nModelni noldan o'qitish boshlandi:")
        criterion = SoftmaxCrossEntropy()
        optimizer = MomentumSGD(model.get_params_and_grads(), lr=lr, momentum=0.9)
        train_loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True)

        for ep in range(epochs):
            total_loss = 0.0
            correct = 0
            for xb, yb in train_loader:
                logits = model.forward(xb)
                loss = criterion.forward(logits, yb)
                total_loss += loss * len(yb)
                correct += np.sum(np.argmax(logits, axis=1) == yb)

                d_loss = criterion.backward()
                model.backward(d_loss)
                optimizer.step()

            acc = (correct / N_train) * 100.0
            print(f"Epoxa [{ep+1}/{epochs}] | Yo'qotish: {total_loss / N_train:.4f} | Aniqlik: {acc:.2f}%")

        model.save_weights(ckpt_path)

    # 3. Test to'plamida baholash
    print("\nTest to'plami bo'yicha to'liq statistik baholash amalga oshirilmoqda...")
    test_preds, test_probs = ModelEvaluator.get_predictions(model, X_test)
    cm, precision, recall, f1, acc = ModelEvaluator.full_report(y_test, test_preds)

    # 4. Tahliliy vizualizatsiyalar (PNG saqlash)
    print("\nGrafik tahlillar va yuqori aniqlikdagi rasmlar saqlanmoqda...")

    os.makedirs("out", exist_ok=True)

    # 4.1. Confusion Matrix
    DiagnosticVisualizer.plot_confusion_matrix(cm, normalize=True, save_path="out/1_confusion_matrix.png", show=False)

    # 4.2. Xato namunalardan galereya
    DiagnosticVisualizer.plot_misclassified_gallery(
        X_test, y_test, test_preds, test_probs, max_images=8, save_path="out/2_misclassified_gallery.png", show=False
    )

    # 4.3. Bitta aniq xato namuna aktivatsiya xaritalari
    err_idx = np.where(y_test != test_preds)[0]
    if len(err_idx) > 0:
        sample_i = err_idx[0]
        DiagnosticVisualizer.plot_sample_activations(
            model=model,
            sample_x=X_test[sample_i],
            true_lbl=y_test[sample_i],
            pred_lbl=test_preds[sample_i],
            probs=test_probs[sample_i],
            save_path="out/3_feature_maps_misclassified.png",
            show=False
        )

    # 4.4. 8 ta konvolyutsiya yadrosi va ularning gradiyent maydoni
    DiagnosticVisualizer.plot_kernels_and_gradients(model.conv.W, save_path="out/4_kernels_gradients.png", show=False)

    print("\n[Muvaffaqiyatli] Barcha diagnostik PNG fayllar saqlandi:")
    print("  1. out/1_confusion_matrix.png")
    print("  2. out/2_misclassified_gallery.png")
    print("  3. out/3_feature_maps_misclassified.png")
    print("  4. out/4_kernels_gradients.png")

    # 5. Master Interactive Studio ishga tushirish
    print("\nBirlashgan Interaktiv Master Studiya ochilmoqda...")
    print("Qisqa klaviatura yo'riqnomasi:")
    print("  [F11] - To'liq ekran (Full-Screen toggle)")
    print("  [M]   - Oynani kattalashtirish / tiklash (Maximize/Restore)")
    print("  [1..5]- Tablar o'rtasida o'tish")
    print("  [Left/Right] - Oldingi / Keyingi tab")
    print("  [S]   - Joriy ko'rinishni saqlash")
    print("  [Esc] - To'liq ekrandan chiqish / Yopish")

    DiagnosticVisualizer.launch_interactive_studio(
        model=model, X_test=X_test, y_test=y_test, test_preds=test_preds, test_probs=test_probs, cm=cm, show=False
    )


if __name__ == "__main__":
    np.random.seed(42)
    run_project_pipeline(epochs=1, batch_size=32, lr=0.03)
