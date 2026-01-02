import tkinter as tk
from tkinter import ttk, scrolledtext
import threading
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from src.veri_onisleme import DataProcessor
from src.model import MalwareCNN
import numpy as np
from tensorflow.keras.utils import to_categorical

class AppLogger:
    """Logları GUI'deki Text widget'ına yönlendiren sınıf"""
    def __init__(self, text_widget):
        self.text_widget = text_widget

    def log(self, message):
        self.text_widget.config(state='normal')
        self.text_widget.insert(tk.END, f">> {message}\n")
        self.text_widget.see(tk.END)
        self.text_widget.config(state='disabled')

class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Windows Malware Tespiti - CNN & SOMLAP")
        self.geometry("1000x800")
        
        # Yollar
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.dataset_path = os.path.join(self.base_dir, 'dataset', 'SOMLAP.csv')
        
        self.processor = DataProcessor(self.dataset_path)
        self.model = None
        self.history = None

        self._init_ui()

    def _init_ui(self):
        # Üst Panel (Butonlar)
        control_frame = ttk.LabelFrame(self, text="Kontrol Paneli", padding=10)
        control_frame.pack(fill="x", padx=10, pady=5)

        self.btn_train = ttk.Button(control_frame, text="Eğitimi Başlat", command=self.start_training_thread)
        self.btn_train.pack(side="left", padx=5)

        self.btn_test = ttk.Button(control_frame, text="Test Başlat", command=self.start_testing_thread, state="disabled")
        self.btn_test.pack(side="left", padx=5)

        # Orta Panel (Loglar)
        log_frame = ttk.LabelFrame(self, text="Sistem Logları", padding=10)
        log_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.txt_log = scrolledtext.ScrolledText(log_frame, height=10, state='disabled', bg="#f0f0f0")
        self.txt_log.pack(fill="both", expand=True)
        
        self.logger = AppLogger(self.txt_log)

        # Alt Panel (Grafikler)
        self.graph_frame = ttk.LabelFrame(self, text="Eğitim ve Test Sonuçları", padding=10)
        self.graph_frame.pack(fill="both", expand=True, padx=10, pady=5)

    def start_training_thread(self):
        self.btn_train.config(state="disabled")
        threading.Thread(target=self.run_training, daemon=True).start()

    def run_training(self):
        try:
            self.logger.log("Veri işleme başlatılıyor...")
            X_train, X_test, y_train, y_test = self.processor.process_and_split()
            self.logger.log(f"Veri ayrıldı: Eğitim ({len(X_train)}), Test ({len(X_test)})")
            self.logger.log("Eğitim ve Test verileri /dataset altına kaydedildi.")

            # Model Oluşturma
            num_classes = len(np.unique(y_train))
            input_shape = (X_train.shape[1], 1)
            
            self.model = MalwareCNN.build_model(input_shape, num_classes)
            loss_fn = 'binary_crossentropy' if num_classes <= 2 else 'sparse_categorical_crossentropy'
            
            self.model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])
            self.logger.log("CNN Modeli derlendi.")

            # Eğitim (Callback ile her epoch loglanabilir ama basit tutuyoruz)
            self.logger.log("Eğitim başlıyor (Epoch: 5)...")
            self.history = self.model.fit(
                X_train, y_train,
                epochs=5,
                batch_size=32,
                validation_split=0.1,
                verbose=0
            )
            
            self.logger.log("Eğitim tamamlandı!")
            self.btn_test.config(state="normal")
            self.btn_train.config(state="normal")
            
            # Grafiği çiz (Accuracy)
            self.plot_results(self.history.history['accuracy'], self.history.history['val_accuracy'], metric="Doğruluk")

        except Exception as e:
            self.logger.log(f"HATA: {str(e)}")
            self.btn_train.config(state="normal")

    def start_testing_thread(self):
        threading.Thread(target=self.run_testing, daemon=True).start()

    def run_testing(self):
        try:
            self.logger.log("Test işlemi başlatılıyor...")
            X_test, y_test = self.processor.load_test_data()
            
            loss, acc = self.model.evaluate(X_test, y_test, verbose=0)
            self.logger.log(f"Test Sonuçları -> Kayıp: {loss:.4f}, Doğruluk: %{acc*100:.2f}")
            
            # Burada test sonuçlarını bar grafiği olarak gösterebiliriz
            self.plot_test_result(acc)

        except Exception as e:
            self.logger.log(f"HATA: {str(e)}")

    def plot_results(self, train_metric, val_metric, metric="Metric"):
        # Eski grafikleri temizle
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(train_metric, label=f'Eğitim {metric}')
        ax.plot(val_metric, label=f'Doğrulama {metric}')
        ax.set_title(f'Model {metric} Grafiği')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(True)

        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_test_result(self, accuracy):
         # Test sonucunu mevcut grafiğin yanına veya altına ekleyebiliriz ama 
         # kullanıcı "en altta" istediği için grafiği güncelliyoruz.
         self.logger.log("Grafik test sonucuyla güncellendi.")
         
         # Basit bir bar grafik ile başarıyı gösterelim
         for widget in self.graph_frame.winfo_children():
            widget.destroy()
            
         fig, ax = plt.subplots(figsize=(8, 3))
         ax.bar(['Test Doğruluk'], [accuracy], color='green')
         ax.set_ylim(0, 1)
         ax.set_title(f'Test Seti Başarısı: %{accuracy*100:.2f}')
         
         canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
         canvas.draw()
         canvas.get_tk_widget().pack(fill="both", expand=True)