import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

class DataProcessor:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def process_and_split(self, target_col_name='Class'):
        """Veriyi yükler, işler, böler ve kaydeder."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Veri seti bulunamadı: {self.dataset_path}")

        # Veriyi oku
        df = pd.read_csv(self.dataset_path)
        
        # Basit temizlik (Eksik verileri doldurma)
        df.fillna(0, inplace=True)

        # X (Öznitelikler) ve y (Etiketler) ayrımı
        # Not: Veri setine göre hedef kolon adı değişebilir, varsayılan 'Class' veya son kolon.
        if target_col_name not in df.columns:
            # Eğer belirtilen kolon yoksa son kolonu hedef al
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
        else:
            X = df.drop(columns=[target_col_name]).values
            y = df[target_col_name].values

        # Label Encoding (String etiketleri sayıya çevir)
        if y.dtype == 'object' or isinstance(y[0], str):
             y = self.label_encoder.fit_transform(y)

        # Veriyi Ölçeklendirme (Scaling) - CNN için kritiktir
        X_scaled = self.scaler.fit_transform(X)

        # %70 Eğitim, %30 Test ayrımı
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.30, random_state=42, stratify=y
        )

        # Verileri DataFrame'e çevirip kaydetme (CSV formatında)
        # Kolaylık olsun diye scale edilmiş veriyi kaydediyoruz
        train_df = pd.DataFrame(X_train)
        train_df['target'] = y_train
        
        test_df = pd.DataFrame(X_test)
        test_df['target'] = y_test

        dataset_dir = os.path.dirname(self.dataset_path)
        train_df.to_csv(os.path.join(dataset_dir, 'egitim_data.csv'), index=False)
        test_df.to_csv(os.path.join(dataset_dir, 'test_data.csv'), index=False)

        # CNN girişi için boyutlandırma (Samples, Features, 1)
        X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test_reshaped = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        return X_train_reshaped, X_test_reshaped, y_train, y_test
    
    def load_test_data(self):
        """Kaydedilmiş test verisini yükler."""
        path = os.path.join(os.path.dirname(self.dataset_path), 'test_data.csv')
        if not os.path.exists(path):
            raise FileNotFoundError("Test verisi bulunamadı. Önce eğitimi başlatın.")
            
        df = pd.read_csv(path)
        y = df['target'].values
        X = df.drop(columns=['target']).values
        
        # CNN için reshape
        X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
        return X_reshaped, y