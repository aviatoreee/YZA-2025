import tensorflow as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input

class MalwareCNN:
    @staticmethod
    def build_model(input_shape, num_classes):
        model = Sequential()
        
        # Giriş Katmanı
        model.add(Input(shape=input_shape))
        
        # 1. Konvolüsyon Bloğu
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
        model.add(MaxPooling1D(pool_size=2))
        
        # 2. Konvolüsyon Bloğu
        model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
        model.add(MaxPooling1D(pool_size=2))
        
        # Flatten ve Dense Katmanları
        model.add(Flatten())
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.5)) # Overfitting önlemek için
        
        # Çıkış Katmanı
        # Binary (0/1) veya Multi-class durumuna göre ayar
        if num_classes == 2 or num_classes == 1:
            model.add(Dense(1, activation='sigmoid'))
        else:
            model.add(Dense(num_classes, activation='softmax'))
            
        return model