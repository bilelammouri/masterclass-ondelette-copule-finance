"""
TP5_PhD_Advanced/tp5_2_wavelet_lstm.py
=======================================
NIVEAU Ph.D. — Module 2 : Wavelet-LSTM (Deep Learning)

Objectifs :
    1. Décomposer les séries temporelles avec MODWT.
    2. Utiliser les détails (D1...Dn) comme caractéristiques (Features).
    3. Entraîner un réseau LSTM (Keras/TensorFlow) pour prédire la volatilité 
       ou la direction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
import sys, os

# Désactivation des logs de compilation TensorFlow pour plus de propreté
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_tp_dataset

def prepare_wavelet_features(series, level=4, wavelet='sym4'):
    """Applique la MODWT et retourne les détails comme features"""
    # PyWavelets swt est l'équivalent de la MODWT (Stationary Wavelet Transform)
    # PyWavelets nécessite que la longueur du signal soit multiple de 2^level
    n = len(series)
    n_padded = int(np.ceil(n / (2**level))) * (2**level)
    pad_len = n_padded - n
    padded_series = np.pad(series, (0, pad_len), 'edge')
    
    coeffs = pywt.swt(padded_series, wavelet, level=level, trim_approx=True)
    # coeffs contient [A_level, D_level, ..., D1]
    # On extrait D1 à D4
    features = []
    for i in range(1, level + 1): # i=1(D_level) à i=level(D1)
        features.append(coeffs[i][:n]) # On retire le padding
        
    # features contient [D4, D3, D2, D1]
    return np.column_stack(features)

def create_lstm_dataset(features, target, time_steps=10):
    """Crée les séquences (X, y) pour le LSTM"""
    X, y = [], []
    for i in range(len(features) - time_steps):
        X.append(features[i:(i + time_steps)])
        y.append(target[i + time_steps])
    return np.array(X), np.array(y)

def tp5_2_wavelet_lstm(
    dataset: str = "sp500_gold",
    epochs: int = 10,  # Faible par défaut pour exécution rapide
    save_fig: bool = False,
    figname: str = "tp5_2_lstm.png"
):
    print("\n[TP5 - Mod 2] Réseaux de Neurones & Deep Learning (Wavelet-LSTM)")
    print("----------------------------------------------------------------")
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
    except ImportError:
        print("[ERREUR] TensorFlow n'est pas installé. Lancez 'pip install tensorflow'.")
        return
        
    print(f"Téléchargement du dataset : {dataset}...")
    df = get_tp_dataset(dataset, start="2010-01-01", end="2023-12-31").dropna()
    r_sp500 = df.iloc[:, 0].values
    
    # Cible : Prédire si le rendement sera positif (1) ou négatif (0)
    target = (r_sp500 > 0).astype(int)
    
    print("\nExtraction des Features via MODWT (SWT en Python)...")
    X_features = prepare_wavelet_features(r_sp500, level=4, wavelet='sym4')
    print(f"Shape des features Ondelettes : {X_features.shape}")
    
    time_steps = 10
    X, y = create_lstm_dataset(X_features, target, time_steps=time_steps)
    
    # Train / Test split (80% / 20%)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"Set d'entraînement : X={X_train.shape}, y={y_train.shape}")
    print(f"Set de test        : X={X_test.shape}, y={y_test.shape}")
    
    print("\nConstruction du modèle LSTM...")
    model = Sequential([
        LSTM(32, activation='relu', input_shape=(time_steps, X_train.shape[2]), return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid') # Classification binaire
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print(f"\nEntraînement du modèle (Epochs = {epochs})...")
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=32, 
                        validation_split=0.1, verbose=1)
                        
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nPerformances sur l'échantillon de Test :")
    print(f"  Accuracy (Précision) : {acc*100:.2f}%")
    print(f"  Note: Une précision > 50% indique une capacité prédictive supérieure à l'aléatoire.")
    
    # VISUALISATION
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Entraînement du Wavelet-LSTM", fontsize=14, fontweight='bold')
    
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Fonction de Perte (Loss)')
    axes[0].set_xlabel('Epochs')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['accuracy'], label='Train Acc')
    axes[1].plot(history.history['val_accuracy'], label='Val Acc')
    axes[1].set_title('Précision (Accuracy)')
    axes[1].set_xlabel('Epochs')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    if save_fig:
        plt.savefig(figname, dpi=150)
    plt.show()

def run_tp5_2(save_all: bool = False):
    tp5_2_wavelet_lstm(save_fig=save_all)

if __name__ == "__main__":
    run_tp5_2(save_all=False)
