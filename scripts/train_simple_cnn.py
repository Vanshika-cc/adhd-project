import numpy as np
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path

def load_dataset(file_path="data/small_dataset.pkl"):
    """Load the prepared dataset."""
    print("📂 Loading dataset...")
    with open(file_path, 'rb') as f:
        dataset = pickle.load(f)
    
    X = dataset['X']
    y = dataset['y']
    
    print(f"✅ Loaded: {X.shape[0]} subjects")
    print(f"   ADHD: {np.sum(y==1)}, Control: {np.sum(y==0)}")
    
    return X, y

def create_simple_3d_cnn(input_shape=(128, 128, 128, 1)):
    """Create a simple 3D CNN for brain classification."""
    
    model = keras.Sequential([
        # First conv block
        layers.Conv3D(8, kernel_size=3, activation='relu', input_shape=input_shape),
        layers.MaxPooling3D(pool_size=2),
        layers.BatchNormalization(),
        
        # Second conv block
        layers.Conv3D(16, kernel_size=3, activation='relu'),
        layers.MaxPooling3D(pool_size=2),
        layers.BatchNormalization(),
        
        # Third conv block
        layers.Conv3D(32, kernel_size=3, activation='relu'),
        layers.MaxPooling3D(pool_size=2),
        layers.BatchNormalization(),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model

def train_model(dataset_path="data/small_dataset.pkl", epochs=20):
    """Train the CNN model."""
    
    print("\n🧠 ADHD CLASSIFICATION - SIMPLE CNN")
    print("=" * 60)
    
    # Load data
    X, y = load_dataset(dataset_path)
    
    # Normalize to [0, 1]
    X = (X - X.min()) / (X.max() - X.min())
    
    # Add channel dimension (required for Conv3D)
    X = X[..., np.newaxis]
    
    print(f"\n📊 Data prepared: {X.shape}")
    
    # Split train/test (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Train: {len(X_train)} subjects")
    print(f"   Test: {len(X_test)} subjects")
    
    # Create model
    print("\n🔨 Building model...")
    model = create_simple_3d_cnn(input_shape=X_train.shape[1:])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n📋 Model Summary:")
    model.summary()
    
    # Train
    print(f"\n🚀 Training for {epochs} epochs...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=2,
        verbose=1
    )
    
    # Evaluate
    print("\n📊 RESULTS")
    print("=" * 60)
    
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"Training Accuracy: {train_acc*100:.2f}%")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    
    # Save model
    model_path = "checkpoints/simple_cnn_model.h5"
    Path(model_path).parent.mkdir(exist_ok=True)
    model.save(model_path)
    print(f"\n💾 Model saved to: {model_path}")
    
    # Plot training history
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """Plot training curves."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Test')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Test')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
    print(f"📊 Training curves saved to: results/training_history.png")

if __name__ == "__main__":
    # Create results folder
    Path("results").mkdir(exist_ok=True)
    
    # Train model
    model, history = train_model(epochs=20)
    
    print("\n✅ Training complete!")