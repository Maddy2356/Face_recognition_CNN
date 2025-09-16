import tensorflow as tf
from keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Create directories if not exist (you'll need data arranged in these)
train_dir = os.path.join(os.getcwd(), 'data', 'train')
val_dir = os.path.join(os.getcwd(), 'data', 'val')

# Augmentation and loading
train_gen = ImageDataGenerator(rescale=1./255, horizontal_flip=True)
val_gen = ImageDataGenerator(rescale=1./255)

train_ds = train_gen.flow_from_directory(train_dir, target_size=(64,64), batch_size=128, class_mode='categorical')
val_ds = val_gen.flow_from_directory(val_dir, target_size=(64,64), batch_size=32, class_mode='categorical')

# Build small CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(train_ds.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, epochs=5, validation_data=val_ds)
model.save('model.h5')
print("✅ model.h5 trained and saved successfully!")