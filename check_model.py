import tensorflow as tf

model = tf.keras.models.load_model("model.h5", compile=False)
print("✅ Input shape:", model.input_shape)
print("✅ Output shape:", model.output_shape)
