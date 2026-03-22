import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
import numpy as np

model = tf.keras.models.load_model("models/fer_model.hdf5")

test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    "test",                    # ← correct path (root level)
    target_size=(48, 48),
    color_mode="grayscale",
    batch_size=64,
    class_mode="categorical",
    shuffle=False
)

loss, accuracy = model.evaluate(test_generator)
print(f"\nCNN Test Accuracy: {accuracy * 100:.2f}%")
print(f"CNN Test Loss: {loss:.4f}")

y_pred = np.argmax(model.predict(test_generator), axis=1)
y_true = test_generator.classes
print("\nClassification Report:")
print(classification_report(y_true, y_pred,
      target_names=list(test_generator.class_indices.keys())))