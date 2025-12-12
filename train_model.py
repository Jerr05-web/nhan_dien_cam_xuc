import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Đường dẫn tới dataset
train_dir = r"C:\Users\Acer\PycharmProjects\DoAn_XLA\Dataset\train"
test_dir = r"C:\Users\Acer\PycharmProjects\DoAn_XLA\Dataset\test"

# Ảnh màu
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode='rgb',
    class_mode='categorical'
)

test_set = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode='rgb',
    class_mode='categorical'
)
# Xác định số lớp
num_classes = len(train_set.class_indices)
print("Số lớp:", num_classes)
print("Các lớp:", train_set.class_indices)

# CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# Biên dịch mô hình
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Huấn luyện
model.fit(train_set, validation_data=test_set, epochs=25)

# Lưu mô hình
model.save('Emotion1.h5')
print(" Đã huấn luyện và lưu model thành công: Emotion1.h5")
