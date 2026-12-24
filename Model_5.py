import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)\
import keras
from keras.models import Sequential
from keras.layers import Conv2D,Flatten,Dense,MaxPooling2D,Dropout,BatchNormalization
from keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import(accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

# Load the variables
data = np.load('Brain_Tumor_Preprocessed.npz')
X_train = data['X_train']
y_train = data['y_train']
X_test = data['X_test']
y_test = data['y_test']



model = Sequential()


# layer 1
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)))
model.add(BatchNormalization())
# layer 2
model.add(Conv2D(64,(3,3), activation='relu'))
model.add(BatchNormalization())
# MaxPooling layer
model.add(MaxPooling2D(2,2))


model.add(Conv2D(64,(3,3),activation='relu'))
model.add(BatchNormalization())
model.add(Conv2D(64,(3,3), activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(BatchNormalization())
model.add(Conv2D(128,(3,3), activation='relu'))
model.add(BatchNormalization())
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(2,2))
model.add(Conv2D(128,(3,3), activation='relu'))
model.add(BatchNormalization())
model.add(Conv2D(256,(3,3),activation='relu'))
model.add(BatchNormalization())
model.add(MaxPooling2D(2,2))
model.add(Dropout(0.3))

# For classification 
model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(4, activation='softmax')) 


# Compiling the model
model.compile(loss= 'sparse_categorical_crossentropy', optimizer='Adam', metrics = ['accuracy'])

checkpoint = ModelCheckpoint(
    'best_model.keras',        # file to save to
    monitor='val_loss',        # what to watch
    save_best_only=True,       # only overwrite when it improves
    verbose=1                  # prints a message when it saves
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=4,                # stop after 4 epochs with no improvement
    restore_best_weights=True  # put the best weights back in the model at the end
)

# Training the model
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=42
)

history = model.fit(X_tr, y_tr,
                    epochs=20,
                    validation_data=(X_val, y_val),
                    callbacks=[checkpoint, early_stop])
# Save the history variable
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

# Saving the model
model.save('my_model.keras')

# Predict on the test set
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

labels = [1, 2, 3]
class_names = ['1', '2', '3']   

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("F1-score :", f1_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))

print(classification_report(y_test, y_pred, labels=labels, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=labels)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap='Blues')
plt.show()

