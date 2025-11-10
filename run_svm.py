import os
import cv2
import numpy as np
import pandas as pd
import random
import time
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import logging
# Định nghĩa từ điển sign_names
sign_names = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing (vehicles >3.5t)",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles >3.5t prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve (left)",
    20: "Dangerous curve (right)",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing (vehicles >3.5t)"
}


# --- CLASS MULTICLASS SVM ---
class MulticlassSVM:
    def __init__(self, reg=0.1, lr=1e-7, num_iters=200, batch_size=512):
        self.reg = reg
        self.lr = lr
        self.num_iters = num_iters
        self.batch_size = batch_size
        self.W = None  # Trọng số W (sẽ bao gồm cả bias)
        self.loss_history = []

    def _svm_loss_vectorized(self, W, X_batch, y_batch):
        """
        Hàm loss và gradient đã được vector hóa.
        Lưu ý: X_batch ở đây là X đã được thêm cột bias.
        """
        d, C = W.shape
        N = X_batch.shape[0]

        # Tính điểm số: Z = X.W
        Z = X_batch.dot(W)
        id0 = np.arange(N)
        correct_class_score = Z[id0, y_batch].reshape(N, 1)

        # Tính margins (Hinge Loss)
        margins = np.maximum(0, Z - correct_class_score + 1)
        margins[id0, y_batch] = 0  # Không tính loss cho lớp đúng

        # Tính tổng loss (data loss + regularization loss)
        loss = np.sum(margins) / N + 0.5 * self.reg * np.sum(W * W)

        # Tính gradient (dW)
        F = (margins > 0).astype(int)
        F[id0, y_batch] = np.sum(-F, axis=1)  # Kỹ thuật tính grad cho lớp đúng

        dW = X_batch.T.dot(F) / N + self.reg * W

        return loss, dW

    def fit(self, X, y):
        """
        Huấn luyện mô hình.
        X: Dữ liệu đầu vào (N, D) - CHƯA có bias.
        y: Nhãn (N,)
        """

        # --- BỔ SUNG BIAS TRICK ---
        # Thêm cột 1 vào X
        N, D = X.shape
        X_biased = np.concatenate((X, np.ones((N, 1))), axis=1)
        # Giờ X_biased có kích thước (N, D+1)

        num_classes = len(np.unique(y))

        # Khởi tạo W với kích thước (D+1, C)
        # Hàng cuối cùng của W sẽ là các giá trị bias 'b'
        if self.W is None:
            self.W = 0.00001 * np.random.randn(D + 1, num_classes)

        print(f"Bắt đầu huấn luyện mô hình SVM với {num_classes} lớp...")
        self.loss_history = []

        for it in range(self.num_iters):
            # Xáo trộn dữ liệu (dùng index trên X_biased)
            mix_ids = np.random.permutation(N)
            n_batches = int(np.ceil(N / float(self.batch_size)))
            epoch_loss = 0

            for ib in range(n_batches):
                # Lấy mini-batch
                ids = mix_ids[self.batch_size * ib: min(self.batch_size * (ib + 1), N)]

                # Quan trọng: Lấy batch từ X_biased, không phải X gốc
                X_batch, y_batch = X_biased[ids], y[ids]

                # Tính loss và gradient
                loss_batch, dW = self._svm_loss_vectorized(self.W, X_batch, y_batch)
                epoch_loss += loss_batch

                # Cập nhật trọng số (Gradient Descent)
                self.W -= self.lr * dW

            self.loss_history.append(epoch_loss / n_batches)
            if (it + 1) % 10 == 0:
                print(f"Epoch {it + 1}/{self.num_iters}, loss = {self.loss_history[-1]:.6f}")

        print("Huấn luyện hoàn tất.")

    def predict(self, X):
        """
        Dự đoán nhãn cho dữ liệu mới.
        X: Dữ liệu đầu vào (N_test, D) 
        """
        # --- BỔ SUNG BIAS TRICK ---
        X_biased = np.concatenate((X, np.ones((X.shape[0], 1))), axis=1)

        # Tính điểm số
        Z = X_biased.dot(self.W)

        # Trả về lớp có điểm số cao nhất
        return np.argmax(Z, axis=1)




# --- CÁC HÀM HỖ TRỢ ---
def load_gtsrb_data(base_path):
    # Đường dẫn tới tập dữ liệu
    train_csv_path = os.path.join(base_path, 'Train.csv')
    test_csv_path = os.path.join(base_path, 'Test.csv')

    # Đọc dữ liệu từ file CSV
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)

    # Giả định cột 'Path' chứa đường dẫn hình ảnh và 'ClassId' là nhãn
    # Định nghĩa X_train_paths và y_train
    X_train_paths = [os.path.join(base_path, path) for path in train_df['Path']]
    y_train = train_df['ClassId'].values

    # Định nghĩa X_test_paths và y_test
    X_test_paths = [os.path.join(base_path, path) for path in test_df['Path']]
    y_test = test_df['ClassId'].values
    return X_train_paths, y_train, X_test_paths, y_test


def gaussian_blur_manual(img):
    """
    Gaussian Blur 3x3 vectorized
    """
    kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32)
    kernel /= np.sum(kernel)  # Chuẩn hóa

    # Padding ảnh
    padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode='reflect')
    h, w, c = img.shape

    # Lấy các vùng con 3x3 cho toàn ảnh bằng slicing
    result = (
        padded[0:h, 0:w, :] * kernel[0,0] +
        padded[0:h, 1:w+1, :] * kernel[0,1] +
        padded[0:h, 2:w+2, :] * kernel[0,2] +

        padded[1:h+1, 0:w, :] * kernel[1,0] +
        padded[1:h+1, 1:w+1, :] * kernel[1,1] +
        padded[1:h+1, 2:w+2, :] * kernel[1,2] +

        padded[2:h+2, 0:w, :] * kernel[2,0] +
        padded[2:h+2, 1:w+1, :] * kernel[2,1] +
        padded[2:h+2, 2:w+2, :] * kernel[2,2]
    )

    return np.clip(result, 0, 255).astype(np.uint8)



def bgr_to_yuv_manual(img_bgr):
    # Chuyển sang float để tính chính xác hơn
    img = img_bgr.astype(np.float32)

    # Hệ số chuyển đổi (theo thứ tự B, G, R)
    Y = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
    U = -0.14713 * img[:, :, 2] - 0.28886 * img[:, :, 1] + 0.436 * img[:, :, 0] + 128
    V =  0.615 * img[:, :, 2] - 0.51499 * img[:, :, 1] - 0.10001 * img[:, :, 0] + 128

    # Ghép lại thành ảnh YUV
    img_yuv = np.stack((Y, U, V), axis=-1)

    # Ép về kiểu 8-bit hợp lệ
    return np.clip(img_yuv, 0, 255).astype(np.uint8)

def preprocess_image_yuv(image_path):
    """Đọc ảnh, resize, áp dụng Gaussian Blur và chuyển sang không gian màu YUV."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Failed to read image: {image_path}")
        return None

    img_resized = cv2.resize(img, (64,64))
    img_blurred = gaussian_blur_manual(img_resized)
    img_yuv = bgr_to_yuv_manual(img_blurred)

    # print(f"Preprocessed image: {image_path}, shape: {img_yuv.shape}")
    return img_yuv

# Hàm hog without thư viện :D
def extract_hog_features(image, cell_size=(8, 8), block_size=(2, 2), nbins=9):
    # Lấy kênh độ sáng (Y)
    gray = image[:, :, 0].astype(np.float32)

    # Tính gradient theo X và Y
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)

    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180)
    h, w = gray.shape
    cell_h, cell_w = cell_size

    n_cells_x = w // cell_w
    n_cells_y = h // cell_h

    # Tạo histogram hướng cho từng cell
    orientation_hist = np.zeros((n_cells_y, n_cells_x, nbins))
    bin_width = 180 / nbins

    for i in range(n_cells_y):
        for j in range(n_cells_x):
            cell_magnitude = magnitude[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            cell_angle = angle[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            hist = np.zeros(nbins)
            for k in range(cell_magnitude.shape[0]):
                for l in range(cell_magnitude.shape[1]):
                    bin_idx = int(cell_angle[k, l] // bin_width) % nbins
                    hist[bin_idx] += cell_magnitude[k, l]
            orientation_hist[i, j, :] = hist

    # Chuẩn hóa theo block
    block_h, block_w = block_size
    eps = 1e-5
    hog_features = []
    for y in range(n_cells_y - block_h + 1):
        for x in range(n_cells_x - block_w + 1):
            block = orientation_hist[y:y + block_h, x:x + block_w, :].ravel()
            norm = np.sqrt(np.sum(block ** 2) + eps)
            hog_features.extend(block / norm)
    return np.array(hog_features)


def process_data(image_paths):
    """Áp dụng tiền xử lý và trích xuất đặc trưng cho một danh sách ảnh."""
    features_list = []
    for path in image_paths:
        processed_img = preprocess_image_yuv(path)
        if processed_img is not None:
            hog_features = extract_hog_features(processed_img)
            features_list.append(hog_features)
        else:
            print(f"Skipping image: {path}")
    print(f"Processed {len(features_list)}/{len(image_paths)} images successfully")
    return np.array(features_list)


def classify_random_test_image(X_test_paths, y_test, model, scaler, sign_names_dict):
    random_index = random.randint(0, len(X_test_paths) - 1)
    image_path = X_test_paths[random_index]
    true_label_id = y_test[random_index]

    # Xử lý ảnh đơn lẻ
    preprocessed_image = preprocess_image_yuv(image_path)
    hog_features = extract_hog_features(preprocessed_image).reshape(1, -1)
    # Phải dùng scaler đã `fit` trên tập train
    scaled_features = scaler.transform(hog_features)

    predicted_label_id = model.predict(scaled_features)[0]
    true_label_name = sign_names_dict.get(true_label_id, "Không rõ")
    predicted_label_name = sign_names_dict.get(predicted_label_id, "Không rõ")

    # Hiển thị
    display_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    plt.imshow(display_image)
    plt.title(f"Ảnh test số: {random_index}")
    plt.axis('off')
    plt.show()

    print(f"--- Phân loại ảnh: {os.path.basename(image_path)} ---")
    print(f"✅ Nhãn thực tế:     Lớp {true_label_id} - {true_label_name}")
    print(f"🤖 Dự đoán của mô hình: Lớp {predicted_label_id} - {predicted_label_name}")
    print("\n=> KẾT QUẢ: CHÍNH XÁC 👍" if true_label_id == predicted_label_id else "\n=> KẾT QUẢ: KHÔNG CHÍNH XÁC 👎")


def visualize_training_loss(model):
    """
    Vẽ đồ thị loss trong quá trình huấn luyện SVM.
    """
    if not hasattr(model, 'loss_history') or len(model.loss_history) == 0:
        print("Không có dữ liệu loss để hiển thị.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(model.loss_history, label='Training Loss', color='blue')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Quá trình huấn luyện SVM")
    plt.legend()
    plt.grid(True)
    plt.show()







    # 1. Tải dữ liệu
dataset_base_path =  r"D:\Project\SVM\kagglehub\datasets\meowmeowmeowmeowmeow\gtsrb-german-traffic-sign\versions\1"
print("Bước 1: Tải dữ liệu...")
X_train_paths, y_train, X_test_paths, y_test = load_gtsrb_data(dataset_base_path)
print(f"Đã tải {len(X_train_paths)} ảnh huấn luyện và {len(X_test_paths)} ảnh kiểm tra.")


    # 2. Tiền xử lý và trích xuất đặc trưng
print("\nBước 2 & 3: Tiền xử lý và trích xuất đặc trưng...")
X_train_features = process_data(X_train_paths)
X_test_features = process_data(X_test_paths)


    # 3. Chuẩn hóa dữ liệu
print("\nBước 3.5: Chuẩn hóa dữ liệu đặc trưng...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_features)
X_test_scaled = scaler.transform(X_test_features)
print("Chuẩn hóa hoàn tất.")

    # 4. Huấn luyện mô hình
print("\nBước 4: Huấn luyện mô hình MulticlassSVM...")
custom_svm = MulticlassSVM(lr=1e-3, reg=0.01, num_iters=500, batch_size=512)
start_time = time.time()
custom_svm.fit(X_train_scaled, y_train)
print(f"Hoàn thành huấn luyện trong {time.time() - start_time:.2f} giây.")

visualize_training_loss(custom_svm)

    # 5. Đánh giá mô hình
print("\nBước 5: Đánh giá mô hình trên tập kiểm tra...")
y_pred = custom_svm.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Độ chính xác trên tập kiểm tra: {accuracy * 100:.2f}%")
print("\nBáo cáo phân loại chi tiết:")
print(classification_report(y_test, y_pred, zero_division=0))


    # 6. Kiểm tra một ảnh ngẫu nhiên
print("\n--- Bắt đầu kiểm tra một ảnh ngẫu nhiên từ tập test ---")
classify_random_test_image(X_test_paths, y_test, custom_svm, scaler, sign_names)






# <--- BẮT ĐẦU LƯU MÔ HÌNH --->
print("\nBước 4.5: Lưu mô hình đã huấn luyện...")
    # 1. Lưu ma trận trọng số W
np.save('svm_weights.npy', custom_svm.W)
    # 2. Lưu đối tượng scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Đã lưu 'svm_weights.npy' và 'scaler.pkl' thành công.")
    # <--- KẾT THÚC CODE LƯU MÔ HÌNH --->

