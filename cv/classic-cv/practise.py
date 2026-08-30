import cv2
import numpy as np

# Загрузка изображения
img: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]] = cv2.imread('./cv/images/strawberry.jpeg', cv2.IMREAD_GRAYSCALE)  # ty: ignore[invalid-assignment]

# Яркость — простая гистограмма
mean_brightness = img.mean()
if mean_brightness > 200:
    print("Пересвет")
elif mean_brightness < 50:
    print("Слишком темно")

# Границы — фильтр Собеля
grad_x= cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
magnitude = cv2.magnitude(grad_x, grad_y)
edges = cv2.convertScaleAbs(magnitude)

cv2.imshow("Sobel", edges)
if cv2.waitKey(0) & 0xFF:
    cv2.destroyAllWindows()


# Блюр — гауссов фильтр
blurred = cv2.GaussianBlur(img, (21, 21), 0)

cv2.imshow("Blurred", blurred)
if cv2.waitKey(0) & 0xFF:
    cv2.destroyAllWindows()

# Обнаружение блюра — лапласиан
laplacian_var = cv2.Laplacian(blurred, cv2.CV_64F).var()

print(f"Variance of Laplacian: {laplacian_var}")

if laplacian_var < 100:
    print("Изображение размыто")