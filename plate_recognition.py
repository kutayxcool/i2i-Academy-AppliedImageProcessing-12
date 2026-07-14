import cv2
import easyocr

img = cv2.imread("car_plate.jpg")
img = cv2.resize(img, (600, 900))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")
plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)

print(f"Bulunan aday sayısı: {len(plates)}")

reader = easyocr.Reader(['en'])

for (x, y, w, h) in plates:
    pad = int(h * 0.15)
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, gray.shape[1])
    y2 = min(y + h + pad, gray.shape[0])

    cropped_color = img[y1:y2, x1:x2]
    resized_color = cv2.resize(cropped_color, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)

    results = reader.readtext(resized_color)
    text = " ".join([res[1] for res in results])
    print("Okunan plaka:", text)

    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Cropped Color", resized_color)

cv2.imshow("Detected Plate", img)
cv2.waitKey(0)
cv2.destroyAllWindows()