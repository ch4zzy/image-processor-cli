import cv2
import numpy as np
import argparse
import sys
from pathlib import Path


class ImageProcessor:
    
    def __init__(self, input_path: str):
        self.input_path = Path(input_path)
        if not self.input_path.exists():
            print(f"Помилка: Файл {self.input_path} не знайдено.")
            sys.exit(1)
            
        self.image = cv2.imread(str(self.input_path))
        if self.image is None:
            print("Помилка: Не вдалося прочитати зображення. Перевірте формат файлу.")
            sys.exit(1)

    def linear_brightness_contrast(self, alpha: float = 1.0, beta: int = 0):
        """
        Лінійна корекція яскравості та контрасту.
        :param alpha: Контраст (1.0 - без змін, >1.0 - збільшення).
        :param beta: Яскравість (0 - без змін, >0 - світліше, <0 - темніше).
        """
        self.image = cv2.convertScaleAbs(self.image, alpha=alpha, beta=beta)
        print(f"[+] Застосовано лінійну корекцію: alpha={alpha}, beta={beta}")

    def gamma_correction(self, gamma: float = 1.0):
        """
        Нелінійна гамма-корекція.
        :param gamma: Значення гамми (<1 - висвітлення тіней, >1 - затемнення світлих ділянок).
        """
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        self.image = cv2.LUT(self.image, table)
        print(f"[+] Застосовано гамма-корекцію: gamma={gamma}")

    def median_filter(self, kernel_size: int = 5):
        """
        Медіанний фільтр (ефективний проти імпульсного шуму типу "сіль і перець").
        :param kernel_size: Розмір ядра (повинен бути непарним, наприклад 3, 5, 7).
        """
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.image = cv2.medianBlur(self.image, kernel_size)
        print(f"[+] Застосовано медіанний фільтр: ядро {kernel_size}x{kernel_size}")

    def gaussian_filter(self, kernel_size: int = 5):
        """
        Фільтр Гауса (для загального згладжування та розмиття).
        :param kernel_size: Розмір ядра (повинен бути непарним).
        """
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.image = cv2.GaussianBlur(self.image, (kernel_size, kernel_size), 0)
        print(f"[+] Застосовано фільтр Гауса: ядро {kernel_size}x{kernel_size}")

    def save_image(self, output_path: str):
        """Збереження результату на диск."""
        cv2.imwrite(output_path, self.image)
        print(f"[*] Результат успішно збережено у: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Утиліта для обробки та фільтрації зображень.")
    parser.add_argument("input", help="Шлях до вхідного зображення")
    parser.add_argument("output", help="Шлях для збереження результату")
    
    parser.add_argument("--alpha", type=float, default=1.0, help="Коефіцієнт контрасту (напр. 1.2)")
    parser.add_argument("--beta", type=int, default=0, help="Зсув яскравості (напр. 30 або -30)")
    parser.add_argument("--gamma", type=float, default=1.0, help="Гамма-корекція (напр. 0.5 або 2.0)")
    
    parser.add_argument("--median", type=int, help="Застосувати медіанний фільтр із вказаним розміром ядра")
    parser.add_argument("--gaussian", type=int, help="Застосувати фільтр Гауса із вказаним розміром ядра")

    args = parser.parse_args()

    processor = ImageProcessor(args.input)

    if args.alpha != 1.0 or args.beta != 0:
        processor.linear_brightness_contrast(alpha=args.alpha, beta=args.beta)
        
    if args.gamma != 1.0:
        processor.gamma_correction(gamma=args.gamma)
        
    if args.median:
        processor.median_filter(kernel_size=args.median)
        
    if args.gaussian:
        processor.gaussian_filter(kernel_size=args.gaussian)

    processor.save_image(args.output)


if __name__ == "__main__":
    main()
