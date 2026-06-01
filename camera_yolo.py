"""
File camera_yolo.py
===================

Muc dich:
- Chay model YOLO truc tiep voi webcam/camera.
- Mo camera, doc tung khung hinh, dua khung hinh vao model YOLO,
  ve ket qua len anh va hien thi len cua so OpenCV.

Luong chay tong quat:
1. Doc tham so nguoi dung nhap tu command line.
2. Kiem tra file model .pt co ton tai hay khong.
3. Nap model YOLO tu file weights.
4. Mo camera bang OpenCV.
5. Lap lien tuc:
   - Doc 1 frame tu camera.
   - Chay model.predict() tren frame do.
   - Ve bounding box/label len frame.
   - Tinh FPS va hien thi len man hinh.
   - Thoat neu nguoi dung nhan q hoac Esc.
6. Giai phong camera va dong cua so khi ket thuc.
"""

from argparse import ArgumentParser # Dung de doc tham so dong lenh tu terminal
from pathlib import Path # Dung de xu ly duong dan file mot cach an toan va hien dai
import os # Dung de kiem tra he dieu hanh va mo camera voi tham so phu hop
import time

import cv2
from ultralytics import YOLO


def parse_args():
    """
    Tao va doc cac tham so dong lenh cho chuong trinh camera.

    Vi du:
        python camera_yolo.py
        python camera_yolo.py --camera 1
        python camera_yolo.py --conf 0.5 --window-width 1920 --window-height 1080

    Cac gia tri mac dinh duoc chon de chay duoc ngay voi best.pt va camera so 0.
    """
    parser = ArgumentParser(description="Run YOLO on a webcam and show live results.") # Tao doi tuong parser de doc tham so dong lenh

    # File model YOLO da train. Mac dinh la best.pt trong cung thu muc.
    parser.add_argument("--weights", default="best.pt", help="Path to YOLO .pt weights.")

    # Camera index thuong la 0 voi webcam mac dinh, 1/2 neu co nhieu camera.
    parser.add_argument("--camera", type=int, default=0, help="Camera index, usually 0.")

    # conf cang cao thi chi hien thi cac phat hien co do tin cay cao hon.
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")

    # iou dung trong buoc NMS de giam cac box trung lap.
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold.")

    # imgsz lon hon co the bat vat the nho tot hon nhung lam giam FPS.
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")

    # device = cpu de ep chay CPU, device = 0 de chay GPU dau tien neu co.
    parser.add_argument("--device", default=None, help="Device: cpu, 0, 0,1, etc.")

    # width/height la do phan giai khung hinh lay tu camera.
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height.")

    # window-width/window-height chi dieu khien kich thuoc cua so hien thi.
    parser.add_argument("--window-width", type=int, default=1600, help="Display window width.")
    parser.add_argument("--window-height", type=int, default=900, help="Display window height.")
    return parser.parse_args()


def open_camera(camera_index, width, height):
    """
    Mo camera va dat do phan giai mong muon.

    Tren Windows, cv2.CAP_DSHOW giup viec mo webcam on dinh hon trong nhieu truong hop.
    Neu camera khong mo duoc, chuong trinh dung ngay va bao camera index dang loi.
    """
    if os.name == "nt":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera index {camera_index}")

    # Dat kich thuoc frame yeu cau. Camera co the tu dieu chinh neu khong ho tro dung gia tri nay.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    """
    Ham chinh dieu phoi luong camera real-time.

    Khac voi test_yolo.py, file nay khong luu ket qua ra thu muc runs.
    Muc tieu cua file nay la hien thi truc tiep va thoat gon gang khi nguoi dung bam q/Esc.
    """
    args = parse_args()
    weights = Path(args.weights)

    if not weights.exists():
        raise SystemExit(f"Weights file not found: {weights}")

    # Nap model YOLO mot lan duy nhat truoc vong lap de toi uu toc do.
    model = YOLO(str(weights))

    # Mo camera theo index va do phan giai nguoi dung chon.
    cap = open_camera(args.camera, args.width, args.height)

    window_name = "YOLO Camera - press q or Esc to exit"

    # WINDOW_NORMAL cho phep resize cua so, resizeWindow dat kich thuoc ban dau lon hon.
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.window_width, args.window_height)

    # prev_time dung de tinh FPS giua 2 frame lien tiep.
    prev_time = time.time()

    try:
        while True:
            # Doc 1 frame tu camera. ok = False khi camera bi loi hoac mat tin hieu.
            ok, frame = cap.read()
            if not ok:
                print("Cannot read frame from camera.")
                break

            # Chay YOLO tren frame hien tai. verbose=False giup terminal bot in log lien tuc.
            result = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )[0]

            # result.plot() tra ve frame moi da ve bounding box, label va confidence.
            annotated_frame = result.plot()

            # Tinh FPS de biet toc do xu ly hien tai.
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # Ghi FPS len goc trai tren cua frame.
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Hien thi frame da duoc ve ket qua YOLO.
            cv2.imshow(window_name, annotated_frame)

            # waitKey(1) cho OpenCV cap nhat cua so va doc phim nguoi dung bam.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        # Luon giai phong camera va dong cua so, ke ca khi co loi trong vong lap.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Chi chay main khi goi truc tiep: python camera_yolo.py
    main()
