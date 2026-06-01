"""
File test_yolo.py
=================

Muc dich:
- Chay model YOLO voi thu vien Ultralytics tren anh, video, thu muc anh,
  URL hoac camera.
- Neu co tham so --data, file nay se chuyen sang che do danh gia model
  bang data.yaml thay vi chay du doan.

Luong chay tong quat:
1. Doc tham so nguoi dung nhap tu command line.
2. Kiem tra file model .pt co ton tai hay khong.
3. Nap model YOLO tu file weights.
4. Neu co --data: chay model.val() de tinh metric danh gia.
5. Neu khong co --data: chay model.predict() tren nguon dau vao --source.
6. In tom tat so luong doi tuong phat hien duoc va luu ket qua vao thu muc output.
7. default la luu vao runs/detect/test, neu chay lai se tao thu muc test2, test3... de khong ghi de ket qua cu.
"""

from argparse import ArgumentParser
from collections import Counter # Dung de dem so luong moi lop doi tuong duoc phat hien
from pathlib import Path


def parse_args():
    """
    Tao va doc cac tham so dong lenh.

    Vi du:
        python test_yolo.py --source image.jpg
        python test_yolo.py --source video.mp4 --conf 0.5
        python test_yolo.py --data data.yaml

    Ham nay tra ve object args, trong do moi tham so duoc truy cap bang
    args.ten_tham_so, vi du args.source hoac args.weights.
    """
    parser = ArgumentParser(description="Test a YOLO model with Ultralytics.")

    # File weights la model YOLO da train, mac dinh dung best.pt trong folder hien tai.
    parser.add_argument("--weights", default="best.pt", help="Path to YOLO weights file.")

    # --source la nguon dau vao khi chay du doan: anh, video, folder, URL hoac camera index.
    parser.add_argument(
        "--source",
        default=None,
        help="Image/video/folder path, URL, or camera index such as 0.",
    )

    # --data dung cho validation. Neu truyen tham so nay, chuong trinh khong predict nua.
    parser.add_argument(
        "--data",
        default=None,
        help="Optional data.yaml path. If set, run validation metrics instead of prediction.",
    )

    # conf cang cao thi ket qua cang chat, nhung co the bo sot doi tuong yeu.
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")

    # iou dieu khien viec loai bo cac khung bi trung nhau qua nhieu.
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold.")

    # imgsz la kich thuoc anh dua vao model. Lon hon co the chinh xac hon nhung cham hon.
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")

    # device = cpu de chay CPU, device = 0 de chay GPU dau tien neu may co CUDA.
    parser.add_argument("--device", default=None, help="Device, for example cpu, 0, or 0,1.")

    # project va name quyet dinh thu muc luu output, vi du runs/detect/test.
    parser.add_argument("--project", default="runs/detect", help="Output folder.")
    parser.add_argument("--name", default="test", help="Output run name.")

    # --show mo cua so hien thi ket qua; --no-save khong ghi file output.
    parser.add_argument("--show", action="store_true", help="Show prediction window.")
    parser.add_argument("--no-save", action="store_true", help="Do not save prediction images/videos.")
    return parser.parse_args()


def normalize_source(source):
    """
    Chuyen source dang chuoi so thanh so nguyen.

    Ly do:
    - Khi nguoi dung nhap --source 0, argparse doc thanh chuoi "0".
    - OpenCV/Ultralytics can camera index la so nguyen 0, 1, 2...
    - Neu source khong phai so, giu nguyen de dung cho duong dan anh/video/folder/URL.
    """
    if source is not None and source.isdigit():
        return int(source)
    return source


def print_predictions(results):
    """
    In tom tat ket qua du doan ra terminal.

    results la danh sach ket qua Ultralytics tra ve. Moi result tuong ung voi
    mot anh/frame/file dau vao. Trong result.boxes.cls co id lop cua cac doi
    tuong duoc phat hien. Counter duoc dung de dem moi lop xuat hien bao nhieu lan.
    """
    for index, result in enumerate(results, start=1):
        # Neu khong co box nao, class_ids se la danh sach rong.
        class_ids = result.boxes.cls.tolist() if result.boxes is not None else []

        # result.names anh xa class id sang ten lop, vi du 0 -> "person".
        counts = Counter(result.names[int(class_id)] for class_id in class_ids)
        summary = ", ".join(f"{label}: {count}" for label, count in counts.items())
        print(f"[{index}] {result.path}: {summary or 'no detections'}")


def main():
    """
    Ham chinh dieu phoi toan bo chuong trinh.

    Tat ca cac buoc lon duoc dat trong main() de khi import file nay tu file khac
    thi chuong trinh khong tu dong chay, chi chay khi goi main().
    """
    args = parse_args()

    # Path giup xu ly duong dan file theo cach ro rang hon chuoi thong thuong.
    weights = Path(args.weights)

    if not weights.exists():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    try:
        # Import YOLO trong main de neu thieu thu vien thi hien thong bao de cai dat.
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install it with: pip install ultralytics opencv-python"
        ) from exc

    # Nap model tu file .pt. Sau dong nay model san sang predict hoac validate.
    model = YOLO(str(weights))

    if args.data:
        # Che do validation: danh gia model bang data.yaml va in metric ra terminal.
        metrics = model.val(
            data=args.data,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            project=args.project,
            name=args.name,
        )
        print(metrics)
        return

    if args.source is None:
        raise SystemExit("Please provide --source, for example: --source test.jpg")

    # Che do prediction: chay nhan dien tren source va luu ket qua neu khong co --no-save.
    results = model.predict(
        source=normalize_source(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=not args.no_save,
        show=args.show,
        project=args.project,
        name=args.name,
    )
    print_predictions(results)
    print(f"Done. Results saved under: {Path(args.project) / args.name}")


if __name__ == "__main__":
    # Chi chay main khi file duoc goi truc tiep: python test_yolo.py ...
    main()
