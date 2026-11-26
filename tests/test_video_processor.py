import cv2
import numpy as np

from detection.calibration import Calibration
from detection.plate_detector import PlateDetection
from detection.video_processor import VideoProcessor
from detection.vehicle_detector import Detection


def test_process_image_annotates_vehicle_without_speed(tmp_path):
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.jpg"
    cv2.imwrite(str(input_path), np.zeros((80, 120, 3), dtype=np.uint8))

    vehicle_detector = type("VehicleDetectorStub", (), {
        "detect": lambda self, frame: [Detection(10, 10, 70, 60, 0.9, 2, "car")]
    })()
    plate_detector = type("PlateDetectorStub", (), {
        "is_available": False,
        "status_message": "No plate model",
    })()
    ocr = type("OCRStub", (), {"status_message": "OCR unavailable"})()
    processor = VideoProcessor(
        vehicle_detector=vehicle_detector,
        plate_detector=plate_detector,
        ocr=ocr,
        calibration=Calibration(),
    )

    results = processor.process_image(input_path, output_path)

    assert output_path.is_file()
    assert results["total_vehicles"] == 1
    assert results["vehicles"][0]["class_name"] == "car"
    assert results["vehicles"][0]["speed_available"] is False


def test_process_image_reports_plate_without_vehicle_detection(tmp_path):
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.jpg"
    cv2.imwrite(str(input_path), np.zeros((80, 120, 3), dtype=np.uint8))

    vehicle_detector = type("VehicleDetectorStub", (), {
        "detect": lambda self, frame: [],
    })()
    plate_detector = type("PlateDetectorStub", (), {
        "is_available": True,
        "status_message": "Plate detector ready",
        "detect": lambda self, frame: [
            PlateDetection(20, 30, 70, 50, 0.86, np.ones((20, 50, 3), dtype=np.uint8))
        ],
    })()
    ocr = type("OCRStub", (), {
        "is_available": True,
        "status_message": "OCR ready",
        "read_plate": lambda self, crop: ("MH05AWJ117", 0.84),
    })()
    processor = VideoProcessor(
        vehicle_detector=vehicle_detector,
        plate_detector=plate_detector,
        ocr=ocr,
        calibration=Calibration(),
    )

    results = processor.process_image(input_path, output_path)

    assert output_path.is_file()
    assert results["total_vehicles"] == 0
    assert results["vehicles"] == []
    assert results["standalone_plates"] == [{
        "plate_text": "MH05AWJ117",
        "plate_confidence": 0.84,
        "detection_confidence": 0.86,
        "plate_crop_index": 0,
    }]
    assert processor.plate_crops[0].shape == (20, 50, 3)
