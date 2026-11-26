"""
tests/test_upload_and_api.py

Flask API integration tests.
All heavy AI inference is mocked so tests run without GPU or model files.
"""

import io
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

# We must patch before importing app so that model loading is bypassed
import sys

# Patch ultralytics before import
sys.modules.setdefault('ultralytics', MagicMock())

import app as flask_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create a test Flask client with isolated temp directories."""
    monkeypatch.setattr(flask_app.config, 'UPLOAD_FOLDER',  tmp_path / 'uploads')
    monkeypatch.setattr(flask_app.config, 'OUTPUT_FOLDER',  tmp_path / 'outputs')
    monkeypatch.setattr(flask_app.config, 'REPORTS_FOLDER', tmp_path / 'reports')
    for d in ['uploads', 'outputs', 'reports']:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    flask_app.app.config['TESTING'] = True
    flask_app.app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

    # Provide a mock vehicle detector so /api/status is happy
    flask_app._vehicle_detector = MagicMock()
    flask_app._vehicle_detector.is_loaded = True
    flask_app._plate_detector = MagicMock()
    flask_app._plate_detector.status = 'model_not_found'
    flask_app._plate_detector.is_available = False
    flask_app._plate_detector.status_message = 'No plate detector.'
    flask_app._ocr = MagicMock()
    flask_app._ocr.is_available = True

    # Clear job store
    flask_app.JOBS.clear()

    with flask_app.app.test_client() as c:
        yield c


def _tiny_mp4(path: Path) -> None:
    """Write a minimal 5-frame black MP4 to path using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()


# ---------------------------------------------------------------------------
# Status endpoint
# ---------------------------------------------------------------------------

def test_status_ok(client):
    r = client.get('/api/status')
    assert r.status_code == 200
    d = json.loads(r.data)
    assert 'vehicle_detector' in d
    assert d['ocr_available'] is True


def test_status_reports_unavailable_ocr(client):
    flask_app._ocr.is_available = False
    r = client.get('/api/status')
    assert r.status_code == 200
    assert json.loads(r.data)['ocr_available'] is False


def test_jobs_list_returns_safe_job_summaries(client, tmp_path):
    image_path = tmp_path / 'test.png'
    cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
    with image_path.open('rb') as image_file:
        upload = client.post(
            '/api/upload',
            data={'file': (image_file, 'test.png')},
            content_type='multipart/form-data',
        )
    job_id = json.loads(upload.data)['job_id']

    response = client.get('/api/jobs')

    assert response.status_code == 200
    job = json.loads(response.data)['jobs'][0]
    assert job['job_id'] == job_id
    assert job['status'] == 'uploaded'
    assert job['media_type'] == 'image'
    assert 'upload_path' not in job
    assert 'output_path' not in job


def test_jobs_list_includes_actual_completed_results(client):
    flask_app.JOBS['completed-job'] = {
        'job_id': 'completed-job',
        'filename': 'traffic.mp4',
        'status': 'done',
        'progress': 100,
        'message': 'Processing complete.',
        'created_at': 10,
        'media_type': 'video',
        'camera_type': 'fixed',
        'calibration': {'method': 'two_gate'},
        'output_path': None,
        'report_path': None,
        'results': {
            'total_vehicles': 1,
            'vehicles': [{'track_id': 3, 'class_name': 'motorcycle'}],
            'standalone_plates': [],
            'plate_status': 'Plate detector loaded',
            'ocr_status': 'OCR ready',
            'calib_status': 'Calibration valid',
        },
    }

    response = client.get('/api/jobs')

    assert response.status_code == 200
    job = json.loads(response.data)['jobs'][0]
    assert job['total_vehicles'] == 1
    assert job['vehicles'][0]['track_id'] == 3
    assert job['calib_status'] == 'Calibration valid'


def test_plate_crop_route_serves_saved_crop_without_exposing_arrays(client):
    flask_app.JOBS['crop-job'] = {
        'job_id': 'crop-job',
        'filename': 'traffic.jpg',
        'status': 'done',
        'progress': 100,
        'created_at': 10,
        'media_type': 'image',
        'results': {
            'total_vehicles': 0,
            'vehicles': [],
            'standalone_plates': [{
                'plate_text': 'MH05AWJ117',
                'plate_confidence': 0.84,
                'detection_confidence': 0.86,
                'plate_crop_index': 0,
            }],
        },
        'plate_crops': [np.ones((20, 60, 3), dtype=np.uint8)],
        'output_path': None,
        'report_path': None,
    }

    status = client.get('/api/jobs/crop-job')
    assert status.status_code == 200
    assert 'plate_crops' not in json.loads(status.data)

    history = client.get('/api/jobs')
    crop_url = json.loads(history.data)['jobs'][0]['standalone_plates'][0]['plate_crop_url']
    crop = client.get(crop_url)
    assert crop.status_code == 200
    assert crop.mimetype == 'image/jpeg'

    results = client.get('/api/jobs/crop-job/results')
    public_result = json.loads(results.data)['results']['standalone_plates'][0]
    assert public_result['plate_crop_url'] == crop_url
    assert 'plate_crops' not in json.loads(results.data)['results']


def test_completed_image_and_report_downloads_remain_available(client, tmp_path):
    output_path = tmp_path / 'annotated.jpg'
    report_path = tmp_path / 'report.csv'
    cv2.imwrite(str(output_path), np.zeros((24, 32, 3), dtype=np.uint8))
    report_path.write_text('job_id,plate_text\njob,ABC123\n', encoding='utf-8')
    flask_app.JOBS['download-job'] = {
        'job_id': 'download-job',
        'filename': 'traffic.jpg',
        'status': 'done',
        'created_at': 10,
        'media_type': 'image',
        'output_path': str(output_path),
        'report_path': str(report_path),
        'results': {
            'total_vehicles': 0,
            'vehicles': [],
            'standalone_plates': [],
        },
        'plate_crops': [],
    }

    results = client.get('/api/jobs/download-job/results')
    assert results.status_code == 200
    assert json.loads(results.data)['has_image'] is True
    assert json.loads(results.data)['has_report'] is True
    assert client.get('/api/jobs/download-job/download/image').status_code == 200
    assert client.get('/api/jobs/download-job/download/report').status_code == 200


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------

def test_upload_missing_file(client):
    r = client.post('/api/upload', data={})
    assert r.status_code == 400
    assert b'No video' in r.data


def test_upload_wrong_extension(client):
    data = {'video': (io.BytesIO(b'not a video'), 'file.txt')}
    r = client.post('/api/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 400
    assert b'Unsupported' in r.data


def test_upload_empty_filename(client):
    data = {'video': (io.BytesIO(b''), '')}
    r = client.post('/api/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 400


def test_upload_invalid_video_content(client, tmp_path):
    """A file with a video extension but garbage content should be rejected."""
    data = {'video': (io.BytesIO(b'\x00garbage\x00'), 'fake.mp4')}
    r = client.post('/api/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 400


def test_upload_valid_image(client, tmp_path):
    image_path = tmp_path / 'test.png'
    cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
    with open(image_path, 'rb') as f:
        r = client.post('/api/upload', data={'file': (f, 'test.png')},
                        content_type='multipart/form-data')
    assert r.status_code == 201
    d = json.loads(r.data)
    assert d['metadata']['width'] == 64
    assert d['metadata']['height'] == 64

    job_id = d['job_id']
    frame = client.get(f'/api/jobs/{job_id}/frame')
    assert frame.status_code == 200
    assert frame.mimetype == 'image/jpeg'


def test_upload_valid_video(client, tmp_path):
    """A real (tiny) MP4 file should be accepted."""
    mp4 = tmp_path / 'test.mp4'
    _tiny_mp4(mp4)
    with open(mp4, 'rb') as f:
        data = {'video': (f, 'test.mp4')}
        r = client.post('/api/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 201
    d = json.loads(r.data)
    assert 'job_id' in d
    assert d['filename'] == 'test.mp4'
    assert 'metadata' in d
    assert d['metadata']['fps'] > 0


# ---------------------------------------------------------------------------
# Job status
# ---------------------------------------------------------------------------

def test_job_not_found(client):
    r = client.get('/api/jobs/nonexistent-id')
    assert r.status_code == 404


def test_job_status_after_upload(client, tmp_path):
    mp4 = tmp_path / 'test.mp4'
    _tiny_mp4(mp4)
    with open(mp4, 'rb') as f:
        r = client.post('/api/upload', data={'video': (f, 'test.mp4')},
                        content_type='multipart/form-data')
    job_id = json.loads(r.data)['job_id']

    r2 = client.get(f'/api/jobs/{job_id}')
    assert r2.status_code == 200
    d = json.loads(r2.data)
    assert d['status'] == 'uploaded'
    assert d['job_id'] == job_id


# ---------------------------------------------------------------------------
# Calibration validation
# ---------------------------------------------------------------------------

def _upload_and_get_id(client, tmp_path):
    mp4 = tmp_path / 'test.mp4'
    _tiny_mp4(mp4)
    with open(mp4, 'rb') as f:
        r = client.post('/api/upload', data={'video': (f, 'test.mp4')},
                        content_type='multipart/form-data')
    return json.loads(r.data)['job_id']


def test_calibrate_homography_too_few_points(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    payload = {
        'method': 'homography',
        'image_points': [[0, 0], [10, 0]],  # only 2
        'real_width_m': 5.0,
        'real_length_m': 10.0,
    }
    r = client.post(f'/api/jobs/{job_id}/calibrate',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 400


def test_calibrate_homography_zero_dimensions(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    payload = {
        'method': 'homography',
        'image_points': [[0,0],[100,0],[100,100],[0,100]],
        'real_width_m': 0.0,
        'real_length_m': 10.0,
    }
    r = client.post(f'/api/jobs/{job_id}/calibrate',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 400


def test_calibrate_homography_valid(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    payload = {
        'method': 'homography',
        'image_points': [[0,0],[100,0],[100,100],[0,100]],
        'real_width_m': 7.0,
        'real_length_m': 14.0,
    }
    r = client.post(f'/api/jobs/{job_id}/calibrate',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 200
    d = json.loads(r.data)
    assert d['ok'] is True


def test_calibrate_two_gate_valid(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    payload = {'method': 'two_gate', 'gate_a_y': 100, 'gate_b_y': 300, 'separation_m': 10.0}
    r = client.post(f'/api/jobs/{job_id}/calibrate',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 200


def test_calibrate_two_gate_invalid_sep(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    payload = {'method': 'two_gate', 'gate_a_y': 100, 'gate_b_y': 300, 'separation_m': 0}
    r = client.post(f'/api/jobs/{job_id}/calibrate',
                    data=json.dumps(payload),
                    content_type='application/json')
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Process endpoint
# ---------------------------------------------------------------------------

def test_process_nonexistent_job(client):
    r = client.post('/api/jobs/bad-id/process',
                    data=json.dumps({}),
                    content_type='application/json')
    assert r.status_code == 404


def test_results_not_done(client, tmp_path):
    job_id = _upload_and_get_id(client, tmp_path)
    r = client.get(f'/api/jobs/{job_id}/results')
    assert r.status_code == 400  # job is not done yet


# ---------------------------------------------------------------------------
# CSV generation
# ---------------------------------------------------------------------------

def test_csv_generation_with_no_speed(tmp_path):
    """CSV should represent unavailable speed as 'N/A', not 0."""
    import app as fa
    import pandas as pd

    job = {
        'job_id': 'test-csv',
        'filename': 'dummy.mp4',
        'results': {
            'vehicles': [
                {
                    'track_id': 1,
                    'class_name': 'car',
                    'first_seen': 0.0,
                    'last_seen': 5.0,
                    'plate_text': None,
                    'plate_confidence': 0.0,
                    'speed_kmh': None,
                    'speed_method': 'none',
                    'calibration_valid': False,
                    'speed_available': False,
                }
            ]
        }
    }

    # Temporarily redirect reports folder
    import config
    orig = config.REPORTS_FOLDER
    config.REPORTS_FOLDER = tmp_path
    fa.config.REPORTS_FOLDER = tmp_path

    try:
        path = fa._generate_csv(job)
        df = pd.read_csv(path, keep_default_na=False)
        assert df.loc[0, 'speed_kmh'] == 'N/A'
        assert df.loc[0, 'plate_text'] == 'N/A'
        assert df.loc[0, 'speed_available'] == False
    finally:
        config.REPORTS_FOLDER = orig
        fa.config.REPORTS_FOLDER = orig


def test_csv_includes_plate_without_vehicle_detection(tmp_path):
    import app as fa
    import pandas as pd
    import config

    job = {
        'job_id': 'standalone-plate',
        'filename': 'motorcycle.jpg',
        'results': {
            'vehicles': [],
            'standalone_plates': [{
                'plate_text': 'MH05AWJ117',
                'plate_confidence': 0.84,
            }],
        },
    }

    orig = config.REPORTS_FOLDER
    config.REPORTS_FOLDER = tmp_path
    fa.config.REPORTS_FOLDER = tmp_path
    try:
        path = fa._generate_csv(job)
        df = pd.read_csv(path, keep_default_na=False)
        assert df.loc[0, 'plate_text'] == 'MH05AWJ117'
        assert df.loc[0, 'vehicle_class'] == 'Not detected'
        assert df.loc[0, 'track_id'] == 'N/A'
        assert df.loc[0, 'warnings'] == 'Plate read without an associated vehicle detection'
    finally:
        config.REPORTS_FOLDER = orig
        fa.config.REPORTS_FOLDER = orig


# ---------------------------------------------------------------------------
# Missing model weights
# ---------------------------------------------------------------------------

def test_plate_detector_missing_file():
    """PlateDetector should degrade gracefully when checkpoint is absent."""
    from detection.plate_detector import PlateDetector
    pd_det = PlateDetector(model_path='/nonexistent/path/plate_detector.pt')
    assert not pd_det.is_available
    assert pd_det.status == PlateDetector.STATUS_NOT_FOUND
    detections = pd_det.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert detections == []
