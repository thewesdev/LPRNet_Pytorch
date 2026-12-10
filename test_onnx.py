"""Evaluate an exported LPRNet ONNX model on the RodoSol test split."""

import argparse
import os

import numpy as np
import onnxruntime as ort
import cv2
from torch.utils.data import DataLoader

from data.load_data import CHARS, DEFAULT_DATASET_ROOT, RodoSolALPRDataset


def get_parser():
    parser = argparse.ArgumentParser(description='Evaluate an LPRNet ONNX model')
    parser.add_argument('--onnx_model', default='./weights/brazil/lprnet.onnx',
                        help='path to the exported ONNX model')
    parser.add_argument('--dataset_root', default=DEFAULT_DATASET_ROOT,
                        help='RodoSol root containing split.txt and images/')
    parser.add_argument('--test_split', default='testing',
                        choices=['testing', 'validation'],
                        help='official RodoSol split to evaluate')
    parser.add_argument('--img_size', default=[94, 24], nargs=2, type=int,
                        metavar=('WIDTH', 'HEIGHT'), help='rectified plate size')
    parser.add_argument('--lpr_max_len', default=7, type=int,
                        help='maximum plate label length')
    parser.add_argument('--batch_size', default=128, type=int,
                        help='inference batch size')
    parser.add_argument('--num_workers', default=4, type=int,
                        help='number of image loading workers')
    parser.add_argument('--provider', default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='ONNX Runtime execution provider')
    parser.add_argument('--image', default='',
                        help='optional single RodoSol image to recognize')
    parser.add_argument('--input_mode', default='annotation',
                        choices=['annotation', 'cropped', 'resized'],
                        help=('single-image input: rectify with annotation corners, '
                              'resize an already-cropped plate, or use a plate already '
                              'at img_size'))
    parser.add_argument('--annotation', default='',
                        help='annotation .txt for input_mode=annotation; defaults to image sidecar')
    parser.add_argument('--output_crop', default='',
                        help='where to save the rectified plate crop (single-image mode)')
    return parser.parse_args()


def collate_fn(batch):
    images, labels, _ = zip(*batch)
    return np.stack(images).astype(np.float32), labels


def greedy_decode(logits):
    blank = len(CHARS) - 1
    decoded = []
    previous = None
    for class_id in np.argmax(logits, axis=0):
        class_id = int(class_id)
        if class_id != blank and class_id != previous:
            decoded.append(class_id)
        previous = class_id

    return ''.join(CHARS[class_id] for class_id in decoded if class_id != blank)


def select_providers(provider):
    available = ort.get_available_providers()
    if provider == 'cpu':
        return ['CPUExecutionProvider']
    if provider == 'cuda':
        if 'CUDAExecutionProvider' not in available:
            raise RuntimeError(
                'CUDAExecutionProvider is unavailable. Install onnxruntime-gpu '
                'or use --provider cpu.')
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def recognize_image(args, session, input_name, output_name):
    image_path = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(image_path):
        raise FileNotFoundError('Image not found: {}'.format(image_path))
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError('Could not read image: {}'.format(image_path))

    width, height = args.img_size
    annotation_path = ''
    label = ''
    corners = None
    if args.input_mode == 'annotation':
        annotation_path = args.annotation or os.path.splitext(image_path)[0] + '.txt'
        annotation_path = os.path.abspath(os.path.expanduser(annotation_path))
        if not os.path.isfile(annotation_path):
            raise FileNotFoundError('Annotation not found: {}'.format(annotation_path))
        label, corners = RodoSolALPRDataset._read_annotation(annotation_path)
        source = np.asarray(corners, dtype=np.float32)
        target = np.asarray([
            [0, 0], [width - 1, 0],
            [width - 1, height - 1], [0, height - 1],
        ], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, target)
        crop = cv2.warpPerspective(
            image, transform, (width, height), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE)
    elif args.input_mode == 'cropped':
        crop = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
    else:
        actual_height, actual_width = image.shape[:2]
        if (actual_width, actual_height) != (width, height):
            raise ValueError(
                'The resized plate must be {}x{} pixels, but the image is {}x{}.'
                .format(width, height, actual_width, actual_height))
        crop = image

    crop_path = args.output_crop or os.path.splitext(image_path)[0] + '_plate_crop.png'
    crop_path = os.path.abspath(os.path.expanduser(crop_path))
    if not cv2.imwrite(crop_path, crop):
        raise OSError('Could not save rectified plate crop: {}'.format(crop_path))

    tensor = crop.astype(np.float32)
    tensor = (tensor - 127.5) * 0.0078125
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    logits = session.run([output_name], {input_name: tensor})[0][0]
    prediction = greedy_decode(logits)

    print('Image: {}'.format(image_path))
    print('Input mode: {}'.format(args.input_mode))
    if annotation_path:
        print('Annotation: {}'.format(annotation_path))
        print('Ground truth: {}'.format(label))
        print('Crop corners (top-left, top-right, bottom-right, bottom-left): {}'.format(corners))
    print('Model input image ({}x{}) saved to: {}'.format(width, height, crop_path))
    print('Prediction: {}'.format(prediction))


def evaluate(args):
    model_path = os.path.expanduser(args.onnx_model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError('ONNX model not found: {}'.format(model_path))

    session = ort.InferenceSession(model_path, providers=select_providers(args.provider))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print('ONNX Runtime providers: {}'.format(', '.join(session.get_providers())))

    if args.image:
        recognize_image(args, session, input_name, output_name)
        return
    if args.input_mode != 'annotation' or args.annotation or args.output_crop:
        raise ValueError('--input_mode, --annotation, and --output_crop require --image.')

    dataset = RodoSolALPRDataset(
        args.dataset_root, args.test_split, args.img_size, args.lpr_max_len)
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn)

    correct = 0
    total = 0
    for images, labels in data_loader:
        logits = session.run([output_name], {input_name: images})[0]
        for prediction_logits, target in zip(logits, labels):
            prediction = greedy_decode(prediction_logits)
            target_text = ''.join(CHARS[int(index)] for index in target)
            correct += prediction == target_text
            total += 1

    accuracy = 100.0 * correct / total if total else 0.0
    print('Split: {}'.format(args.test_split))
    print('Exact plate accuracy: {:.2f}% ({}/{})'.format(accuracy, correct, total))


if __name__ == '__main__':
    evaluate(get_parser())
