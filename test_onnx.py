"""Evaluate an exported LPRNet ONNX model on the RodoSol test split."""

import argparse
import os

import numpy as np
import onnxruntime as ort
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


def evaluate(args):
    model_path = os.path.expanduser(args.onnx_model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError('ONNX model not found: {}'.format(model_path))

    dataset = RodoSolALPRDataset(
        args.dataset_root, args.test_split, args.img_size, args.lpr_max_len)
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn)

    session = ort.InferenceSession(model_path, providers=select_providers(args.provider))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print('ONNX Runtime providers: {}'.format(', '.join(session.get_providers())))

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
