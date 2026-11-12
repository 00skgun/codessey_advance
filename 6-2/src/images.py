"""ResNet18: scratch, frozen linear probe, full fine-tuning, regularized improvement."""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from .common import ARTIFACTS, DATA, event, save_json, setup
from .prepare_data import load_images

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
NAMES = ['scratch', 'linear_probe', 'finetune', 'finetune_regularized']


class Images(Dataset):
    def __init__(self, split, augment=False):
        manifest = pd.read_csv(DATA / 'image_manifest.csv')
        self.rows = manifest.loc[manifest.split == split].reset_index(drop=True)
        source = self.rows.source.iloc[0]
        pixels, _ = load_images(source)
        self.pixels = np.stack([pixels[r.source_index]
                               for r in self.rows.itertuples()])
        self.transform = WEIGHTS.transforms()
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(.8, 1.0), ratio=(.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.15),
                transforms.ToTensor(), transforms.Normalize(
                    mean=[.485, .456, .406], std=[.229, .224, .225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.pixels[index])), int(self.rows.label.iloc[index])


def build_model(name):
    model = resnet18(weights=None if name == 'scratch' else WEIGHTS)
    if name == 'finetune_regularized':
        model.fc = nn.Sequential(nn.Dropout(.3), nn.Linear(model.fc.in_features, 5))
    else:
        model.fc = nn.Linear(model.fc.in_features, 5)
    if name == 'linear_probe':
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    return model


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, correct, loss_sum, probs = 0, 0, 0., []
    for x, y in loader:
        logits = model(x)
        loss_sum += float(nn.functional.cross_entropy(logits, y, reduction='sum'))
        correct += int((logits.argmax(1) == y).sum())
        total += len(y)
        probs.append(logits.softmax(1).numpy())
    return {'loss': loss_sum / total, 'accuracy': correct / total}, np.concatenate(probs)


def prediction_frame(name, split, dataset, probabilities):
    frame = dataset.rows.copy()
    frame['model'] = name
    frame['prediction'] = probabilities.argmax(1)
    frame['confidence'] = probabilities.max(1)
    frame['correct'] = frame.label == frame.prediction
    for k in range(5):
        frame[f'prob_{k}'] = probabilities[:, k]
    return frame


def train(name):
    setup()
    start = time.perf_counter()
    improved = name == 'finetune_regularized'
    train_set = Images('Train', augment=improved)
    clean_train, validation = Images('Train'), Images('Validation')
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=0)
    clean_loader = DataLoader(clean_train, batch_size=32, shuffle=False)
    validation_loader = DataLoader(validation, batch_size=32, shuffle=False)
    model = build_model(name)
    # Both fine-tuning variants start from the SAME linear-probe checkpoint.
    if name.startswith('finetune'):
        initial = torch.load(ARTIFACTS / 'checkpoints' / 'linear_probe.pt', weights_only=True)
        if improved:
            initial['fc.1.weight'] = initial.pop('fc.weight')
            initial['fc.1.bias'] = initial.pop('fc.bias')
        model.load_state_dict(initial)
    probe = name == 'linear_probe'
    if probe:
        # eval() freezes BatchNorm buffers as well as weights. Cached features
        # make this mathematically the same frozen backbone, much faster on CPU.
        backbone = copy.deepcopy(model)
        backbone.fc = nn.Identity()
        backbone.eval()
        def features(loader):
            xs, ys = [], []
            with torch.no_grad():
                for x, y in loader:
                    xs.append(backbone(x)); ys.append(y)
            return TensorDataset(torch.cat(xs), torch.cat(ys))
        cached_train, cached_validation = features(clean_loader), features(validation_loader)
        train_loader = DataLoader(cached_train, batch_size=32, shuffle=True)
        clean_loader = DataLoader(cached_train, batch_size=128)
        validation_loader = DataLoader(cached_validation, batch_size=128)
        working = model.fc
    else:
        working = model
    epochs = 40 if probe else 12
    if probe or name == 'scratch':
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, working.parameters()),
                                     lr=.01 if probe else .001, weight_decay=.001 if probe else 0)
    else:
        backbone_params = [p for key, p in model.named_parameters() if not key.startswith('fc.')]
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': .00005 if improved else .0001},
            {'params': model.fc.parameters(), 'lr': .0005 if improved else .001}],
            weight_decay=.01 if improved else 0)
    history, best, best_epoch, stale, best_state = [], float('inf'), 0, 0, None
    event('image_training_started', model=name,
          trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    for epoch in range(1, epochs + 1):
        working.train()
        if improved:
            # All weights still train, but small-batch BatchNorm statistics stay fixed.
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        optimization_loss, seen = 0., 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(working(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(working.parameters(), 5.)
            optimizer.step()
            optimization_loss += float(loss.detach()) * len(y)
            seen += len(y)
        train_score, _ = evaluate(working, clean_loader)
        validation_score, _ = evaluate(working, validation_loader)
        row = {'epoch': epoch, 'optimization_loss': optimization_loss / seen,
               'Train_loss': train_score['loss'], 'Validation_loss': validation_score['loss'],
               'Train_accuracy': train_score['accuracy'],
               'Validation_accuracy': validation_score['accuracy']}
        history.append(row)
        pd.DataFrame(history).to_csv(ARTIFACTS / 'metrics' / f'{name}_history.csv', index=False)
        print(name, row, 'seconds', round(time.perf_counter() - start, 1), flush=True)
        if validation_score['loss'] < best - 1e-6:
            best, best_epoch, stale = validation_score['loss'], epoch, 0
            best_state = copy.deepcopy(working.state_dict())
        else:
            stale += 1
        if stale >= (8 if probe else 4):
            break
    working.load_state_dict(best_state)
    torch.save(model.state_dict(), ARTIFACTS / 'checkpoints' / f'{name}.pt')
    metrics = []
    for split, dataset, loader in [('Train', clean_train, clean_loader),
                                   ('Validation', validation, validation_loader)]:
        scores, probabilities = evaluate(working, loader)
        metrics.append({'model': name, 'split': split, **scores})
        prediction_frame(name, split, dataset, probabilities).to_csv(
            ARTIFACTS / 'predictions' / f'{name}_{split}.csv', index=False)
    pd.DataFrame(metrics).to_csv(ARTIFACTS / 'metrics' / f'{name}_metrics.csv', index=False)
    save_json(ARTIFACTS / 'metrics' / f'{name}_metadata.json', {
        'best_epoch': best_epoch, 'epochs_run': len(history), 'seconds': time.perf_counter() - start,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'selection': 'minimum Validation cross entropy', 'test_used_for_selection': False,
        'input_size': [3, 224, 224], 'normalization': 'fixed ImageNet mean/std',
        'train_augmentation': improved, 'batchnorm_statistics_frozen': probe or improved,
        'seed': 42, 'device': 'cpu', 'start_from': 'linear_probe' if name.startswith('finetune') else name})
    event('image_training_finished', model=name, best_epoch=best_epoch)


def evaluate_test():
    setup()
    dataset = Images('Test')
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    for name in NAMES:
        model = build_model(name)
        model.load_state_dict(torch.load(ARTIFACTS / 'checkpoints' / f'{name}.pt', weights_only=True))
        scores, probabilities = evaluate(model, loader)
        prediction_frame(name, 'Test', dataset, probabilities).to_csv(
            ARTIFACTS / 'predictions' / f'{name}_Test.csv', index=False)
        metrics_path = ARTIFACTS / 'metrics' / f'{name}_metrics.csv'
        previous = pd.read_csv(metrics_path).query("split != 'Test'")
        pd.concat([previous, pd.DataFrame([{'model': name, 'split': 'Test', **scores}])]).to_csv(
            metrics_path, index=False)
        event('image_test_evaluated_after_model_lock', model=name, **scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=NAMES + ['evaluate'], required=True)
    args = parser.parse_args()
    evaluate_test() if args.model == 'evaluate' else train(args.model)
