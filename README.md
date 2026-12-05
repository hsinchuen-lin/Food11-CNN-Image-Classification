# Food-11 Image Classification with CNNs

A deep learning course project investigating convolutional neural networks for 11-class food image classification using PyTorch. This project explores model architecture optimization, data augmentation, regularization, test-time augmentation, and semi-supervised learning.

All models were trained from scratch without pretrained weights.

## Highlights

- **73.48%** validation accuracy with modified ResNet18 and horizontal-flip TTA.
- **0.74775** Kaggle private leaderboard score.
- **4th place** on the course competition leaderboard at the time of submission.
- Improved validation accuracy from 51.59% to 73.48% through architecture and training modifications.

## Dataset

The project uses the course-provided Food-11 dataset, consisting of food images from 11 categories, including labeled and unlabeled training samples.

## Methodology

### 1. Baseline CNN and Optimization

- Custom convolutional neural network.
- Data augmentation: horizontal flipping, random rotation, and color jittering.
- Regularization through dropout and weight decay.
- Adaptive average pooling.
- Increased input resolution from 128 × 128 to 160 × 160.
- MixUp augmentation (α = 0.1).
- Cosine annealing learning rate scheduler.

### 2. Modified ResNet18

The standard ResNet18 architecture was modified to better preserve spatial information in food images:

- Replaced the initial 7 × 7, stride-2 convolution with a 3 × 3, stride-1 convolution.
- Removed the initial max-pooling layer.
- Configured the final classification layer for 11 food categories.
- Trained from scratch without pretrained weights.

### 3. Test-Time Augmentation

Predictions from original and horizontally flipped images were averaged to improve prediction robustness.

### 4. Semi-Supervised Learning

Dynamic pseudo-labeling was explored to leverage unlabeled training images:

- Confidence-based pseudo-label selection.
- Periodic pseudo-label updates using the best-performing model.
- Weighted cross-entropy loss for pseudo-labeled samples.
- MixUp applied to labeled training samples.

## Results

| Experiment | Validation Accuracy |
|---|---:|
| Baseline CNN | 51.59% |
| Optimized CNN with MixUp | 66.67% |
| Standard ResNet18 | 58.79% |
| Modified ResNet18 | 72.42% |
| Modified ResNet18 + Flip TTA | **73.48%** |
| Semi-supervised experiments | 72.58–73.48% |

In a paired TTA evaluation, horizontal-flip augmentation improved validation accuracy from 71.82% to 73.48%.

The modified ResNet18 architecture provided the most substantial improvement over standard ResNet18. Semi-supervised learning and model ensembling did not produce further clear improvements under the evaluated settings.

### Error Analysis

Class-level evaluation showed that Noodles/Pasta, Soup, and Vegetable/Fruit achieved recall above 90%, while Bread and Dessert remained challenging categories.

High-confidence incorrect predictions also suggested that pseudo-label quality and class imbalance may limit the effectiveness of semi-supervised learning.

## Getting Started

1. Clone or download this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Obtain the course-provided Food-11 dataset and place it in the following directory structure:

```text
food-11_2024/
├── training/
│   ├── labeled/
│   └── unlabeled/
├── validation/
└── testing/
```

4. Open `food11_classification.ipynb` and execute the cells in order.
5. Set `do_semi = False` to train the supervised model.
6. After supervised training, optionally set `do_semi = True` to explore semi-supervised learning using the trained checkpoint.

A CUDA-enabled GPU is recommended for training.

## Technologies

Python · PyTorch · Torchvision · NumPy · Scikit-learn · Matplotlib · Jupyter Notebook

## Acknowledgments

This project was developed as part of a deep learning course using course-provided starter code and Food-11 data. Model modifications, training experiments, and performance analyses were conducted as part of the course project.

The original dataset and trained model weights are not included in this repository.
