# Model Card

## Model

Default model: MobileNetV3-Small image classifier.

Supported alternatives:

- SmallCNN
- ResNet18

## Intended Use

The model is intended for educational and portfolio use in driver fatigue detection research. It classifies image crops such as eye state or mouth state and is combined with temporal rules for realtime fatigue estimation.

## Inputs

- RGB image
- Default size: `224 x 224`
- Expected classes for eye-state config: `closed`, `open`

## Outputs

- Class logits
- Predicted state label

## Training Data

Recommended datasets:

- MRL Eye Dataset
- CEW Closed Eyes in the Wild
- YawDD
- Self-collected webcam samples

Raw face images and videos should not be committed to a public repository.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix
- Realtime FPS for deployment

## Limitations

- Webcam lighting and face angle can affect landmark quality.
- Glasses, masks, hair occlusion and extreme head poses can reduce stability.
- Single-frame predictions are not enough for reliable fatigue detection; temporal aggregation is required.
- The system is a research prototype and should not be used as a safety-critical production component without larger-scale validation.

