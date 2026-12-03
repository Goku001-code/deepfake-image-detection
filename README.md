# Deepfake Face Detection with a Vision Transformer

This project uses a pre-trained Hugging Face Vision Transformer (ViT) to classify face images as **Real** or **Fake**. It explores the dataset, evaluates the original model, and investigates whether fine-tuning its final classifier improves detection.

The project was developed in Python using Google Colab.

## Project objectives

- Apply a pre-trained image classifier to real and fake face images.
- Explore and preprocess a labeled dataset.
- Evaluate predictions using accuracy, precision, recall, F1-score, and ROC-AUC.
- Fine-tune the classifier and compare it with the original model.
- Demonstrate predictions on uploaded images.

## Model and dataset

| Item | Description |
|---|---|
| Model | `shivani1511/deepfake-image-detector-new-latest-v2` |
| Architecture | Vision Transformer with a final linear classifier |
| Dataset | `JamieWithofs/Deepfake-and-real-images-validation` |
| Total images | 2,041 |
| Real images | 1,081 |
| Fake images | 960 |
| Original image format | 600 × 600 JPEG |
| Model input size | 224 × 224 pixels |

The notebook pins the model and dataset revisions to make the experiment easier to reproduce.

- [Model on Hugging Face](https://huggingface.co/shivani1511/deepfake-image-detector-new-latest-v2)
- [Dataset on Hugging Face](https://huggingface.co/datasets/JamieWithofs/Deepfake-and-real-images-validation)

## How the project works

1. Download and inspect the dataset.
2. Check for unreadable images, exact duplicates, and conflicting labels.
3. Explore class balance, image examples, brightness, color, file size, and sharpness.
4. Resize and normalize images using the model's image processor.
5. Load the published backbone and restore its classifier weights.
6. Identify the model's output label order using 100 reserved images.
7. Evaluate the original model.
8. Fine-tune the classifier and compare both versions on the same test images.
9. Demonstrate predictions and export the results.

## Label mapping

The dataset and model use different numerical class orders.

| Class | Dataset label | Model output index |
|---|---:|---:|
| Real | 1 | 0 |
| Fake | 0 | 1 |

The code translates these numbers into class names before comparing predictions with the correct answers.

The model's output order was identified using 100 reserved images, with 50 images from each class. These images were excluded from the fine-tuning and final test groups.

## Fine-tuning method

We used **linear probing**, also called classifier-head fine-tuning with a frozen backbone.

The ViT backbone converts each image into 768 feature values. These features are extracted once and reused during training. Only the final classifier's weights are updated.

| Setting | Value |
|---|---:|
| Training images | 1,358 |
| Validation images | 291 |
| Test images | 292 |
| Epochs | 3 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Loss function | Cross-entropy |
| Random seed | 42 |

The trained epoch with the lowest validation loss was selected. In this run, epoch 3 was selected.

## Results

The original model correctly classified 1,870 of 1,941 evaluation images, achieving **96.3% accuracy**. It incorrectly flagged 37 real images as fake and missed 34 fake images.

For the fine-tuning experiment, that evaluation pool was divided into training, validation, and test groups. The following comparison uses the same **292 test images** for both models.

| Metric | Original model | Fine-tuned model |
|---|---:|---:|
| Correct predictions | 281 | 282 |
| Accuracy | 96.23% | 96.58% |
| Fake precision | 97.01% | 97.04% |
| Fake recall | 94.89% | 95.62% |
| Fake F1-score | 95.94% | 96.32% |
| Real images incorrectly flagged as fake | 4 | 4 |
| Fake images incorrectly classified as real | 7 | 6 |

Fine-tuning corrected one additional fake image. False alarms stayed at four. The exact McNemar test returned a p-value of 1.000, so this experiment provides insufficient evidence of a general improvement.

## Run the notebook

1. Download the project's `.ipynb` notebook.
2. Open it in Google Colab.
3. Select **Runtime → Change runtime type → T4 GPU**, if available.
4. Run the notebook cells in order.

The notebook also supports CPU execution, although image processing takes longer. The model and dataset are downloaded automatically.

The main Python libraries are PyTorch, Transformers, Hugging Face Hub, pandas, NumPy, Pillow, Matplotlib, scikit-learn, safetensors, and SciPy.

## Try your own image

After running the model setup and fine-tuning sections, use the image-upload cell or call:

    classify_file("/content/your_image.jpg")

The demo displays the original and fine-tuned predictions with their scores for **Fake**.

For example, `Real | P(fake) = 20%` means the model assigned 20% to Fake and 80% to Real, then selected Real.

The optional custom-image training cells at the end are an additional experiment. The reported results above come from the three-epoch training run before those extra updates.

## Limitations

- The experiment uses one dataset and one random split.
- Dataset provenance and overlap with the original model's training data are unknown.
- Duplicate checks cover identical files. Similar photos and repeated identities may remain.
- Performance on other generators, edited photos, or compressed social-media images may differ.
- High-confidence predictions can still be wrong.
- Checking a photo immediately after training on it does not measure performance on new images.

Predictions should be interpreted alongside the image's source and other evidence.

## Acknowledgments

This project uses a model published by `shivani1511`, a dataset published by `JamieWithofs`, and tools from the Hugging Face and PyTorch ecosystems.
