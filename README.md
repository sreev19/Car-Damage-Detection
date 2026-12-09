# 🚗 Car Damage Detection Using Deep Learning

## 📌 Project Overview

Car Damage Detection is a deep learning-based computer vision application designed to identify and classify vehicle damage from uploaded images.

![app](app_screenshot.jpg)

The application uses a ResNet50 convolutional neural network (CNN) with transfer learning to classify vehicle images into six categories based on the location and type of damage.

Built using PyTorch and Streamlit, the application provides an interactive interface where users can upload an image of a vehicle and receive a damage classification prediction.

The project demonstrates the practical application of deep learning, image preprocessing, transfer learning, model inference, and machine learning application development in the automotive and insurance domains.

## 🎯 Problem Statement

Vehicle damage assessment is an important process in automobile insurance, vehicle inspection, and repair services.

Traditional damage assessment often requires manual inspection, which can be time-consuming and dependent on human judgment.

This project explores how computer vision and deep learning can assist in vehicle damage assessment by automatically classifying vehicle images into predefined damage categories.

## 🎯 Project Objectives

- Classify vehicle damage using deep learning.
- Utilize a pretrained ResNet50 architecture through transfer learning.
- Identify front and rear vehicle damage categories.
- Implement image preprocessing for CNN-based predictions.
- Integrate a trained PyTorch model into a web application.
- Provide a simple and interactive image upload interface.
- Demonstrate the complete image classification inference workflow.

## 🚀 Key Features

- Interactive Streamlit web application.
- Drag-and-drop image upload functionality.
- Supports JPG and PNG image formats.
- Six vehicle damage classification categories.
- ResNet50-based convolutional neural network.
- Transfer learning with selective layer fine-tuning.
- Automatic image resizing and normalization.
- Pretrained model loading using PyTorch.
- On-demand image classification.
- Uploaded image preview.
- Automatic display of predicted damage category.
- Model reuse across subsequent predictions.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | Pretrained models and image transformations |
| ResNet50 | CNN architecture for image classification |
| Pillow | Image loading and processing |
| Streamlit | Interactive web application |
| CUDA | Optional GPU acceleration support through PyTorch |

## 📊 Dataset and Model Information

According to the original project documentation, the model was trained using approximately 1,700 vehicle images distributed across six target classes.

| Parameter | Details |
|---|---|
| Dataset size | Approximately 1,700 images |
| Number of classes | 6 |
| Model architecture | ResNet50 |
| Learning approach | Transfer learning |
| Problem type | Multiclass image classification |
| Input image dimensions | 224 × 224 pixels |
| Input channels | RGB – 3 channels |
| Dropout rate | 0.2 |
| Reported validation accuracy | Approximately 80% |
| Model format | PyTorch state dictionary (.pth) |

The original training dataset and training notebook are not included in this repository.

## 🏷️ Vehicle Damage Categories

The model classifies uploaded vehicle images into one of the following six categories:

| Class Index | Category | Description |
|---|---|---|
| 0 | Front Breakage | Breakage affecting the front portion of the vehicle |
| 1 | Front Crushed | Crushing or deformation affecting the front portion |
| 2 | Front Normal | Front view without damage represented by the trained damage categories |
| 3 | Rear Breakage | Breakage affecting the rear portion of the vehicle |
| 4 | Rear Crushed | Crushing or deformation affecting the rear portion |
| 5 | Rear Normal | Rear view without damage represented by the trained damage categories |

The model is intended for three-quarter front and three-quarter rear vehicle images.

## 📂 Project Structure

```text
Car-Damage-Detection-Deep-Learning/
│
├── model/
│   └── saved_model.pth
│
├── app.py
├── model_helper.py
├── app_screenshot.jpg
├── requirements.txt
└── README.md
```

### File Description

| File | Description |
|---|---|
| app.py | Streamlit application and image upload interface |
| model_helper.py | Model architecture, image preprocessing, and prediction logic |
| saved_model.pth | Trained PyTorch model weights |
| app_screenshot.jpg | Screenshot of the application interface |
| requirements.txt | Required Python dependencies |
| README.md | Project documentation and setup instructions |

## 🏗️ System Architecture

```text
         User Uploads Image
                 │
                 ▼
        Streamlit Interface
                 │
                 ▼
          Image Processing
          ├── RGB Conversion
          ├── Resize to 224 × 224
          ├── Tensor Conversion
          └── Normalization
                 │
                 ▼
        ResNet50 CNN Model
                 │
                 ▼
       Fully Connected Layer
          ├── Dropout
          └── Linear Layer
                 │
                 ▼
        Six-Class Prediction
                 │
                 ▼
       Predicted Damage Class
                 │
                 ▼
        Streamlit Interface
```

## 🧠 Deep Learning Model Architecture

### ResNet50

ResNet50, or Residual Network with 50 layers, is a deep convolutional neural network architecture commonly used for image classification and computer vision applications.

ResNet introduces residual connections that allow information to pass across network layers, helping address the vanishing gradient problem during deep neural network training.

The project uses a ResNet50 model initialized with pretrained weights.

### Transfer Learning

Transfer learning involves adapting a model that has already learned useful features from a large image dataset to solve a new classification problem.

Instead of training an entire neural network from scratch, the project adapts ResNet50 to recognize vehicle damage categories.

The architecture implements the following approach:

1. Load pretrained ResNet50 weights.
2. Freeze the existing model parameters.
3. Unfreeze the final residual block, `layer4`.
4. Replace the original fully connected classification layer.
5. Configure the output layer for six vehicle damage classes.

This allows the model to retain previously learned visual features while adapting higher-level features to vehicle damage classification.

### Custom Classification Head

The original ResNet50 classification head is replaced with:

```python
self.model.fc = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(self.model.fc.in_features, num_classes)
)
```

The classification head contains:

- A dropout layer with a probability of 0.2.
- A fully connected linear layer.
- Six output neurons corresponding to the six target classes.

Dropout is used during training as a regularization technique to help reduce overfitting.

## 🔍 Image Preprocessing Workflow

Before an uploaded image is passed to the neural network, it undergoes several preprocessing operations.

### 1. Image Loading

The uploaded image is opened using the Pillow library.

```python
image = Image.open(image_path).convert("RGB")
```

RGB conversion ensures that the image contains three color channels.

### 2. Image Resizing

The image is resized to the expected input dimensions of ResNet50.

```python
transforms.Resize((224, 224))
```

All uploaded images are converted to a consistent size of 224 × 224 pixels.

### 3. Tensor Conversion

The image is converted into a PyTorch tensor.

```python
transforms.ToTensor()
```

This converts image pixel values into a numerical representation suitable for neural network processing.

### 4. Image Normalization

The image tensor is normalized using the standard ImageNet channel-wise mean and standard deviation values.

```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
```

Normalization helps maintain consistency with the preprocessing used by the pretrained ResNet50 architecture.

### 5. Batch Dimension

An additional dimension is added to represent a batch containing one image.

```python
image_tensor = transform(image).unsqueeze(0)
```

The resulting tensor has the following dimensions:

```text
[1, 3, 224, 224]

1   = Batch size
3   = RGB channels
224 = Image height
224 = Image width
```

## 🤖 Model Inference

The trained model weights are loaded from:

```text
model/saved_model.pth
```

The application performs the following operations:

1. Initialize the ResNet50-based model architecture.
2. Load the saved model state dictionary.
3. Switch the model to evaluation mode.
4. Disable gradient computation.
5. Pass the processed image through the model.
6. Identify the output class with the highest score.
7. Map the predicted class index to its corresponding damage category.
8. Display the prediction in the Streamlit interface.

### Evaluation Mode

```python
trained_model.eval()
```

Evaluation mode ensures that layers such as dropout and batch normalization behave appropriately during inference.

### Gradient-Free Prediction

```python
with torch.no_grad():
    output = trained_model(image_tensor)
    _, predicted_class = torch.max(output, 1)
```

Disabling gradient computation reduces unnecessary memory usage during prediction.

The model is loaded only when required and reused for subsequent predictions within the running Python process.

## 📈 Model Performance

| Metric | Reported Result |
|---|---|
| Validation accuracy | Approximately 80% |
| Training dataset size | Approximately 1,700 images |
| Number of target classes | 6 |

The validation accuracy is reported in the original project documentation.

Detailed training logs, confusion matrices, precision, recall, F1-scores, and independent test-set results are not available in the current repository.

## 🖥️ Application Interface

The Streamlit application provides a simple interface for uploading vehicle images and displaying classification results.

![Vehicle Damage Detection Application](app_screenshot.jpg)

### How the Application Works

1. Open the Streamlit application.
2. Upload a JPG or PNG image of a vehicle.
3. Preview the uploaded image.
4. Allow the model to preprocess and classify the image.
5. View the predicted damage category.

The prediction is generated automatically after an image is uploaded.

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 recommended
- Git
- pip
- Internet connection for initial dependency and pretrained weight downloads
- NVIDIA GPU and compatible drivers (optional)

A GPU is not mandatory for running the inference application when PyTorch and model loading are configured for CPU execution.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Car-Damage-Detection-Deep-Learning.git
```

Replace `YOUR_USERNAME` with your GitHub username.

Navigate to the project directory:

```bash
cd Car-Damage-Detection-Deep-Learning
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows — Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows — PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux or macOS:**

```bash
source venv/bin/activate
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install Dependencies

The original requirements.txt contains:

```text
streamlit==1.40.2
Pillow==9.5.0
torch==2.5.1+cu118
torchvision==0.20.1+cu118
```

The original PyTorch dependencies are configured for CUDA 11.8.

Choose the installation method appropriate for your system.

#### Option A: CPU Installation — Windows or Linux

Recommended for users without an NVIDIA GPU.

```bash
pip install streamlit==1.40.2 Pillow==9.5.0
```

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

#### Option B: NVIDIA GPU Installation — CUDA 11.8

```bash
pip install streamlit==1.40.2 Pillow==9.5.0
```

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

The existing inference code runs on the CPU unless explicit GPU device handling is implemented.

### Step 5: Verify the Trained Model

Ensure that the following file is present:

```text
model/saved_model.pth
```

The trained model file is approximately 94 MB.

The application cannot generate predictions without this file.

### Step 6: Configure Cross-Platform Model Loading

The original implementation uses a Windows-style model path.

For improved compatibility across operating systems and CPU environments, update the model loading statement in `model_helper.py`.

Add the following import:

```python
from pathlib import Path
```

Replace the existing model loading statement with:

```python
model_path = (
    Path(__file__).resolve().parent
    / "model"
    / "saved_model.pth"
)

trained_model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)
```

Since the complete trained state dictionary is loaded during inference, the ResNet50 initialization can also be changed to:

```python
self.model = models.resnet50(weights=None)
```

This avoids downloading the original ImageNet weights unnecessarily during inference.

Only load model artifacts obtained from trusted sources.

### Step 7: Run the Streamlit Application

Execute the following command from the project root directory:

```bash
streamlit run app.py
```

Alternatively:

```bash
python -m streamlit run app.py
```

### Step 8: Access the Application

The application should automatically open in your default browser.

If it does not, navigate to:

```text
http://localhost:8501
```

Upload a three-quarter front or rear image of a vehicle to generate a damage classification.

To stop the application, press `Ctrl + C` in the terminal.

## 🔧 Troubleshooting

### PyTorch Installation Error

If pip cannot locate the CUDA-specific PyTorch version, use the appropriate PyTorch package index provided in the installation instructions.

### FileNotFoundError

Verify that the trained model is available in the model directory.

Use the cross-platform model loading configuration described above.

### CUDA Deserialization Error

If the model was saved on a GPU-enabled machine but is being loaded on a CPU-only system, configure:

```python
map_location="cpu"
```

### Pretrained Weight Download Error

Initialize ResNet50 using `weights=None` when loading the complete saved model state dictionary.

### ModuleNotFoundError

Ensure that the virtual environment is activated and the required dependencies are installed.

### Port Already in Use

Run Streamlit on another port:

```bash
streamlit run app.py --server.port 8502
```

## 🏭 Potential Business Applications

### Automobile Insurance

Assist insurance claim assessment by providing preliminary vehicle damage classifications.

### Vehicle Inspection

Support initial vehicle condition assessments during inspections.

### Automobile Repair Services

Assist repair centers in categorizing visible vehicle damage.

### Used Car Marketplaces

Support preliminary vehicle condition screening using uploaded photographs.

### Fleet Management

Assist fleet operators in documenting and categorizing vehicle damage.

These represent potential applications rather than production-validated capabilities.

## 💡 Technical Concepts Demonstrated

- Deep Learning
- Computer Vision
- Convolutional Neural Networks
- Multiclass Image Classification
- ResNet50 Architecture
- Transfer Learning
- Selective Layer Fine-Tuning
- Image Preprocessing
- Image Normalization
- Tensor Operations
- Dropout Regularization
- PyTorch Model Serialization
- Model Inference
- Streamlit Application Development
- Modular Python Programming
- Deep Learning Model Integration

## 📈 Project Outcome

The project demonstrates how a trained deep learning model can be integrated into an interactive web application for vehicle damage classification.

It combines image preprocessing, convolutional neural networks, transfer learning, and model inference to classify vehicle images into six predefined damage categories.

The application allows users to interact with the trained model without requiring knowledge of deep learning or Python programming.

## ⚠️ Current Limitations

- The model supports only six predefined damage categories.
- The model is intended for three-quarter front and rear vehicle images.
- The application performs image classification rather than object detection or damage segmentation.
- It cannot identify the exact location of damage using bounding boxes.
- It does not estimate repair costs.
- It does not provide prediction confidence scores.
- Images containing multiple damage types receive only one predicted category.
- Non-vehicle images may also receive a vehicle damage classification.
- The original training dataset and training notebook are not included.
- The reported validation accuracy has not been independently reproduced.
- The application uses a shared temporary image file, which may cause issues with concurrent users.
- The application is designed for educational and demonstration purposes.

## 🔮 Future Enhancements

- Include the complete model training notebook.
- Expand the vehicle damage dataset.
- Implement data augmentation.
- Compare ResNet50 with EfficientNet and Vision Transformers.
- Add prediction confidence scores.
- Implement Grad-CAM for model explainability.
- Introduce YOLO-based damage localization.
- Implement damage segmentation using Mask R-CNN.
- Support multiple damage categories per image.
- Detect invalid or non-vehicle images.
- Introduce repair cost estimation.
- Implement GPU-based inference.
- Develop REST APIs using FastAPI.
- Add automated testing.
- Containerize the application using Docker.
- Deploy the application to a cloud platform.


## Disclaimer

This project is intended for educational and computer vision demonstration purposes only.

The predictions should not be treated as professional vehicle inspections, certified damage assessments, or official insurance claim decisions.

---

**Project Domain:** Automotive and Insurance

**Project Type:** Deep Learning – Multiclass Image Classification

**Model Architecture:** ResNet50

**Learning Approach:** Transfer Learning

**Deep Learning Framework:** PyTorch

**Application Framework:** Streamlit

**Programming Language:** Python
