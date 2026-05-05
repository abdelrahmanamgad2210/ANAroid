# ANAroid: Android Malware Detection and Categorization

ANAroid is an advanced and efficient system designed to detect and categorize malware in Android APK files. By combining automated static and dynamic feature extraction with deep learning architectures, ANAroid provides high-accuracy classification into several malware categories.

## Key Features

- **Automated Feature Extraction**: Integrates AndroPyTool for comprehensive static and dynamic analysis of APK files.
- **Deep Learning Classification**: Utilizes a hybrid CNN-GRU model for robust malware detection.
- **Multi-Class Categorization**: Categorizes detected malware into specific types:
  - Adware
  - Banking
  - Riskware
  - Benign (No malware detected)
- **User-Friendly Web Interface**: Simple APK upload and analysis workflow.
- **Detailed Dashboard**: Visualization of pre-static, static, and dynamic analysis results.

## Technology Stack

### Backend
- **Framework**: Flask
- **Machine Learning**: TensorFlow, Keras, TensorFlow Hub
- **Data Processing**: Pandas, NumPy

### Frontend
- **Styling**: Tailwind CSS, Flowbite
- **API Communication**: Axios

### Feature Extraction
- **Tool**: AndroPyTool
- **Environment**: Docker (for running AndroPyTool containers)

## System Workflow

1.  **APK Upload**: Users upload APK files through the web interface.
2.  **Feature Extraction**: The system triggers `AndroPyTool-Autorun/extraction.sh`, which runs AndroPyTool within a Docker container to perform static and dynamic analysis.
3.  **Data Processing**: The extraction produces a JSON report of features. The backend reads this JSON, joins values into a text stream, and tokenizes it.
4.  **Categorization**: The tokenized features are fed into a pre-trained CNN-GRU model (`models/CNN_GRU.h5`) for classification.
5.  **Reporting**: The final classification result (Adware, Banking, Riskware, or Benign) is returned to the user, and detailed analysis can be viewed in the dashboard.

## API Documentation

-   `GET /`: Renders the main APK upload and prediction page.
-   `GET /dashboard`: Renders the analysis dashboard.
-   `POST /api/upload_file`: Handles APK file uploads.
-   `GET /api/run_extraction`: Starts the background extraction process using AndroPyTool.
-   `GET /api/check_status`: Returns the current status of the extraction process.
-   `GET /api/analysic_result`: Performs prediction and returns the malware categorization result.

## Installation and Setup

### Prerequisites
- Python 3.8+
- Docker (installed and running)
- pip (Python package installer)

### Steps
1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare AndroPyTool**:
    Ensure Docker is available. The system uses the `alexmyg/andropytool` image. You may need to pull it manually or the script will attempt to run it.

4.  **Create necessary directories**:
    Ensure `static/files` and `reports` directories exist.

## Usage

1.  **Start the Flask server**:
    ```bash
    python app.py
    ```
2.  **Access the web interface**:
    Open your browser and navigate to `http://localhost:5000`.
3.  **Perform an Analysis**:
    -   Click "Upload File" and select an APK.
    -   The system will automatically start the extraction and prediction process.
    -   Once finished, an alert will show the detected malware class.

## Project Structure

```text
.
├── AndroPyTool-Autorun/    # Scripts for automated AndroPyTool extraction
├── models/                 # Pre-trained deep learning models (CNN_GRU.h5)
├── reports/                # Generated analysis reports
├── static/                 # CSS, images, and uploaded APK files
├── templates/              # HTML templates for the web interface
├── train_model/            # Jupyter notebooks for model training
├── app.py                  # Main Flask application entry point
├── requirements.txt        # Python dependency list
├── package.json            # Frontend dependency configuration
└── read_csv.py             # Utility for reading CSV data
```
