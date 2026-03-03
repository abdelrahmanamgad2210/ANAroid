# ANAroid: Android Malware Detection & Categorization

ANAroid is an automated security system designed to detect and categorize Android malware with high precision. By leveraging deep learning and automated feature extraction, it identifies and classifies suspicious APK files into four categories: Adware, Banking, Riskware, and Benign.

## Project Highlights (CV Version)
*   **Developed** a high-performance automated system to detect and categorize Android malware into four distinct classes with **98% accuracy**.
*   **Architected** a deep learning pipeline using **TensorFlow** and **Keras**, implementing a hybrid **CNN-GRU** model to analyze complex behavioral features.
*   **Integrated** an automated feature extraction engine utilizing **AndroPyTool** to process suspicious applications and generate actionable security reports.
*   **Built** a responsive web-based dashboard using **Flask** and **Tailwind CSS**, enabling real-time threat analysis and file uploads.

## Technical Summary
*   **Model Architecture:** Hybrid CNN-GRU for sequence-based behavioral analysis.
*   **Backend:** Flask (Python) for RESTful API and asynchronous task management.
*   **ML Stack:** TensorFlow 2.x, Keras, TensorFlow Hub.
*   **Feature Extraction:** Static and dynamic analysis via AndroPyTool.
*   **Frontend:** Tailwind CSS, Flowbite, Axios.
*   **Performance:** Achieved a **0.98 F1-score** on multi-class malware datasets.

## Summary Versions

### Short Version (1–2 Lines)
A deep-learning-powered security platform that automates the detection and categorization of Android malware with 98% accuracy using hybrid CNN-GRU architectures.

### For Non-Technical Recruiters
Created a smart security tool that automatically identifies if an Android app is safe or a specific type of threat (like banking fraud or malicious ads), achieving a 98% success rate in protecting users from harmful software.
