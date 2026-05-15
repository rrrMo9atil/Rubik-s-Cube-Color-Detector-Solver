# Rubik-s-Cube-Color-Detector-Solver
This project implements an automated, basic, end-to-end solving system for the 3x3x3 Rubik's Cube. It leverages OpenCV for real-time state detection and the Kociemba algorithm to compute the most efficient solving sequence.  
The Computer Vision Pipeline
The core of the software is a robust image processing pipeline designed to translate visual data into a digital cube model  Preprocessing: Implements Gaussian blurring and Canny edge detection to isolate the cube's structure from the background.  Spatial Mapping: Uses contour detection to identify the 3x3x3 on each face, defining specific Regions of Interest (ROI) for data extraction.  
Color Segmentation: Converts raw BGR frames into the HSV (Hue, Saturation, Value) color space. This ensures high accuracy and resilience against shadows or varying ambient lighting conditions. 
Data Transcription: Maps detected colors to a specific string format required for algorithmic processing.  Hardware & Logic IntegrationSolver: The processed face data is fed into the Kociemba algorithm library to generate the optimal solution path.  


#libraries needed:kociemba,opencv-python,numpy
