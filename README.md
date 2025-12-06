# Hand Tracking & Virtual Object Interaction System

A real-time computer vision system that tracks hand movements and detects proximity to a virtual object, triggering SAFE/WARNING/DANGER states with visual feedback.

## 🎯 Project Overview

This project implements a hand tracking system using classical computer vision techniques (no ML/APIs) that:
- Detects hand and fingertips in real-time from webcam feed
- Tracks distance between fingertips and a virtual object
- Classifies interaction into SAFE/WARNING/DANGER states
- Displays clear visual warnings including flashing "DANGER DANGER" alerts
- Runs efficiently on CPU-only with ≥8 FPS performance

## ✨ Features

### Core Functionality
- ✅ **Real-time hand tracking** using HSV color segmentation
- ✅ **Fingertip detection** using convex hull and convexity defects
- ✅ **Virtual object** displayed as a central interactive box
- ✅ **Distance-based state machine**: SAFE (>150px), WARNING (60-150px), DANGER (<60px)
- ✅ **Visual feedback**: Color-changing virtual object and state indicators
- ✅ **"DANGER DARNING" warning**: Flashing red text in danger state
- ✅ **Fullscreen display**: Optimized for presentation/demo

### Technical Features
- ✅ **Pure OpenCV + NumPy implementation** (no MediaPipe/OpenPose/ML APIs)
- ✅ **CPU-only execution** with ≥8 FPS performance
- ✅ **Classical computer vision techniques**:
  - HSV color space skin detection
  - Morphological operations for noise removal
  - Contour analysis and convex hull
  - Euclidean distance calculation

## 📋 Requirements

```bash
pip install opencv-python numpy
