# CaptionAI

AI-powered Image Caption Generator with Sentiment Analysis.

## Features

- Upload image
- Generate image captions
- Sentiment analysis
- FastAPI backend
- React frontend
- PyTorch ResNet50 + LSTM model
- Trained on Flickr8k Dataset

## Tech Stack

Frontend:
- React
- Vite
- TailwindCSS

Backend:
- FastAPI
- MongoDB

Machine Learning:
- PyTorch
- ResNet50
- LSTM

## Training Results

Dataset: Flickr8k

Training Samples: 40,455

Final Loss: 1.78

Epochs: 20

## Run Backend

cd backend
uvicorn app.main:app --reload

## Run Frontend

cd frontend
npm install
npm run dev

## Screenshots

(Add screenshots here)