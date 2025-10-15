# 📦 Everything You Need
Version 1.0.0

Everything u need is here... [check it out](https://g.co/gemini/share/2e4d37dcbcd9)...

🐳 Running with Docker: A Step-by-Step Guide

This guide provides all the necessary steps to build and run the Sionna AI Agent as a self-contained Docker container. Using Docker simplifies dependency management and ensures the application runs consistently across different environments.
Prerequisites

Before you begin, ensure you have the following installed on your system:

    Docker Engine: Install Docker

    NVIDIA Container Toolkit: This is essential for allowing the Docker container to access your NVIDIA GPU. Installation Guide

    An NVIDIA GPU: Required for cuda support.

Step 1: Configure API Keys

The application needs API keys to communicate with the language models. You must set these as environment variables in your terminal.
For Hugging Face (Required for Build)

The build process requires a Hugging Face token to download the models needed for creating the knowledge base.

export HUGGINGFACEHUB_API_TOKEN="hf_YourTokenHere"

For Google Gemini (Optional, for Runtime)

If you plan to run the agent with the Gemini model, set your Google API key as well.

export GOOGLE_API_KEY="your-google-api-key-here"

Step 2: Build the Docker Image (One-Time Setup)

This is the most important and longest step. This command builds the Docker image, which involves:

    Installing all system and Python dependencies.

    Cloning the Sionna repositories.

    Building the complete knowledge base and saving it inside the image.

This process can take 20-30 minutes. You only need to do this once.

Navigate to your project's root directory (where the Dockerfile is located) and run the following command:

docker build \
  --build-arg HUGGINGFACEHUB_API_TOKEN \
  -t sionna-ai-agent .

Step 3: Run the Docker Container

Once the image is built, you can launch the application.
Option A: Run with Hugging Face (Default)

This command starts the container, securely passes your Hugging Face API key, and makes the application accessible on your local machine.

docker run -it --rm -p 8501:8501 \
  -e HUGGINGFACEHUB_API_TOKEN \
  --gpus all \
  sionna-ai-agent

Option B: Run with Google Gemini

This command starts the container but overrides the default instruction to use the Gemini backend instead.

docker run -it --rm -p 8501:8501 \
  -e GOOGLE_API_KEY \
  --gpus all \
  sionna-ai-agent \
  streamlit run app/streamlit_app.py -- --gemini

        -e passes the key securely as an environment variable for the run step. This is the standard, secure way to handle credentials with Docker.
