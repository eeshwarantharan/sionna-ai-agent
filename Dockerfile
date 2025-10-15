# Stage 1: Build the application and knowledge base
# Use an official NVIDIA CUDA image that includes a development environment
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

# Set non-interactive frontend to avoid prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies: Python, pip, Git, and Tesseract for OCR
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file first to leverage Docker's layer caching
COPY requirements.txt .

# Install Python dependencies
# --no-cache-dir reduces image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire application source code
COPY ./app ./app

# --- Build the Knowledge Base ---
# This is the crucial step to pre-build the vector stores inside the image.
# We pass API keys as build arguments for this step only.
ARG HUGGINGFACEHUB_API_TOKEN
ENV HUGGINGFACEHUB_API_TOKEN=$HUGGINGFACEHUB_API_TOKEN

RUN python3 app/main.py --recreate-index --nbconvert --device cuda

# --- Stage 2: Create the final, smaller production image ---
# Use a runtime image which is smaller than the devel image
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app

# Copy Python environment from the build stage
COPY --from=0 /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=0 /usr/local/bin /usr/local/bin

# Copy the application code and the pre-built knowledge base
COPY --from=0 /app .

# Expose the port Streamlit runs on
EXPOSE 8501

# Define the default command to run when the container starts
# This will launch the Streamlit app with the Hugging Face model
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
