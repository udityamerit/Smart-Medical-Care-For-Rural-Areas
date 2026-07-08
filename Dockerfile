# Use a lightweight python base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

# Create a non-root user with UID 1000
RUN useradd -m -u 1000 user

# Set working directory
WORKDIR /home/user/app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Create /data and set up caching directory with proper user permissions
RUN mkdir -p /data /home/user/.cache/huggingface && chown -R user:user /data /home/user

# Switch to the non-root user
USER user

# Pre-download and cache Hugging Face sentence-transformer model weights.
# We run this as user 'user' so the cache files are owned by user 1000.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the rest of the application files with user ownership
COPY --chown=user:user . .

# Seed users.json to /data. (In case persistent storage isn't mounted yet or is empty)
# Since we are user 'user', we can write to /data because we chowned it earlier.
RUN cp users.json /data/users.json

# Expose the application port
EXPOSE 7860

# Run the Flask app
CMD ["python", "app.py"]
